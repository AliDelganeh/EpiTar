import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    def __init__(self, h_dim=768, attn_dim= 128, num_heads=8, dropout=0.1):

        super().__init__()
        self.hidden_dim = h_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.dropout = dropout

        assert attn_dim % num_heads == 0, "attention dim must be divisible by num_heads"

        self.q_proj = nn.Linear(h_dim, attn_dim)
        self.k_proj = nn.Linear(h_dim, attn_dim)
        self.v_proj = nn.Linear(h_dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, h_dim)
        self.out_dropout = nn.Dropout(dropout)


    def apply_rotary_pos_emb(self, x, base=10000):

        """
        split-half RoPE convention.
        input:
            x: (batch, num_heads, seq_len, head_dim)
        """
        _, _, seq_len, head_dim = x.shape

        assert head_dim % 2 == 0, ("RoPE requires an even head dimension")

        # Calculate frequencies and angles
        i = torch.arange(
            0, head_dim, 2, device=x.device, dtype=torch.float32
            )

        inv_freq = 1.0 / (base ** (i / head_dim))

        pos = torch.arange(
            seq_len, device=x.device, dtype=torch.float32
            )

        angles = torch.outer(pos, inv_freq)

        cos = torch.cat(
            [angles.cos(), angles.cos()], dim=-1)[None, None, :, :]
        

        sin = torch.cat(
            [angles.sin(), angles.sin()], dim=-1)[None, None, :, :]

        # Match the input tensor's dtype
        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)

        x1, x2 = x.chunk(2, dim=-1)
        x_rotated = torch.cat([-x2, x1], dim=-1)

        return x * cos + x_rotated * sin

    def to_multihead(self, x):
        """
        (batch, seq_len, h_dim) -> (batch, num_heads, seq_len, head_dim)
        """
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)


    def forward(self, x1, x2, key_padding_mask=None):
        """
        Args:
            x1: (batch, q_len, h_dim) - Query (like mRNA)
            x2: (batch, k_len, h_dim) - Key / Value (like miRNA)
            key_padding_mask: (batch, k_len) - mask related to  Key/Valueب
        """
        batch, q_len, _ = x1.shape
        k_len = x2.shape[1]

        # Reshape to (batch, num_heads, seq_len, head_dim)
        q = self.to_multihead(self.q_proj(x1))
        k = self.to_multihead(self.k_proj(x2))
        v = self.to_multihead(self.v_proj(x2))

        # Apply RoPE
        q = self.apply_rotary_pos_emb(q)
        k = self.apply_rotary_pos_emb(k)

        attn_mask = None
        attn_weights = None
        if key_padding_mask is not None:
            #  (batch, k_len) -> (batch, 1, 1, k_len)
            if key_padding_mask.dim() == 2:
                attn_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, k_len)
                attn_mask = attn_mask.to(device=x1.device, dtype=torch.bool)

        if self.training:
            attn_output = F.scaled_dot_product_attention(q, k, v,
                                                         attn_mask=attn_mask,
                                                         dropout_p=self.dropout,
                                                         is_causal=False)

        else:
            d_k = q.shape[-1]
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf"))

            attn_weights = torch.softmax(scores, dim=-1)
            attn_output = torch.matmul(attn_weights, v)

        # Reshape back to (batch, q_len, h_dim)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(
            batch, q_len, self.num_heads * self.head_dim
        )
        output = self.out_proj(attn_output)
        output = self.out_dropout(output)

        if self.training:
            return output
        else:
            return output, attn_weights

class TransformerBlock(nn.Module):
    def __init__(self, h_dim=768, attn_dim=128, num_heads=8, dropout=0.1):
        super().__init__()

        self.norm1_q = nn.LayerNorm(h_dim)
        self.norm1_kv = nn.LayerNorm(h_dim)
        self.attention = CrossAttention(h_dim=h_dim, attn_dim=attn_dim,
                                        num_heads=num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(h_dim)

        self.ffn = nn.Sequential(
            nn.Linear(h_dim, 2 * h_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * h_dim, h_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x1, x2, key_padding_mask=None):
        if self.training:
            attn_out = self.attention(
                self.norm1_q(x1),
                self.norm1_kv(x2),
                key_padding_mask=key_padding_mask)

        else:
            attn_out, attn_weight = self.attention(
                self.norm1_q(x1),
                self.norm1_kv(x2),
                key_padding_mask=key_padding_mask)

        x = x1 + attn_out
        # FFN Residual Connection
        x = x + self.ffn(self.norm2(x))

        if self.training:
            return x
        else:
            return attn_weight, x