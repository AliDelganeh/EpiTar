import torch
import torch.nn as nn
from model.prepare_bert import Prepare
from model.film import FiLM
from model.cross_attention import TransformerBlock
from model.attention_pooling import AttentionPooling
from model.vib import VIB

class EpiTarModel(nn.Module):
    def __init__(self, mrna_encoder, mirna_encoder, h_dim_mrna, h_dim_mirna, latent_dim):
        super().__init__()

        self.h_dim_mrna = h_dim_mrna
        self.h_dim_mirna = h_dim_mirna

        self.mrna_encoder = mrna_encoder
        self.mirna_encoder = mirna_encoder

        self.film = FiLM(feature_dim=h_dim_mrna)

        self.mirna_attention = TransformerBlock(h_dim=h_dim_mirna)
        self.mrna_attention = TransformerBlock(h_dim=h_dim_mrna)

        self.mirna_vib = VIB(input_dim=h_dim_mirna, latent_dim=latent_dim)
        self.mrna_vib = VIB(input_dim=h_dim_mrna, latent_dim=latent_dim)

        self.mrna_cross_pooling = AttentionPooling(h_dim=h_dim_mrna)
        self.mirna_cross_pooling = AttentionPooling(h_dim=h_dim_mirna)
        
        self.pooling = AttentionPooling(h_dim=latent_dim)
        self.layernorm1 = nn.LayerNorm(h_dim_mrna)

        self.mlp = nn.Sequential(
            nn.Linear(2 * latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.LayerNorm(latent_dim // 2),
            nn.Dropout(0.1),
            nn.Linear(latent_dim // 2, 1)
        )   

    def forward(self, mirna_ids, mrna_ids, mirna_mask, mrna_mask, epivec, return_attention=False):
        """
        layer integration gradient for that
        Args:

            mirna_mask: (batch, mirna_seq)
            mrna_mask: (batch, mrna_seq)
            epivec: (batch, seq_len)

        """
        mirna_out = self.mirna_encoder(input_ids=mirna_ids, attention_mask=mirna_mask)

        mrna_out = self.mrna_encoder(input_ids=mrna_ids, attention_mask=mrna_mask)

        mirna_embedding = mirna_out.logits
        mrna_embedding = mrna_out.logits
        
        epitranscriptomic_embedding = self.film(self.layernorm1(mrna_embedding), epivec)

        if return_attention:
            # mRNA (query) attends to miRNA (key/value)
            out1, attn_mrna_to_mirna = self.mrna_attention(
                x1=epitranscriptomic_embedding,
                x2=mirna_embedding, 
                key_padding_mask=mirna_mask,
                return_attention=True
                )
            
            # miRNA (query) attends to mRNA (key/value)
            out2, attn_mirna_to_mrna = self.mirna_attention(
                x1=mirna_embedding,
                x2=epitranscriptomic_embedding,
                key_padding_mask=mrna_mask,
                return_attention=True
                )

        else:
            # mRNA (query) attends to miRNA (key/value)
            out1 = self.mrna_attention(
                x1=epitranscriptomic_embedding,
                x2=mirna_embedding,
                key_padding_mask=mirna_mask,
                return_attention=False
                )
            # miRNA (query) attends to mRNA (key/value)
            out2 = self.mirna_attention(
                x1=mirna_embedding,
                x2=epitranscriptomic_embedding,
                key_padding_mask=mrna_mask,
                return_attention=False
                )


        h1 = self.mrna_cross_pooling(out1, attention_mask=mrna_mask)
        h2 = self.mirna_cross_pooling(out2, attention_mask=mirna_mask)
 
        z_mrna, mu_mrna, logvar_mrna = self.mrna_vib(out1)
        z_mir,  mu_mir,  logvar_mir  = self.mirna_vib(out2)

        p1 = self.pooling(z_mrna, attention_mask=mrna_mask)
        p2 = self.pooling(z_mir, attention_mask=mirna_mask)

        combine = torch.cat([p1, p2], dim=-1)
        logits = self.mlp(combine)

        if return_attention:
            return (logits, attn_mrna_to_mirna, attn_mirna_to_mrna, mu_mrna, logvar_mrna, mu_mir, logvar_mir)

        else:        
            return (logits, mu_mrna, logvar_mrna, mu_mir, logvar_mir, p1, p2, h1, h2)
