import torch
import torch.nn as nn

class AttentionPooling(nn.Module):
    def __init__(self, h_dim):
        super().__init__()
        self.h_dim = h_dim

        #project each embedding vector to scaler
        self.alpha_weight = nn.Sequential(
            nn.Linear(h_dim ,h_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(h_dim // 2, 1)
        )

    def forward(self, x, attention_mask=None):
        """
        Args:
            x: (batch, seq_len, latent dim)
            attention_mask: (batch, seq_len)
        """

        alpha = self.alpha_weight(x) #(b, s, 1)

        if attention_mask is not None:
            attention_mask = attention_mask.bool()
            alpha = alpha.squeeze(-1) #(b, s)
            alpha = alpha.masked_fill(~attention_mask, float("-inf"))

        alpha = torch.softmax(alpha, dim = -1).unsqueeze(-1)

        #use torch.bmm(x, alpha)

        return torch.sum(x * alpha, dim = 1) #(b, h_dim)
