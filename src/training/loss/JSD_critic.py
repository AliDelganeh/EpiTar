
import torch
import torch.nn as nn

class JSDCritic(nn.Module):
    def __init__(self, dim_x, dim_y, hidden_dim=256):
        super().__init__()

        self.critic = nn.Sequential(
            nn.Linear(dim_x + dim_y, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, z_x, z_y):
        pair = torch.cat([z_x, z_y], dim=-1)
        
        return self.critic(pair).squeeze(-1)
