import torch
import torch.nn as nn

class VIB(nn.Module):
    def __init__(self, input_dim=None, latent_dim=None):
        super().__init__()

        if input_dim == None:
            input_dim = 768,
        if latent_dim == None:
            latent_dim == 64

        self.fc_mu = nn.Linear(input_dim, latent_dim)
        self.fc_logvar = nn.Linear(input_dim, latent_dim)

        # self.mlp_mu = nn.Sequential(
        #     nn.Linear(input_dim, input_dim // 2),
        #     nn.ReLU(),
        #     nn.Dropout(0.1),
        #     nn.Linear(input_dim // 2, latent_dim)
        # )

        # self.mlp_logvar = nn.Sequential(
        #     nn.Linear(input_dim, input_dim // 2),
        #     nn.ReLU(),
        #     nn.Dropout(0.1),
        #     nn.Linear(input_dim // 2, latent_dim)
        # )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, determinestic):
        mu = torch.clamp(self.fc_mu(x), min = -10.0, max = +10.0)
        logvar = torch.clamp(self.fc_logvar(x), min = -30.0, max = +30.0)

        if self.training:
            z = self.reparameterize(mu, logvar)
        elif (not self.training) or determinestic:
            z = mu

        return z, mu, logvar