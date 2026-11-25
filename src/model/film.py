import torch
import torch.nn as nn

class FiLM(nn.Module):
    """
    Feature-wise Linear Modulation
    add epivector (vector contain m6a conatain m6a modification location) to mRNA embed
    Args:
        h_dim = the input embedding vector of BERT model dim
        Out: tensor(batch, seq_len, mlp_hidden=128, h_dim=768)
    """

    def __init__(self, feature_dim, mlp_hidden):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(1, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, 2 * h_dim) # output is gamma + beta
        )

        def _initialize_weights(self):
            for name, module in self.mlp.named_modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(parameter.weight):
                    if module.bias is not None:
                        nn.init.zeros(module.bias)

        self._initialize_weight()


    def forward(self, x, epivec):
        """
        Args:
            x: mRNA embedding  shape:(batch, seq_len, h_dim)
            epi_vec: m6A feature binary vector  shape:(batch, seq_len)
        """

        unsqueeze_epivec = epivec.unsqueeze(-1).float() #(b, s, 1)
        out = self.mlp(unsqueeze_epivec) #(b, s, 2*h_dim)

        gamma, beta = torch.chunk(out, 2, -1)

        # If the element of epivec has no modification
        #we want no change in mRNA embedding: gamma -> 1.0 , beta -> 0.0

        beta = beta * unsqueeze_epivec
        gamma = (torch.sigmoid(gamma) * unsqueeze_epivec) + 1.0

        film = gamma * x + beta

        return film
