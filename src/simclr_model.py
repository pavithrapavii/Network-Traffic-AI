import torch
import torch.nn as nn
import torch.nn.functional as F


def augment_tabular(x: torch.Tensor, noise_std: float = 0.1, drop_prob: float = 0.1) -> torch.Tensor:
    noise = torch.randn_like(x) * noise_std
    mask = (torch.rand_like(x) > drop_prob).float()
    return (x + noise) * mask


class SimCLREncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 32, proj_dim: int = 16):
        super().__init__()
        hidden_dim = max(latent_dim * 2, 64)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, proj_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor):
        h = self.encoder(x)
        z = F.normalize(self.projector(h), dim=-1)
        return h, z


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temperature
    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    sim.masked_fill_(mask, -1e9)

    positives = torch.cat([
        torch.arange(batch_size, 2 * batch_size, device=z.device),
        torch.arange(0, batch_size, device=z.device),
    ])
    return F.cross_entropy(sim, positives)
