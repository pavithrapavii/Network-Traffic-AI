import torch
import torch.nn as nn


class DenoisingAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 32, noise_factor: float = 0.15):
        super().__init__()
        self.noise_factor = noise_factor
        hidden_dim = max(latent_dim * 2, 64)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def add_noise(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.noise_factor > 0:
            return x + self.noise_factor * torch.randn_like(x)
        return x

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor):
        noisy = self.add_noise(x)
        z = self.encoder(noisy)
        x_recon = self.decoder(z)
        return x_recon, z
