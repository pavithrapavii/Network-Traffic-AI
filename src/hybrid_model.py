import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from typing import Dict, Tuple

from config import ENCODER_MODEL_PATH, TRAFFIC_EMBEDDING_CSV
from src.dae_model import DenoisingAutoencoder
from src.simclr_model import SimCLREncoder, augment_tabular, nt_xent_loss


class HybridSSLEncoder(nn.Module):
    """Fuses Denoising Autoencoder and SimCLR embeddings: Z_hybrid = [Z_DAE ; Z_SimCLR]."""
    def __init__(self, input_dim: int, dae_latent: int = 32, simclr_latent: int = 32, proj_dim: int = 16, noise_factor: float = 0.15):
        super().__init__()
        self.input_dim = input_dim
        self.dae_latent = dae_latent
        self.simclr_latent = simclr_latent
        self.output_dim = dae_latent + simclr_latent
        self.dae = DenoisingAutoencoder(input_dim, dae_latent, noise_factor)
        self.simclr = SimCLREncoder(input_dim, simclr_latent, proj_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z_dae = self.dae.encode(x)
        z_sim = self.simclr.encode(x)
        return torch.cat([z_dae, z_sim], dim=-1)


def train_hybrid_ssl(
    X_train: np.ndarray,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    dae_latent: int = 32,
    simclr_latent: int = 32,
    proj_dim: int = 16,
    temperature: float = 0.5,
    noise_factor: float = 0.15,
    save_path: Path = ENCODER_MODEL_PATH,
    save_embeddings_csv: bool = True,
) -> Tuple[HybridSSLEncoder, Dict]:
    device = torch.device("cpu")
    input_dim = X_train.shape[1]
    model = HybridSSLEncoder(input_dim, dae_latent, simclr_latent, proj_dim, noise_factor).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(X_train))
    drop_last = len(dataset) > batch_size
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, drop_last=drop_last)

    history = {"dae_loss": [], "simclr_loss": []}
    model.train()
    for epoch in range(epochs):
        dae_sum, sim_sum, steps = 0.0, 0.0, 0
        for (bx,) in loader:
            if bx.size(0) < 2:
                continue
            bx = bx.to(device)
            optimizer.zero_grad()

            x_recon, _ = model.dae(bx)
            loss_dae = mse(x_recon, bx)

            v1 = augment_tabular(bx, noise_std=noise_factor)
            v2 = augment_tabular(bx, noise_std=noise_factor)
            _, z1 = model.simclr(v1)
            _, z2 = model.simclr(v2)
            loss_sim = nt_xent_loss(z1, z2, temperature=temperature)

            loss = loss_dae + loss_sim
            loss.backward()
            optimizer.step()

            dae_sum += loss_dae.item()
            sim_sum += loss_sim.item()
            steps += 1

        history["dae_loss"].append(round(dae_sum / max(steps, 1), 5))
        history["simclr_loss"].append(round(sim_sum / max(steps, 1), 5))

    model.eval()
    torch.save({
        "state_dict": model.state_dict(),
        "input_dim": input_dim,
        "dae_latent": dae_latent,
        "simclr_latent": simclr_latent,
        "proj_dim": proj_dim,
        "noise_factor": noise_factor,
    }, save_path)

    if save_embeddings_csv:
        emb = extract_embeddings(model, X_train)
        cols = [f"emb_{i}" for i in range(emb.shape[1])]
        pd.DataFrame(emb, columns=cols).to_csv(TRAFFIC_EMBEDDING_CSV, index=False)

    return model, history


def load_hybrid_ssl(path: Path = ENCODER_MODEL_PATH) -> HybridSSLEncoder:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = HybridSSLEncoder(
        input_dim=ckpt["input_dim"],
        dae_latent=ckpt["dae_latent"],
        simclr_latent=ckpt["simclr_latent"],
        proj_dim=ckpt["proj_dim"],
        noise_factor=ckpt["noise_factor"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def extract_embeddings(model: HybridSSLEncoder, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    if len(X) == 0:
        return np.empty((0, model.output_dim), dtype=np.float32)
    outputs = []
    for i in range(0, len(X), batch_size):
        bx = torch.from_numpy(X[i:i + batch_size].astype(np.float32))
        outputs.append(model.encode(bx).numpy())
    return np.vstack(outputs).astype(np.float32)
