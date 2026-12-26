import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from typing import Dict, Tuple

from config import CLASSIFIER_MODEL_PATH


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp_classifier(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
    save_path: Path = CLASSIFIER_MODEL_PATH,
) -> Tuple[MLPClassifier, Dict]:
    device = torch.device("cpu")
    input_dim = Z_train.shape[1]
    model = MLPClassifier(input_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(torch.from_numpy(Z_train), torch.from_numpy(y_train).long())
    loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, drop_last=False)

    history = {"train_loss": [], "val_acc": []}
    for _ in range(epochs):
        model.train()
        loss_sum, steps = 0.0, 0
        for bx, by in loader:
            if bx.size(0) < 2:
                continue
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            steps += 1
        history["train_loss"].append(round(loss_sum / max(steps, 1), 5))

        model.eval()
        with torch.no_grad():
            if len(Z_val) > 0:
                val_logits = model(torch.from_numpy(Z_val))
                preds = val_logits.argmax(dim=1).numpy()
                acc = float((preds == y_val).mean())
            else:
                acc = 0.0
        history["val_acc"].append(round(acc, 4))

    model.eval()
    torch.save({
        "state_dict": model.state_dict(),
        "input_dim": input_dim,
        "num_classes": num_classes,
    }, save_path)
    return model, history


def load_mlp_classifier(path: Path = CLASSIFIER_MODEL_PATH) -> MLPClassifier:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = MLPClassifier(ckpt["input_dim"], ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
