"""Centralised baseline: train the CNN on the full 60,000-image training set."""
from __future__ import annotations

import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config as cfg
from src.model import CNN
from src.utils import ensure_dir, evaluate, set_seed

CSV_COLUMNS = ["epoch", "train_loss", "train_acc", "test_loss", "test_acc"]


def train_centralized(
    train_X: torch.Tensor,
    train_y: torch.Tensor,
    test_X: torch.Tensor,
    test_y: torch.Tensor,
    epochs: int = cfg.CENTRALIZED_EPOCHS,
    batch_size: int = cfg.BATCH_SIZE,
    lr: float = cfg.LEARNING_RATE,
    seed: int = cfg.SEED,
    device: torch.device | str = "cpu",
    eval_batch_size: int = cfg.EVAL_BATCH_SIZE,
    log_every: int = 1,
) -> Tuple[List[Dict[str, float]], nn.Module]:
    """Train on the whole training set; evaluate train/test metrics each epoch."""
    device = torch.device(device)
    set_seed(seed)

    model = CNN().to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(TensorDataset(train_X, train_y), batch_size=batch_size, shuffle=True)
    train_eval_loader = DataLoader(TensorDataset(train_X, train_y), batch_size=eval_batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(test_X, test_y), batch_size=eval_batch_size, shuffle=False)

    rows: List[Dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device).to(memory_format=torch.channels_last)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        t_train = time.perf_counter() - t0
        train_loss, train_acc = evaluate(model, train_eval_loader, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
            }
        )
        if log_every and (epoch % log_every == 0 or epoch == 1 or epoch == epochs):
            print(
                f"  [centralized] epoch {epoch:>3}/{epochs}  "
                f"train_loss={train_loss:.4f} train_acc={train_acc * 100:.2f}%  "
                f"test_loss={test_loss:.4f} test_acc={test_acc * 100:.2f}%  "
                f"({time.perf_counter() - t0:.1f}s = train {t_train:.1f}s + eval {time.perf_counter() - t0 - t_train:.1f}s)",
                flush=True,
            )
    return rows, model
