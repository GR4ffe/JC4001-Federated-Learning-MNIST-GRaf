"""Federated learning simulation: the communication-round loop (FedAvg)."""
from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config as cfg
from src.client import Client
from src.model import CNN
from src.server import fedavg
from src.utils import evaluate, set_seed

ROUND_COLUMNS = ["round", "train_loss", "train_acc", "test_loss", "test_acc"]


def build_clients(
    train_X: torch.Tensor,
    train_y: torch.Tensor,
    partitions: Sequence[np.ndarray],
) -> List[Client]:
    """Create one :class:`Client` per partition (data copied into client memory)."""
    clients: List[Client] = []
    for client_id, indices in enumerate(partitions):
        idx = torch.as_tensor(np.asarray(indices), dtype=torch.long)
        clients.append(Client(client_id=client_id, X=train_X[idx].clone(), y=train_y[idx].clone()))
    return clients


def run_federated(
    clients: Sequence[Client],
    train_X: torch.Tensor,
    train_y: torch.Tensor,
    test_X: torch.Tensor,
    test_y: torch.Tensor,
    rounds: int = cfg.COMMUNICATION_ROUNDS,
    local_epochs: int = cfg.LOCAL_EPOCHS,
    batch_size: int = cfg.BATCH_SIZE,
    lr: float = cfg.LEARNING_RATE,
    seed: int = cfg.SEED,
    device: torch.device | str = "cpu",
    eval_batch_size: int = cfg.EVAL_BATCH_SIZE,
    log_every: int = 10,
) -> Tuple[List[Dict[str, float]], nn.Module]:
    """Run ``rounds`` of FedAvg with all clients participating (C = 1.0).

    Protocol per round t:
      1. every client starts from the same global weights w_t (deep copy) and
         trains locally for E epochs with a freshly created Adam optimiser;
      2. the server aggregates the K returned state dicts with FedAvg,
         weighted by each client's sample count n_k;
      3. the new global model is evaluated on the full 60,000-image training
         set and on the 10,000-image test set.
    """
    device = torch.device(device)

    # Fixed initialisation w0: created once under the fixed seed so that every
    # FL experiment starts its first round from the very same weights.
    set_seed(seed)
    initial_model = CNN()
    w0 = {k: v.detach().cpu().clone() for k, v in initial_model.state_dict().items()}

    global_model = CNN().to(device).to(memory_format=torch.channels_last)
    global_model.load_state_dict(w0)
    global_state: Dict[str, torch.Tensor] = {k: v.clone() for k, v in w0.items()}

    train_eval_loader = DataLoader(TensorDataset(train_X, train_y), batch_size=eval_batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(test_X, test_y), batch_size=eval_batch_size, shuffle=False)

    rows: List[Dict[str, float]] = []
    for t in range(1, rounds + 1):
        t0 = time.perf_counter()

        states: List[Dict[str, torch.Tensor]] = []
        sample_counts: List[int] = []
        # Sequential loop over clients (single process, as required).
        for client in clients:
            state, n_k = client.local_train(
                global_state, local_epochs=local_epochs, batch_size=batch_size, lr=lr, device=device
            )
            states.append(state)
            sample_counts.append(n_k)
        t_train = time.perf_counter() - t0

        global_state = fedavg(states, sample_counts)
        global_model.load_state_dict(global_state)

        t1 = time.perf_counter()
        train_loss, train_acc = evaluate(global_model, train_eval_loader, device)
        test_loss, test_acc = evaluate(global_model, test_loader, device)
        t_eval = time.perf_counter() - t1
        rows.append(
            {
                "round": t,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
            }
        )
        if log_every and (t % log_every == 0 or t == 1 or t == rounds):
            print(
                f"  [FL] round {t:>3}/{rounds}  "
                f"train_loss={train_loss:.4f} train_acc={train_acc * 100:.2f}%  "
                f"test_loss={test_loss:.4f} test_acc={test_acc * 100:.2f}%  "
                f"({time.perf_counter() - t0:.1f}s = local {t_train:.1f}s + eval {t_eval:.1f}s)",
                flush=True,
            )
    return rows, global_model
