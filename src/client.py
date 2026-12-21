"""Implementation of the ``Client`` abstraction used in the FL simulation."""
from __future__ import annotations

import copy
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import CNN


class Client:
    """Simulated edge device that holds a private local dataset.

    The raw data ``(X, y)`` is kept on the client for the whole simulation;
    only model parameters ever leave it (returned by :meth:`local_train`).
    """

    def __init__(self, client_id: int, X: torch.Tensor, y: torch.Tensor) -> None:
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        self.client_id = client_id
        self.X = X
        self.y = y
        self.n_k = int(y.shape[0])

    def __len__(self) -> int:
        return self.n_k

    def local_train(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        local_epochs: int = 1,
        batch_size: int = 64,
        lr: float = 1e-3,
        device: torch.device | str = "cpu",
    ) -> Tuple[Dict[str, torch.Tensor], int]:
        """Run ``local_epochs`` of mini-batch Adam on the local data.

        A *fresh* local model is built from a deep copy of the global weights
        (the server's state dict is never modified in place) and a new Adam
        optimiser is created for every call, so no optimiser state is carried
        across rounds.  Returns a cloned state dict and the sample count n_k.
        """
        device = torch.device(device)

        # 1) local model starts from a deep copy of the current global weights
        #    (channels-last layout speeds up the small convolutions on CPU)
        model = CNN().to(device).to(memory_format=torch.channels_last)
        model.load_state_dict(copy.deepcopy(global_state_dict))

        # 2) fresh optimiser for this round (no state carried across rounds)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        loader = DataLoader(
            TensorDataset(self.X, self.y),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
        )

        model.train()
        for _ in range(local_epochs):
            for xb, yb in loader:
                xb = xb.to(device).to(memory_format=torch.channels_last)
                yb = yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

        # 3) return independent tensors (detached, standard layout, CPU)
        state = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
        return state, self.n_k
