"""Parameter-server logic: FedAvg aggregation and its built-in self-checks.

FedAvg update rule (McMahan et al., 2017):

    w_{t+1} = sum_{k=1..K} (n_k / n) * w_{t+1}^k ,   n = sum_j n_j

applied parameter-wise to every tensor of the state dict.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Sequence

import numpy as np
import torch

from src.model import CNN


def fedavg_weights(sample_counts: Sequence[int]) -> List[float]:
    """Normalised aggregation weights n_k / sum_j n_j (they sum to 1)."""
    counts = np.asarray(sample_counts, dtype=np.float64)
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("sample_counts must be a non-empty 1-D sequence")
    if np.any(counts <= 0):
        raise ValueError("every client must contribute at least one sample")
    weights = counts / counts.sum()
    return [float(w) for w in weights]


def fedavg(
    states: Sequence[Dict[str, torch.Tensor]],
    sample_counts: Sequence[int],
) -> Dict[str, torch.Tensor]:
    """Weighted average of client state dicts, parameter tensor by tensor."""
    if len(states) == 0:
        raise ValueError("fedavg received no client states")
    if len(states) != len(sample_counts):
        raise ValueError("number of states and sample counts differ")

    weights = fedavg_weights(sample_counts)

    keys = list(states[0].keys())
    for state in states[1:]:
        if list(state.keys()) != keys:
            raise ValueError("client state dicts have different parameter keys")

    averaged: Dict[str, torch.Tensor] = {}
    for key in keys:
        ref = states[0][key]
        acc = torch.zeros_like(ref, dtype=torch.float32)
        for state, weight in zip(states, weights):
            tensor = state[key]
            if tensor.shape != ref.shape:
                raise ValueError(f"shape mismatch for {key}")
            acc = acc + tensor.to(torch.float32) * weight
        averaged[key] = acc
    return averaged


def fedavg_self_check(seed: int = 42, verbose: bool = True) -> bool:
    """Unit self-checks for the aggregation (results printed, failures raised).

    Check 1 (idempotence): K identical copies of one model, aggregated with
        arbitrary (unequal) sample counts, must reproduce the model exactly.
    Check 2 (normalisation): the aggregation weights sum to exactly 1.
    Check 3 (weighted mean): two constant models aggregated with counts 1 and 3
        must give (1*a + 3*b)/4 on every parameter.
    """
    torch.manual_seed(seed)
    model = CNN()
    w0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    keys = list(w0.keys())

    # --- Check 1: identical copies with unequal n_k --------------------------
    counts = [12000, 3000, 9000, 6000, 15000]  # arbitrary, not uniform
    copies = [copy.deepcopy(w0) for _ in counts]
    aggregated = fedavg(copies, counts)
    max_diff = max(float((aggregated[k] - w0[k]).abs().max().item()) for k in keys)
    ok_identical = all(torch.allclose(aggregated[k], w0[k], atol=1e-6, rtol=1e-5) for k in keys)

    # --- Check 2: weights sum to 1 ------------------------------------------
    weights = fedavg_weights(counts)
    weight_sum = float(sum(weights))
    ok_sum = abs(weight_sum - 1.0) < 1e-12

    # --- Check 3: explicit weighted mean for constant tensors ---------------
    a, b = 2.0, 6.0
    s1 = {k: torch.full_like(w0[k], a) for k in keys}
    s2 = {k: torch.full_like(w0[k], b) for k in keys}
    mixed = fedavg([s1, s2], [1, 3])
    expected = (1 * a + 3 * b) / 4.0  # 5.0
    max_err = max(float((mixed[k] - expected).abs().max().item()) for k in keys)
    ok_weighted = all(torch.allclose(mixed[k], torch.full_like(w0[k], expected), atol=1e-6) for k in keys)

    passed = bool(ok_identical and ok_sum and ok_weighted)
    if verbose:
        print("[self-check] FedAvg aggregation")
        print(f"  weights n_k/sum(n)          = {[round(w, 6) for w in weights]}  sum = {weight_sum:.12f}")
        print(f"  1) identical copies (K=5, unequal n_k) reproduce w0: {ok_identical}  (max |diff| = {max_diff:.3e})")
        print(f"  2) sum of aggregation weights == 1               : {ok_sum}")
        print(f"  3) weighted mean of 2 and 6 with n=[1,3] == 5.0  : {ok_weighted}  (max error = {max_err:.3e})")
        print(f"  FedAvg self-check: {'PASS' if passed else 'FAIL'}")
    if not passed:
        raise AssertionError("FedAvg self-check failed")
    return passed
