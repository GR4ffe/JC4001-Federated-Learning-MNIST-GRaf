"""MNIST loading, preprocessing and client partitioning (IID / non-IID).

The test set (10,000 images) is never partitioned: it stays on the server as
the global evaluation set.  The 60,000 training images are split across K
clients so that the partitions are disjoint and their union is the full
training set (checked with assertions in :func:`validate_partition`).
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

import config as cfg


# ---------------------------------------------------------------------------
# Download & preprocessing
# ---------------------------------------------------------------------------
def build_transform() -> transforms.Compose:
    """ToTensor() + channel normalisation with the MNIST mean / std."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((cfg.MNIST_MEAN,), (cfg.MNIST_STD,)),
        ]
    )


def load_mnist(data_dir: str = cfg.DATA_DIR):
    """Download (if needed) and return the torchvision MNIST train/test sets."""
    transform = build_transform()
    train_set = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    return train_set, test_set


def dataset_to_tensors(dataset) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialise a torchvision dataset once as in-memory tensors (X, y).

    Keeping the data in memory avoids re-reading and re-normalising images on
    every local epoch / evaluation pass.
    """
    items = [dataset[i] for i in range(len(dataset))]
    x = torch.stack([img for img, _ in items]).float()          # [N, 1, 28, 28]
    y = torch.tensor([int(label) for _, label in items], dtype=torch.long)  # [N]
    return x, y


def make_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle, num_workers=0)


# ---------------------------------------------------------------------------
# Partitioning
# ---------------------------------------------------------------------------
def partition_iid(targets: Sequence[int] | np.ndarray, num_clients: int, seed: int = cfg.SEED) -> List[np.ndarray]:
    """IID split: one seeded permutation of all training indices, then equal chunks.

    For 60,000 images this yields exactly 12,000 / 6,000 / 3,000 samples per
    client for K = 5 / 10 / 20.
    """
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(targets))
    chunks = np.array_split(permutation, num_clients)
    return [np.sort(chunk).astype(np.int64) for chunk in chunks]


def partition_noniid_pathological(
    targets: Sequence[int] | np.ndarray,
    num_clients: int = 10,
    num_classes: int = 10,
) -> List[np.ndarray]:
    """Pathological non-IID split (K = number of classes = 10).

    1. sort the 60,000 training images by label;
    2. split each class into two halves as evenly as possible
       (floor(n_c / 2) and ceil(n_c / 2)); with the real MNIST training set
       the class counts are *not* exactly 6,000 each, so the halves are
       2,710-3,371 images rather than exactly 3,000 (see README);
    3. client i receives half 0 of class i and half 1 of class (i + 1) % 10.

    Every client therefore holds exactly 2 digit classes (~6,000 samples in
    total; 5,632-6,350 with the real MNIST counts), and the ten clients
    together cover all 60,000 images exactly once.  FedAvg weights clients by
    their actual n_k.
    """
    targets = np.asarray(targets)
    if num_clients != num_classes:
        raise ValueError("This pathological scheme requires K == number of classes (10).")
    if num_clients != 10:
        raise ValueError("The specified non-IID scheme is defined for K = 10 clients.")

    order = np.argsort(targets, kind="stable")          # step 1: group by label (stable)
    sorted_targets = targets[order]

    halves: List[tuple[np.ndarray, np.ndarray]] = []
    for c in range(num_classes):
        class_idx = order[sorted_targets == c]          # original-order indices of class c
        half = len(class_idx) // 2                      # step 2: half 0 / half 1
        halves.append((class_idx[:half], class_idx[half:]))

    partitions: List[np.ndarray] = []
    for i in range(num_clients):
        half0 = halves[i][0]                            # class i, half 0
        half1 = halves[(i + 1) % num_clients][1]        # class (i + 1) % 10, half 1
        partitions.append(np.sort(np.concatenate([half0, half1])).astype(np.int64))  # step 3
    return partitions


# ---------------------------------------------------------------------------
# Validation & statistics
# ---------------------------------------------------------------------------
def class_distribution(
    partitions: Sequence[np.ndarray],
    targets: np.ndarray,
    num_classes: int = cfg.NUM_CLASSES,
) -> np.ndarray:
    """Return a [num_clients, num_classes] matrix of per-client class counts."""
    targets = np.asarray(targets)
    dist = np.zeros((len(partitions), num_classes), dtype=np.int64)
    for k, idx in enumerate(partitions):
        counts = np.bincount(targets[idx], minlength=num_classes)
        dist[k] = counts
    return dist


def validate_partition(
    partitions: Sequence[np.ndarray],
    targets: Sequence[int] | np.ndarray,
    name: str,
    expected_size: int | None = None,
    expected_classes_per_client: int | None = None,
    expected_per_class: int | None = None,
) -> Dict[str, object]:
    """Assert full coverage, no overlap and (optionally) the expected shape.

    Returns a small summary dict and prints a one-line PASS report.
    """
    targets = np.asarray(targets)
    n = len(targets)
    coverage = np.zeros(n, dtype=np.int32)
    for k, idx in enumerate(partitions):
        idx = np.asarray(idx)
        if idx.size == 0:
            raise AssertionError(f"{name}: client {k} is empty")
        if len(np.unique(idx)) != len(idx):
            raise AssertionError(f"{name}: client {k} contains duplicate indices")
        if idx.min() < 0 or idx.max() >= n:
            raise AssertionError(f"{name}: client {k} has out-of-range indices")
        coverage[idx] += 1

    # union == full training set, every index used exactly once, no overlap
    assert int(coverage.min()) == 1 and int(coverage.max()) == 1, (
        f"{name}: coverage broken (min={coverage.min()}, max={coverage.max()})"
    )
    assert int(coverage.sum()) == n and len(partitions) > 0

    sizes = [int(len(p)) for p in partitions]
    dist = class_distribution(partitions, targets)
    classes_per_client = [int((row > 0).sum()) for row in dist]

    if expected_size is not None:
        assert all(s == expected_size for s in sizes), f"{name}: sizes {sizes} != {expected_size}"
    if expected_classes_per_client is not None:
        assert all(c == expected_classes_per_client for c in classes_per_client), (
            f"{name}: classes per client {classes_per_client} != {expected_classes_per_client}"
        )
    if expected_per_class is not None:
        nonzero = dist[dist > 0]
        assert int(nonzero.min()) == expected_per_class and int(nonzero.max()) == expected_per_class, (
            f"{name}: per-class sample counts not uniformly {expected_per_class}"
        )

    unique_classes = int((dist.sum(axis=0) > 0).sum())
    summary = {
        "name": name,
        "num_clients": len(partitions),
        "sizes": sizes,
        "classes_per_client": classes_per_client,
        "class_distribution": dist,
        "unique_classes": unique_classes,
    }
    print(
        f"[check] {name:<26} K={len(partitions):>2}  union={int(coverage.sum())} "
        f"(each training index covered exactly once, no overlap)  "
        f"n_k={sizes}  classes/client={classes_per_client}  -> PASS"
    )
    return summary
