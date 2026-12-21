"""Shared utilities: seeding, device selection, evaluation, CSV I/O and plots."""
from __future__ import annotations

import os
import random
from typing import Dict, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # headless backend (safe on servers / PyCharm without a display)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


# ---------------------------------------------------------------------------
# Reproducibility & device
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch (CPU and, if present, CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use CUDA when available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Evaluation (shared by the centralized baseline and the federated runs)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate(model: nn.Module, loader, device: torch.device) -> tuple[float, float]:
    """Return (mean cross-entropy loss, accuracy) over the whole loader.

    The loss is the sample-weighted mean so that it is comparable between
    loaders of different sizes (60,000 training vs 10,000 test images).
    Inputs are converted to the channels-last memory format used by the model
    (a layout optimisation that speeds up the small CPU convolutions).
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        if x.dim() == 4:
            x = x.to(memory_format=torch.channels_last)
        y = y.to(device)
        logits = model(x)
        total_loss += float(criterion(logits, y).item())
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += y.size(0)
    if total == 0:
        raise ValueError("evaluate() received an empty loader")
    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------
def write_csv(rows: Sequence[Mapping], columns: Sequence[str], path: str) -> pd.DataFrame:
    """Write a list of row dicts to CSV with a fixed column order."""
    frame = pd.DataFrame(rows)
    if len(frame) == 0:
        frame = pd.DataFrame(columns=list(columns))
    extra = [c for c in frame.columns if c not in columns]
    if extra:
        raise ValueError(f"Unexpected column(s) {extra} for {path}")
    frame = frame.loc[:, list(columns)]
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    frame.to_csv(path, index=False)
    return frame


def read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing CSV: {path}")
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Convergence / comparison helpers (brief Section 4)
# ---------------------------------------------------------------------------
def convergence_point(accuracies: Iterable[float], fraction: float = 0.99) -> Dict[str, float]:
    """Apply the agreed convergence rule.

    * peak = the highest test accuracy reached during the run (also the
      accuracy of the final model when the curve has plateaued);
    * target = fraction * peak;
    * step = 1-based epoch / round at which test accuracy first reaches target.
    """
    acc = np.asarray(list(accuracies), dtype=np.float64)
    if acc.size == 0:
        raise ValueError("empty accuracy curve")
    peak = float(acc.max())
    target = fraction * peak
    hits = np.flatnonzero(acc >= target)
    step = int(hits[0]) + 1 if hits.size else int(acc.size)
    return {
        "peak_acc": peak,
        "final_acc": float(acc[-1]),
        "target_acc": target,
        "converge_step": step,
    }


def communication_mb(num_params: int, num_clients: int, rounds: int, dtype_bytes: int = 4) -> float:
    """Approximate DL/UL traffic in MB: params * 4 bytes * K * 2 * rounds / 1024^2."""
    return num_params * dtype_bytes * num_clients * 2 * rounds / (1024 ** 2)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": False,
    }
)

PALETTE = {
    "blue": "#1f77b4",
    "orange": "#ff7f0e",
    "green": "#2ca02c",
    "red": "#d62728",
    "purple": "#9467bd",
    "grey": "#7f7f7f",
}


def plot_curves(
    curves: Dict[str, pd.DataFrame],
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    title: str,
    path: str,
    x_max: int | None = None,
    percent_y: bool = False,
) -> None:
    """Plot one metric for several labelled runs on a single axis."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for (label, frame), color in zip(curves.items(), PALETTE.values()):
        ax.plot(frame[x_col], frame[y_col], label=label, color=color, linewidth=1.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if x_max is not None:
        ax.set_xlim(1, x_max)
    if percent_y:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")
    fig.tight_layout()
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_centralized_curves(frame: pd.DataFrame, path: str) -> None:
    """Centralised baseline: accuracy and loss (train & test) versus epoch."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    epochs = frame["epoch"]

    ax = axes[0]
    ax.plot(epochs, frame["train_acc"], label="Training accuracy", color=PALETTE["blue"], linewidth=1.8)
    ax.plot(epochs, frame["test_acc"], label="Test accuracy", color=PALETTE["orange"], linewidth=1.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Centralized baseline: accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3, linestyle="--")

    ax = axes[1]
    ax.plot(epochs, frame["train_loss"], label="Training loss", color=PALETTE["blue"], linewidth=1.8)
    ax.plot(epochs, frame["test_loss"], label="Test loss", color=PALETTE["orange"], linewidth=1.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Centralized baseline: loss")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, linestyle="--")

    fig.suptitle("Centralized CNN on MNIST (full 60,000 training images)", y=1.02)
    fig.tight_layout()
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_data_distribution(
    dist_iid: np.ndarray,
    dist_noniid: np.ndarray,
    path: str,
    num_classes: int = 10,
) -> None:
    """Per-client class distribution as stacked bars (IID vs pathological non-IID)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9), sharey=True)
    cmap = plt.get_cmap("tab10")
    num_clients = dist_iid.shape[0]
    x = np.arange(num_clients)
    panels = [
        (axes[0], dist_iid, "(a) IID partition (K = 10)"),
        (axes[1], dist_noniid, "(b) Pathological non-IID partition (K = 10)"),
    ]
    for ax, dist, title in panels:
        bottom = np.zeros(num_clients)
        for c in range(num_classes):
            ax.bar(
                x,
                dist[:, c],
                bottom=bottom,
                color=cmap(c),
                edgecolor="white",
                linewidth=0.4,
                label=f"Digit {c}" if ax is axes[0] else None,
            )
            bottom += dist[:, c]
        ax.set_xticks(x)
        ax.set_xticklabels([f"Client {i}" for i in range(num_clients)], rotation=0, fontsize=8.5)
        ax.set_xlabel("Client")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Number of training samples")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=10, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Class distribution across clients (60,000 training images)", y=1.01)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_bar(comparison: pd.DataFrame, path: str) -> None:
    """Final test accuracy of Centralized / FL-IID / FL-non-IID."""
    settings = comparison["Setting"].tolist()
    accs = [float(v) * 100.0 for v in comparison["Final test accuracy"]]
    colors = [PALETTE["grey"], PALETTE["blue"], PALETTE["orange"]]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    bars = ax.bar(settings, accs, color=colors[: len(settings)], width=0.55)
    lo = max(0.0, min(accs) - 2.0)
    ax.set_ylim(lo, 100.0)
    ax.set_ylabel("Final test accuracy (%)")
    ax.set_title("Final test accuracy: centralized vs federated learning (K = 10)")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, f"{acc:.2f}%",
                ha="center", va="bottom", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def draw_architecture(path: str, num_params: int, model_mb: float) -> None:
    """Schematic of the simulated FL system (parameter server + K clients)."""
    fig, ax = plt.subplots(figsize=(11.0, 5.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # ---- parameter server -------------------------------------------------
    sx, sy, sw, sh = 3.2, 4.05, 4.6, 1.35
    ax.add_patch(FancyBboxPatch((sx, sy), sw, sh, boxstyle="round,pad=0.03,rounding_size=0.12",
                                linewidth=1.6, edgecolor="#1f77b4", facecolor="#e6f0fa"))
    ax.text(sx + sw / 2, sy + sh - 0.30, "Parameter server", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color="#123b63")
    ax.text(sx + sw / 2, sy + 0.46,
            f"holds global model $w_t$  ({num_params:,} parameters, {model_mb:.3f} MB, float32)\n"
            r"FedAvg:  $w_{t+1} = \sum_{k=1}^{K} \frac{n_k}{n}\, w_{t+1}^{k}$",
            ha="center", va="center", fontsize=9.4, color="#123b63", linespacing=1.6)

    # ---- client boxes -----------------------------------------------------
    box_w, box_h, box_y = 1.95, 1.35, 0.95
    client_x = [0.30, 2.55, 4.80, 8.55]
    names = ["Client 0", "Client 1", "Client 2", "Client $K\\!-\\!1$"]
    for x0, name in zip(client_x, names):
        ax.add_patch(FancyBboxPatch((x0, box_y), box_w, box_h, boxstyle="round,pad=0.03,rounding_size=0.10",
                                    linewidth=1.3, edgecolor="#2ca02c", facecolor="#eaf6e8"))
        ax.text(x0 + box_w / 2, box_y + box_h - 0.30, name, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#1d5c1c")
        ax.text(x0 + box_w / 2, box_y + 0.46,
                "private data $D_k$ ($n_k$ samples)\nlocal training only",
                ha="center", va="center", fontsize=8.3, color="#1d5c1c", linespacing=1.4)
        ax.text(x0 + box_w / 2, box_y - 0.26, "raw data stays local", ha="center", va="center",
                fontsize=7.8, style="italic", color="#555555")
    ax.text(7.72, box_y + box_h / 2, r"$\cdots$", ha="center", va="center", fontsize=24, color="#333333")

    # ---- downlink ---------------------------------------------------------
    ax.annotate("", xy=(1.45, 2.36), xytext=(4.05, 4.02),
                arrowprops=dict(arrowstyle="-|>", linewidth=1.8, color="#1f77b4",
                                connectionstyle="arc3,rad=0.18", shrinkA=2, shrinkB=2))
    ax.text(0.30, 3.45, "Round $t$ downlink:\nbroadcast global model $w_t$",
            ha="left", va="center", fontsize=8.8, color="#123b63", linespacing=1.4)

    # ---- uplink -----------------------------------------------------------
    ax.annotate("", xy=(7.35, 4.02), xytext=(5.75, 2.36),
                arrowprops=dict(arrowstyle="-|>", linewidth=1.8, color="#d62728",
                                connectionstyle="arc3,rad=-0.18", shrinkA=2, shrinkB=2))
    ax.text(7.55, 3.45, "Uplink: local model $w_{t+1}^k$\nand sample count $n_k$",
            ha="left", va="center", fontsize=8.8, color="#8b1a1a", linespacing=1.4)

    ax.text(5.5, 0.14,
            "Only model parameters (and $n_k$) are exchanged \u2014 no raw training sample ever leaves a client.  "
            "Repeated for $R$ rounds.",
            ha="center", va="center", fontsize=8.8, style="italic", color="#333333")

    fig.tight_layout()
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
