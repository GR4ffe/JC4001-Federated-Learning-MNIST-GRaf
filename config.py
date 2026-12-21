"""Central configuration for the JC4001 federated learning coursework.

Every hyper-parameter used by the experiments lives here (see the assignment
brief, Section 3.2).  The defaults are the values used for the reported
results; ``main.py --quick`` overrides a small subset at run time for smoke
testing without touching this file.
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Paths (anchored at the project root, i.e. the folder holding main.py)
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
FIGURES_DIR = os.path.join(ROOT_DIR, "figures")
# Smoke-test outputs go to separate folders so they never overwrite the
# official results / figures.
QUICK_RESULTS_DIR = os.path.join(ROOT_DIR, "results_quick")
QUICK_FIGURES_DIR = os.path.join(ROOT_DIR, "figures_quick")

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
NUM_CLASSES = 10
INPUT_CHANNELS = 1
INPUT_SIZE = 28
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
TRAIN_SIZE = 60_000
TEST_SIZE = 10_000

# ---------------------------------------------------------------------------
# Model / optimisation (shared by the centralized baseline and FL)
# ---------------------------------------------------------------------------
OPTIMIZER = "Adam"
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
CENTRALIZED_EPOCHS = 30

# ---------------------------------------------------------------------------
# Federated learning protocol
# ---------------------------------------------------------------------------
NUM_CLIENTS = 10            # base K
CLIENT_FRACTION = 1.0       # C = 1.0 -> every client participates each round
LOCAL_EPOCHS = 1            # E
# Brief default is R = 100.  On the 4-core CPU development laptop one round
# (10 clients x 6,000 samples + full 60k/10k evaluation) takes ~20 s, so the
# full R = 100 matrix would take well over 2 hours.  Following the runtime
# guidance of the brief (lower R uniformly to 60-80 for all FL experiments
# and report it), R = 60 is used for every FL run.
COMMUNICATION_ROUNDS = 60
EXP1_CLIENT_COUNTS = (5, 10, 20)

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
EVAL_BATCH_SIZE = 2000      # large batches keep the CPU evaluation cheap
# Small-batch convolutions on a 4-core laptop are fastest with 4 threads;
# using all 8 hyper-threads makes training slower (thread contention).
CPU_THREADS = 4

# ---------------------------------------------------------------------------
# Quick (smoke-test) overrides -- used only when ``main.py --quick`` is passed
# ---------------------------------------------------------------------------
QUICK_CENTRALIZED_EPOCHS = 2
QUICK_COMMUNICATION_ROUNDS = 3

# ---------------------------------------------------------------------------
# Output file names
# ---------------------------------------------------------------------------
CENTRALIZED_CSV = "centralized.csv"
EXP1_CSV_PATTERN = "exp1_k{k}.csv"
EXP2_IID_CSV = "exp2_iid.csv"
EXP2_NONIID_CSV = "exp2_noniid.csv"
COMPARISON_CSV = "comparison.csv"
METADATA_JSON = "run_metadata.json"

CSV_COLUMNS_LOCAL = ["train_loss", "train_acc", "test_loss", "test_acc"]
COMPARISON_COLUMNS = [
    "Setting",
    "Final test accuracy",
    "Epochs/Rounds to converge",
    "Equivalent full-data passes",
    "Approx. communication (MB)",
]

# Convergence definition (see brief Section 4): first step at which the test
# accuracy reaches CONVERGENCE_FRACTION of the run's peak test accuracy.
CONVERGENCE_FRACTION = 0.99
