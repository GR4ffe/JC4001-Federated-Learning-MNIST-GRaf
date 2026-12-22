# JC4001 Federated Learning on MNIST — FedAvg Simulation

A self-contained, CPU-friendly simulation of **Federated Averaging (FedAvg)** on MNIST, built for the JC4001 Distributed Systems programming assignment. It trains a centralised CNN baseline, then simulates *K* clients that each hold a disjoint share of the training data, trains locally and sends only model parameters to a parameter server, which averages them with weights proportional to each client's sample count. Two experiments isolate the effect of the number of clients (*K* = 5, 10, 20) and of the data distribution (IID versus pathological non-IID), and the federated models are compared with the centralised baseline.

The core principle is enforced by construction: **raw training data never leaves a client — the server only receives model parameters (and the sample count `n_k`).** Everything runs as a single Python process on CPU (CUDA is used automatically if present).

## Results at a glance

All numbers below are generated from `results/*.csv` by `main.py` (never typed by hand).

### Part 5 comparison (`results/comparison.csv`)

| Setting | Final test accuracy | Epochs/Rounds to converge | Equivalent full-data passes | Approx. communication (MB) |
|---|---|---|---|---|
| Centralized | 99.25% | 1 | 1 | 0.00 |
| FL-IID (K=10) | 99.42% | 6 | 6 | 40.20 |
| FL-non-IID (K=10) | 95.02% | 33 | 33 | 221.10 |

Convergence rule: 99% of each run's peak test accuracy, first epoch/round reaching it. "Final test accuracy" is the peak test accuracy of the run; the last-epoch/round values are 99.10% (Centralized), 99.31% (FL-IID) and 92.47% (FL-non-IID).

### Experiment 1 — IID, K = 5 / 10 / 20 (`results/exp1_k5.csv`, `exp1_k10.csv`, `exp1_k20.csv`)

| K | Samples per client | Test acc. round 1 | Test acc. round 10 | Peak test acc. (round) | Rounds to converge | Traffic to converge (MB) | Traffic, 60 rounds (MB) |
|---|---|---|---|---|---|---|---|
| 5 | 12,000 | 94.79% | 99.23% | 99.45% (40) | 3 | 10.05 | 201.00 |
| 10 | 6,000 | 88.08% | 98.96% | 99.42% (54) | 6 | 40.20 | 402.00 |
| 20 | 3,000 | 78.75% | 98.57% | 99.35% (47) | 9 | 120.60 | 804.00 |

All three settings reach essentially the same accuracy (99.31–99.35% at round 60) but differ sharply in cost: more clients means fewer local steps per client per round (188 → 94 → 47 mini-batches), so each round makes less progress, while per-round traffic grows linearly with K (3.35 → 6.70 → 13.40 MB). The traffic needed to reach 99% of the peak therefore rises twelve-fold from K = 5 to K = 20.

### Experiment 2 — IID vs pathological non-IID, K = 10 (`results/exp2_iid.csv`, `results/exp2_noniid.csv`)

| Metric | IID (K = 10) | non-IID (K = 10) |
|---|---|---|
| Test accuracy, round 1 | 88.08% | 37.72% |
| Test accuracy, round 10 | 98.96% | 79.51% |
| Test accuracy, round 20 | 99.28% | 89.88% |
| Peak test accuracy (round) | 99.42% (54) | 95.02% (57) |
| Last-round test accuracy (round 60) | 99.31% | 92.47% |
| Rounds to converge (99% of peak) | 6 | 33 |
| Mean abs. change in test acc., rounds 21–60 | 0.04 pp | 1.17 pp |
| Largest single-round drop | −0.11 pp | −14.33 pp |

With two digits per client the model converges far more slowly, peaks 4.40 pp lower and still swings by ±2–4 pp from round to round at round 60 — the client-drift effect of non-IID data. The IID arm is the Experiment 1 K = 10 run (same configuration, partition and seed; `exp2_iid.csv` is verified to be numerically identical to `exp1_k10.csv`).

### Centralized baseline (`results/centralized.csv`)

Peak test accuracy **99.25%** at epoch 23 (last epoch 99.10%); test loss bottoms at 0.027 at epoch 4 and rises to 0.058 by epoch 30 while training accuracy reaches 99.89% — mild overfitting after the early epochs. Under the convergence rule the baseline converges at epoch 1 (98.59% ≥ 99% of 99.25%).

## Repository layout

```
├── README.md                  this file
├── requirements.txt           torch, torchvision, numpy, matplotlib, pandas
├── .gitignore                 data/, __pycache__/, .venv/, *.pt, smoke-test outputs, course materials
├── main.py                    one-click entry point (full run, --quick, --stage)
├── config.py                  all hyper-parameters and paths
├── src/
│   ├── data.py                MNIST download/preprocessing, IID & non-IID partitions, validation
│   ├── model.py               the CNN (87,818 parameters) used everywhere
│   ├── client.py              Client class: deep-copied local model, fresh Adam, local training
│   ├── server.py              FedAvg aggregation + self-checks
│   ├── centralized.py         centralised baseline training loop
│   ├── federated.py           client construction and the communication-round loop
│   └── utils.py               seeding, device, evaluation, CSV helpers, all plots
├── results/                   CSV files + run_metadata.json from the reported run
├── figures/                   PNG figures (200 dpi) from the reported run
└── report/
    ├── report.pdf             the written report, English, IEEE two-column (11 pages)
    ├── report.md              Markdown source of the English report
    ├── report_zh.pdf          Chinese translation of the report, IEEE two-column (for reading; 12 pages)
    ├── report_zh.md           Markdown source of the Chinese translation
    ├── build_pdf.py           optional helper: Markdown → styled HTML → PDF
    └── figures/               copies of the figures embedded in the report
```

## Requirements and installation

* Python 3.10+ (tested with **Python 3.12.14** on Windows 11)
* `torch` 2.x, `torchvision`, `numpy`, `matplotlib`, `pandas` (versions from the reported run: torch 2.16.0+cpu, torchvision 0.29.2+cpu, numpy 2.5.5, matplotlib 3.11.2, pandas 3.1.2)

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
# CPU-only PyTorch wheels keep the download small (optional but recommended on machines without a GPU):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

MNIST is downloaded automatically by `torchvision` into `./data` on the first run (about 12 MB) and is **not** committed to the repository.

## Running

```bash
python main.py                  # full pipeline: data → baseline → Exp1 → Exp2 → comparison → figures
python main.py --quick          # smoke test (2 epochs, 3 rounds) → results_quick/ and figures_quick/
python main.py --stage exp1     # one stage only: centralized | exp1 | exp2 | compare | figures
python main.py --stage figures  # rebuild every PNG from results/*.csv
```

In PyCharm, open the project folder, select the virtual-environment interpreter and press **Run** on `main.py`; no arguments are needed. The full run prints the FedAvg self-check, the partition checks (`PASS` lines), per-epoch/per-round progress, and finally the Part 5 comparison table.

`--quick` writes to `results_quick/` and `figures_quick/`, so a smoke test can never overwrite the official results.

### Measured runtime of the full run

Measured on the development laptop CPU (Intel i7-1165G7, 4 cores / 8 threads, 16 GB RAM; four threads, no GPU): **94.3 minutes (5,659 s)** for the complete pipeline:

| Stage | Time (min) |
|---|---|
| Data loading (already downloaded) | 0.4 |
| Centralized baseline (30 epochs) | 13.3 |
| Experiment 1, K = 5 (60 rounds) | 21.4 |
| Experiment 1, K = 10 (60 rounds) | 20.9 |
| Experiment 1, K = 20 (60 rounds) | 18.9 |
| Experiment 2, non-IID (60 rounds) | 19.4 |
| Comparison table and figures | 0.1 |
| **Total** | **94.3** |

A K = 10 federated round takes about 20 s (≈15 s of local training for ten sequential clients plus ≈5 s for the 70,000-image evaluation); a centralized epoch takes about 27 s. Timings are written to `results/run_metadata.json`. Slower or busier machines will take longer.

> **Note on `R`.** The assignment brief defaults to 100 communication rounds. On the four-core laptop CPU used here (Intel i7-1165G7, 4 cores / 8 threads, 16 GB RAM) a federated round with *K* = 10 costs roughly 15–25 s (ten local training passes over 60,000 images plus a full 70,000-image evaluation), so the full matrix with *R* = 100 would exceed two hours. Following the runtime guidance in the brief, **R = 60 was used uniformly for every federated run**; this is recorded in `config.py`, in `results/run_metadata.json` and in Section 5/6/7 of the report. Experiment 2's IID arm reuses the Experiment 1 *K* = 10 run (the brief explicitly allows this: same configuration, partition and seed; the script verifies the two CSV files are numerically identical).

## What is implemented

| Item | Value |
|---|---|
| Model (centralised and federated) | Conv2d(1,16,5)+ReLU+MaxPool2d(2) → Conv2d(16,32,5)+ReLU+MaxPool2d(2) → flatten 512 → Linear(512,128)+ReLU → Linear(128,64)+ReLU → Linear(64,10) logits |
| Trainable parameters | **87,818** (351,272 bytes = 0.335 MB in float32) |
| Loss | `nn.CrossEntropyLoss` on raw logits |
| Optimiser / learning rate | Adam, 1e-3 (all runs) |
| Mini-batch size *B* | 64 (centralised and local) |
| Centralised baseline | 30 epochs on the full 60,000-image training set |
| Clients *K* | 10 (Experiment 1 also 5 and 20) |
| Participation *C* | 1.0 (all clients in every round) |
| Local epochs *E* | 1 |
| Rounds *R* | 60 (uniform; see note above) |
| Initialisation *w0* | one CNN created under seed 42; every FL run starts from this *w0* |
| Client optimiser | a new Adam is created for every local training call |
| Seed | 42 (Python `random`, NumPy, PyTorch) |
| Evaluation | after every epoch / round on the **full 60,000-image training set** and the **10,000-image test set** (`eval()` + inference mode, sample-weighted loss) |
| Preprocessing | `ToTensor()` + `Normalize((0.1307,), (0.3081,))` |

**Partitions.**

* *IID*: one seeded permutation (`numpy.random.default_rng(42)`) of the 60,000 training indices, split into *K* equal chunks → 12,000 / 6,000 / 3,000 images per client for *K* = 5 / 10 / 20.
* *Pathological non-IID (K = 10)*: training indices sorted by label; each class split into two halves; client *i* receives half 0 of class *i* and half 1 of class (*i* + 1) mod 10 → exactly two classes per client. Real MNIST is not perfectly class-balanced (5,421–6,742 images per class), so each class is halved as evenly as possible (⌊n_c/2⌋ / ⌈n_c/2⌉) and client sizes are 5,632–6,350 instead of exactly 6,000. Coverage of all 60,000 images exactly once, with no overlap, is asserted for every partition.

**Self-checks run at start-up** (`main.py` prints them): FedAvg of *K* identical copies with unequal sample counts reproduces the model (`max |diff| = 1.5e-08`); aggregation weights sum to 1.0; a hand-computed weighted mean is exact; parameter count equals 87,818; all partition assertions pass.

## Outputs: figures and their source CSVs

| Figure | Shows | Source CSV(s) |
|---|---|---|
| `figures/centralized_curves.png` | Centralised baseline: train/test accuracy and loss vs epoch (two panels) | `results/centralized.csv` |
| `figures/exp1_accuracy.png` | **Training accuracy** vs communication round, K = 5/10/20 | `results/exp1_k5.csv`, `exp1_k10.csv`, `exp1_k20.csv` |
| `figures/exp1_loss.png` | **Training loss** vs communication round, K = 5/10/20 | same as above |
| `figures/exp1_test_accuracy.png` | Test accuracy vs round, K = 5/10/20 | same as above |
| `figures/exp1_test_loss.png` | Test loss vs round, K = 5/10/20 | same as above |
| `figures/exp2_accuracy.png` | **Training accuracy** vs round, IID vs non-IID (K = 10) | `results/exp2_iid.csv`, `exp2_noniid.csv` |
| `figures/exp2_loss.png` | **Training loss** vs round, IID vs non-IID | same as above |
| `figures/exp2_test_accuracy.png` | Test accuracy vs round, IID vs non-IID | same as above |
| `figures/exp2_test_loss.png` | Test loss vs round, IID vs non-IID | same as above |
| `figures/data_distribution.png` | Per-client class distribution (stacked bars), IID vs non-IID | partitions rebuilt from MNIST labels with seed 42 (no CSV; deterministic) |
| `figures/comparison_bar.png` | Final test accuracy: Centralized / FL-IID / FL-non-IID | `results/comparison.csv` |
| `figures/architecture.png` | System diagram: parameter server ↔ K clients, uplink/downlink contents | schematic drawn by `src/utils.py` (87,818 parameters) |

CSV formats:

* `results/centralized.csv` — `epoch,train_loss,train_acc,test_loss,test_acc`
* `results/exp1_k{5,10,20}.csv` — `round,train_loss,train_acc,test_loss,test_acc`
* `results/exp2_iid.csv`, `results/exp2_noniid.csv` — same columns as Exp1
* `results/comparison.csv` — `Setting, Final test accuracy, Epochs/Rounds to converge, Equivalent full-data passes, Approx. communication (MB)`
* `results/run_metadata.json` — environment, hyper-parameters and stage timings of the reported run

**Convergence rule** (as specified in the brief, implemented in `src/utils.py::convergence_point`): take the run's highest test accuracy (peak); the convergence step is the first epoch/round at which test accuracy reaches 99% of that peak. `Equivalent full-data passes` is that step for the centralised run and `step × E` for federated runs (E = 1, C = 1.0, so one round is one pass over all 60,000 images). `Approx. communication (MB)` = `87,818 × 4 × K × 2 × rounds_to_converge / 1024²` (0 for the centralised baseline).

## Reproducibility

* All randomness is seeded with 42 (`set_seed`); each experiment resets the seed and rebuilds the same initial model `w0`, so repeated runs on the same machine and thread setting produce bit-identical CSVs.
* `torch.set_num_threads(4)` (`config.CPU_THREADS`) is fixed because the small-batch CPU convolutions are fastest with 4 threads and floating-point reductions can depend on the thread count.
* The IID partition uses its own `numpy.random.default_rng(42)`, independent of the torch RNG.
* `exp2_iid.csv` is checked to be numerically identical to `exp1_k10.csv` (zero-tolerance `allclose`, printed as `PASS`).

## Report

* **English (the submission version):** `report/report.pdf` — 11 pages in IEEE two-column format (US Letter, two columns, Roman section numbers, `Fig.`/`TABLE` captions), all figures, and the 500-word summary of McMahan et al. (2017) in Appendix A (480 words, word count stated). Markdown source: `report/report.md`.
* **Chinese translation (reading copy):** `report/report_zh.pdf` — 12 pages in the same two-column layout; same numbers, tables and figures, with Chinese text throughout (figure labels stay in English, as in the English version). Markdown source: `report/report_zh.md`. Appendix A contains a Chinese translation of the summary; the 480-word English summary required by the brief remains in the English version.

Both PDFs are rendered from their Markdown sources with `report/build_pdf.py` (optional; needs `pip install markdown playwright` and a local Chrome/Edge):

```bash
python report/build_pdf.py                 # report.md    -> report.pdf    (English layout)
python report/build_pdf.py report_zh.md    # report_zh.md -> report_zh.pdf (Chinese layout/fonts)
```
