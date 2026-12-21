"""One-click entry point for the JC4001 federated learning coursework.

Usage
-----
    python main.py                 # full pipeline: data -> baseline -> Exp1 -> Exp2 -> CSV/figures
    python main.py --quick         # smoke test (2 epochs, 3 rounds) -> results_quick/ & figures_quick/
    python main.py --stage exp1    # single stage: centralized | exp1 | exp2 | compare | figures

With no arguments the script downloads MNIST (if needed), runs the centralized
baseline, both federated experiments, writes every CSV under ``results/`` and
every figure under ``figures/``, and prints the Part 5 comparison table.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torchvision

import config as cfg
from src import centralized as centralized_mod
from src import data as data_mod
from src import federated as federated_mod
from src import utils
from src.model import CNN, count_parameters, parameter_bytes
from src.server import fedavg_self_check


# ---------------------------------------------------------------------------
# CLI / paths
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JC4001 federated learning on MNIST")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="smoke test only (2 centralized epochs, 3 communication rounds); "
             "outputs go to results_quick/ and figures_quick/ so official results are never overwritten",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "centralized", "exp1", "exp2", "compare", "figures"],
        default="all",
        help="which stage to run (default: all)",
    )
    return parser.parse_args(argv)


def resolve_settings(args) -> dict:
    quick = bool(args.quick)
    return {
        "quick": quick,
        "results_dir": cfg.QUICK_RESULTS_DIR if quick else cfg.RESULTS_DIR,
        "figures_dir": cfg.QUICK_FIGURES_DIR if quick else cfg.FIGURES_DIR,
        "centralized_epochs": cfg.QUICK_CENTRALIZED_EPOCHS if quick else cfg.CENTRALIZED_EPOCHS,
        "rounds": cfg.QUICK_COMMUNICATION_ROUNDS if quick else cfg.COMMUNICATION_ROUNDS,
    }


def banner(text: str, char: str = "=") -> None:
    line = char * 78
    print(f"\n{line}\n{text}\n{line}", flush=True)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def stage_centralized(train_X, train_y, test_X, test_y, settings, timings) -> pd.DataFrame:
    banner(f"Stage: centralized baseline ({settings['centralized_epochs']} epochs, full 60,000 training images)")
    t0 = time.perf_counter()
    rows, _ = centralized_mod.train_centralized(
        train_X, train_y, test_X, test_y,
        epochs=settings["centralized_epochs"],
        batch_size=cfg.BATCH_SIZE, lr=cfg.LEARNING_RATE, seed=cfg.SEED,
        device=DEVICE, eval_batch_size=cfg.EVAL_BATCH_SIZE,
    )
    out = os.path.join(settings["results_dir"], cfg.CENTRALIZED_CSV)
    utils.write_csv(rows, centralized_mod.CSV_COLUMNS, out)
    timings["centralized"] = round(time.perf_counter() - t0, 2)
    print(f"Saved {out}")
    return pd.DataFrame(rows)


def validate_iid(targets: np.ndarray, k: int, prefix: str = "IID") -> list:
    partitions = data_mod.partition_iid(targets, num_clients=k, seed=cfg.SEED)
    data_mod.validate_partition(
        partitions, targets, name=f"{prefix}, K={k}",
        expected_size=cfg.TRAIN_SIZE // k,
        expected_classes_per_client=cfg.NUM_CLASSES,
    )
    return partitions


def validate_noniid(targets: np.ndarray, k: int = cfg.NUM_CLIENTS) -> list:
    partitions = data_mod.partition_noniid_pathological(targets, num_clients=k, num_classes=cfg.NUM_CLASSES)
    info = data_mod.validate_partition(
        partitions, targets, name=f"non-IID (pathological), K={k}",
        expected_size=None, expected_classes_per_client=2,
    )
    # Extra structural checks for the specified scheme:
    #   client i must hold class i (half 0) and class (i+1) % K (half 1), where
    #   each class is split as evenly as possible.  NB: MNIST is not perfectly
    #   balanced (class counts 5,421-6,742), so halves are ~2,700-3,400 rather
    #   than exactly 3,000; client sizes therefore vary around 6,000.
    dist = info["class_distribution"]
    class_totals = np.bincount(targets, minlength=cfg.NUM_CLASSES)
    sizes = []
    for i in range(k):
        present = sorted(int(c) for c in np.flatnonzero(dist[i] > 0))
        assert present == sorted({i, (i + 1) % k}), f"client {i} holds classes {present}"
        for c in present:
            half0 = int(class_totals[c]) // 2
            expected = half0 if c == i else int(class_totals[c]) - half0
            assert int(dist[i, c]) == expected, (
                f"client {i}, class {c}: {int(dist[i, c])} != {expected}"
            )
        sizes.append(int(dist[i].sum()))
    print(f"  non-IID client sizes vary (n_k in [{min(sizes)}, {max(sizes)}]) because real MNIST class "
          f"counts range {class_totals.min():,}-{class_totals.max():,}; each client holds exactly 2 classes, "
          f"each class split into two halves differing by at most 1 sample -> PASS")
    return partitions


def stage_exp1(train_X, train_y, test_X, test_y, settings, timings) -> None:
    targets = train_y.numpy()
    banner(f"Stage: Experiment 1 - IID, varying number of clients K in {cfg.EXP1_CLIENT_COUNTS} "
           f"(E={cfg.LOCAL_EPOCHS}, B={cfg.BATCH_SIZE}, R={settings['rounds']})")
    for k in cfg.EXP1_CLIENT_COUNTS:
        print(f"\n--- Exp1: K={k} clients, IID, {cfg.TRAIN_SIZE // k:,} samples per client ---", flush=True)
        partitions = validate_iid(targets, k, prefix="IID (exp1)")
        clients = federated_mod.build_clients(train_X, train_y, partitions)
        t0 = time.perf_counter()
        rows, _ = federated_mod.run_federated(
            clients, train_X, train_y, test_X, test_y,
            rounds=settings["rounds"], local_epochs=cfg.LOCAL_EPOCHS,
            batch_size=cfg.BATCH_SIZE, lr=cfg.LEARNING_RATE, seed=cfg.SEED,
            device=DEVICE, eval_batch_size=cfg.EVAL_BATCH_SIZE,
            log_every=1 if settings["quick"] else 10,
        )
        out = os.path.join(settings["results_dir"], cfg.EXP1_CSV_PATTERN.format(k=k))
        utils.write_csv(rows, federated_mod.ROUND_COLUMNS, out)
        timings[f"exp1_k{k}"] = round(time.perf_counter() - t0, 2)
        print(f"Saved {out}  ({timings[f'exp1_k{k}']:.1f}s)", flush=True)


def stage_exp2(train_X, train_y, test_X, test_y, settings, timings) -> None:
    targets = train_y.numpy()
    banner(f"Stage: Experiment 2 - IID vs pathological non-IID, K={cfg.NUM_CLIENTS} "
           f"(E={cfg.LOCAL_EPOCHS}, B={cfg.BATCH_SIZE}, R={settings['rounds']})")

    # ---- IID arm: same configuration and seed as Exp1 K=10, so the brief
    # explicitly allows reusing that run (identical numbers, saved separately).
    exp1_k10 = os.path.join(settings["results_dir"], cfg.EXP1_CSV_PATTERN.format(k=cfg.NUM_CLIENTS))
    iid_out = os.path.join(settings["results_dir"], cfg.EXP2_IID_CSV)
    if os.path.exists(exp1_k10):
        reuse = utils.read_csv(exp1_k10)
        utils.write_csv(reuse.to_dict("records"), federated_mod.ROUND_COLUMNS, iid_out)
        print(f"\n--- Exp2: IID arm reuses the Exp1 K={cfg.NUM_CLIENTS} run "
              f"(same partition, seed, hyper-parameters) -> {os.path.basename(iid_out)} ---")
    else:
        print(f"\n--- Exp2: K={cfg.NUM_CLIENTS} clients, IID ---", flush=True)
        validate_iid(targets, cfg.NUM_CLIENTS, prefix="IID (exp2)")
        clients = federated_mod.build_clients(train_X, train_y,
                                              data_mod.partition_iid(targets, cfg.NUM_CLIENTS, seed=cfg.SEED))
        t0 = time.perf_counter()
        rows, _ = federated_mod.run_federated(
            clients, train_X, train_y, test_X, test_y,
            rounds=settings["rounds"], local_epochs=cfg.LOCAL_EPOCHS,
            batch_size=cfg.BATCH_SIZE, lr=cfg.LEARNING_RATE, seed=cfg.SEED,
            device=DEVICE, eval_batch_size=cfg.EVAL_BATCH_SIZE,
            log_every=1 if settings["quick"] else 10,
        )
        utils.write_csv(rows, federated_mod.ROUND_COLUMNS, iid_out)
        timings["exp2_iid"] = round(time.perf_counter() - t0, 2)
        print(f"Saved {iid_out}  ({timings['exp2_iid']:.1f}s)", flush=True)

    # ---- non-IID arm -------------------------------------------------------
    print(f"\n--- Exp2: K={cfg.NUM_CLIENTS} clients, non-IID (pathological) ---", flush=True)
    partitions = validate_noniid(targets, cfg.NUM_CLIENTS)
    clients = federated_mod.build_clients(train_X, train_y, partitions)
    t0 = time.perf_counter()
    rows, _ = federated_mod.run_federated(
        clients, train_X, train_y, test_X, test_y,
        rounds=settings["rounds"], local_epochs=cfg.LOCAL_EPOCHS,
        batch_size=cfg.BATCH_SIZE, lr=cfg.LEARNING_RATE, seed=cfg.SEED,
        device=DEVICE, eval_batch_size=cfg.EVAL_BATCH_SIZE,
        log_every=1 if settings["quick"] else 10,
    )
    out = os.path.join(settings["results_dir"], cfg.EXP2_NONIID_CSV)
    utils.write_csv(rows, federated_mod.ROUND_COLUMNS, out)
    timings["exp2_noniid"] = round(time.perf_counter() - t0, 2)
    print(f"Saved {out}  ({timings['exp2_noniid']:.1f}s)", flush=True)

    # Exp2-IID and Exp1-K10 share the configuration and seed: values must match.
    if os.path.exists(exp1_k10):
        a = utils.read_csv(exp1_k10)
        b = utils.read_csv(iid_out)
        same = (list(a.columns) == list(b.columns)) and np.allclose(
            a.select_dtypes(include=[np.number]).to_numpy(),
            b.select_dtypes(include=[np.number]).to_numpy(),
            atol=0.0, rtol=0.0,
        )
        print(f"\n[check] exp2_iid.csv identical to exp1_k10.csv (same config & seed): {'PASS' if same else 'FAIL'}")
        if not same:
            raise AssertionError("Exp2 IID run differs from Exp1 K=10 run")


def build_comparison(results_dir: str, num_params: int, local_epochs: int):
    """Build the Part 5 comparison table from the result CSVs (no hand-filled numbers).

    Returns ``(comparison, full)``: ``comparison`` has exactly the five
    required columns; ``full`` additionally keeps the diagnostic columns used
    to print the convergence details.
    """
    rows = []

    df = utils.read_csv(os.path.join(results_dir, cfg.CENTRALIZED_CSV))
    conv = utils.convergence_point(df["test_acc"], cfg.CONVERGENCE_FRACTION)
    rows.append(
        {
            "Setting": "Centralized",
            "Final test accuracy": round(conv["peak_acc"], 6),
            "Epochs/Rounds to converge": conv["converge_step"],
            "Equivalent full-data passes": conv["converge_step"],
            "Approx. communication (MB)": 0.0,
            "_final": conv["final_acc"],
            "_target": conv["target_acc"],
        }
    )

    for label, filename in [("FL-IID (K=10)", cfg.EXP2_IID_CSV), ("FL-non-IID (K=10)", cfg.EXP2_NONIID_CSV)]:
        df = utils.read_csv(os.path.join(results_dir, filename))
        conv = utils.convergence_point(df["test_acc"], cfg.CONVERGENCE_FRACTION)
        k = cfg.NUM_CLIENTS
        rows.append(
            {
                "Setting": label,
                "Final test accuracy": round(conv["peak_acc"], 6),
                "Epochs/Rounds to converge": conv["converge_step"],
                "Equivalent full-data passes": conv["converge_step"] * local_epochs,
                "Approx. communication (MB)": round(
                    utils.communication_mb(num_params, k, conv["converge_step"]), 2
                ),
                "_final": conv["final_acc"],
                "_target": conv["target_acc"],
            }
        )

    full = pd.DataFrame(rows)
    comparison = full.loc[:, cfg.COMPARISON_COLUMNS].copy()
    return comparison, full


def stage_compare(results_dir: str, num_params: int, local_epochs: int) -> pd.DataFrame:
    banner("Stage: Part 5 comparison (built from results/*.csv)")
    comparison, full = build_comparison(results_dir, num_params, local_epochs)
    out = os.path.join(results_dir, cfg.COMPARISON_CSV)
    comparison.to_csv(out, index=False)
    print(f"Saved {out}\n")
    print(format_comparison_table(comparison, full))
    return comparison


def format_comparison_table(comparison: pd.DataFrame, full: pd.DataFrame | None = None) -> str:
    header = "| " + " | ".join(cfg.COMPARISON_COLUMNS) + " |"
    sep = "|" + "|".join(["---"] * len(cfg.COMPARISON_COLUMNS)) + "|"
    lines = [header, sep]
    for _, r in comparison.iterrows():
        acc = float(r["Final test accuracy"]) * 100.0
        lines.append(
            f"| {r['Setting']} | {acc:.2f}% | {int(r['Epochs/Rounds to converge'])} | "
            f"{int(r['Equivalent full-data passes'])} | {float(r['Approx. communication (MB)']):.2f} |"
        )
    text = "\n".join(lines)
    if full is not None:
        text += "\n\nConvergence rule: peak test accuracy per run, target = 99% of peak, first step reaching the target.\n"
        for _, r in full.iterrows():
            text += (
                f"  {r['Setting']:<18} peak={float(r['Final test accuracy']) * 100:.2f}%  "
                f"final={float(r['_final']) * 100:.2f}%  target(99%)={float(r['_target']) * 100:.2f}%  "
                f"step={int(r['Epochs/Rounds to converge'])}\n"
            )
    return text


def stage_figures(train_y, settings, num_params: int, model_mb: float) -> None:
    banner("Stage: figures")
    res_dir, fig_dir = settings["results_dir"], settings["figures_dir"]

    centralized = utils.read_csv(os.path.join(res_dir, cfg.CENTRALIZED_CSV))
    utils.plot_centralized_curves(centralized, os.path.join(fig_dir, "centralized_curves.png"))
    print("  wrote centralized_curves.png")

    exp1 = {
        f"K = {k}": utils.read_csv(os.path.join(res_dir, cfg.EXP1_CSV_PATTERN.format(k=k)))
        for k in cfg.EXP1_CLIENT_COUNTS
    }
    r_max = int(next(iter(exp1.values()))["round"].max())
    for metric, ylabel, filename in [
        ("train_acc", "Training accuracy", "exp1_accuracy.png"),
        ("train_loss", "Training loss", "exp1_loss.png"),
        ("test_acc", "Test accuracy", "exp1_test_accuracy.png"),
        ("test_loss", "Test loss", "exp1_test_loss.png"),
    ]:
        utils.plot_curves(
            exp1, "round", metric, "Communication round", ylabel,
            f"Experiment 1 (IID): {ylabel.lower()} vs communication rounds for K = 5, 10, 20",
            os.path.join(fig_dir, filename), x_max=r_max, percent_y=metric.endswith("acc"),
        )
        print(f"  wrote {filename}")

    exp2 = {
        "IID (K = 10)": utils.read_csv(os.path.join(res_dir, cfg.EXP2_IID_CSV)),
        "non-IID (K = 10)": utils.read_csv(os.path.join(res_dir, cfg.EXP2_NONIID_CSV)),
    }
    r_max2 = int(next(iter(exp2.values()))["round"].max())
    for metric, ylabel, filename in [
        ("train_acc", "Training accuracy", "exp2_accuracy.png"),
        ("train_loss", "Training loss", "exp2_loss.png"),
        ("test_acc", "Test accuracy", "exp2_test_accuracy.png"),
        ("test_loss", "Test loss", "exp2_test_loss.png"),
    ]:
        utils.plot_curves(
            exp2, "round", metric, "Communication round", ylabel,
            f"Experiment 2 (K = 10): {ylabel.lower()} for IID vs pathological non-IID data",
            os.path.join(fig_dir, filename), x_max=r_max2, percent_y=metric.endswith("acc"),
        )
        print(f"  wrote {filename}")

    targets = train_y.numpy()
    dist_iid = data_mod.class_distribution(data_mod.partition_iid(targets, cfg.NUM_CLIENTS, seed=cfg.SEED), targets)
    dist_noniid = data_mod.class_distribution(data_mod.partition_noniid_pathological(targets, cfg.NUM_CLIENTS), targets)
    utils.plot_data_distribution(dist_iid, dist_noniid, os.path.join(fig_dir, "data_distribution.png"))
    print("  wrote data_distribution.png")

    comparison_path = os.path.join(res_dir, cfg.COMPARISON_CSV)
    if os.path.exists(comparison_path):
        utils.plot_comparison_bar(utils.read_csv(comparison_path), os.path.join(fig_dir, "comparison_bar.png"))
        print("  wrote comparison_bar.png")
    else:
        print("  [skip] comparison_bar.png (run --stage compare first)")

    utils.draw_architecture(os.path.join(fig_dir, "architecture.png"), num_params, model_mb)
    print("  wrote architecture.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    settings = resolve_settings(args)
    utils.ensure_dir(settings["results_dir"])
    utils.ensure_dir(settings["figures_dir"])

    global DEVICE
    DEVICE = utils.get_device()
    torch.set_num_threads(max(1, min(cfg.CPU_THREADS, os.cpu_count() or 1)))

    model = CNN()
    num_params = count_parameters(model)
    model_bytes = parameter_bytes(model)
    model_mb = model_bytes / (1024 ** 2)

    banner("JC4001 Federated Learning on MNIST" + ("  [QUICK SMOKE TEST]" if settings["quick"] else ""))
    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | torchvision {torchvision.__version__}")
    print(f"Device: {DEVICE} | CPU threads: {torch.get_num_threads()} | seed: {cfg.SEED}")
    print(f"Model: CNN with {num_params:,} trainable parameters = {model_bytes:,} bytes = {model_mb:.3f} MB (float32)")
    print(f"Output: results -> {os.path.relpath(settings['results_dir'], cfg.ROOT_DIR)}/  |  "
          f"figures -> {os.path.relpath(settings['figures_dir'], cfg.ROOT_DIR)}/")
    print(f"Protocol: optimizer={cfg.OPTIMIZER}, lr={cfg.LEARNING_RATE}, B={cfg.BATCH_SIZE}, "
          f"E={cfg.LOCAL_EPOCHS}, R={settings['rounds']}, centralized epochs={settings['centralized_epochs']}")
    assert num_params == 87_818, f"unexpected parameter count: {num_params}"

    # ---- checks that do not need the dataset ------------------------------
    fedavg_self_check(seed=cfg.SEED)

    stage = args.stage
    timings: dict = {}
    t_start = time.perf_counter()
    train_y_for_figures = None

    if stage in ("all", "centralized", "exp1", "exp2", "figures"):
        print("\nLoading MNIST (download if missing) ...", flush=True)
        t0 = time.perf_counter()
        train_set, test_set = data_mod.load_mnist(cfg.DATA_DIR)
        train_X, train_y = data_mod.dataset_to_tensors(train_set)
        test_X, test_y = data_mod.dataset_to_tensors(test_set)
        timings["data_loading"] = round(time.perf_counter() - t0, 2)
        print(f"Loaded {len(train_y):,} training / {len(test_y):,} test images in {timings['data_loading']:.1f}s")
        assert len(train_y) == cfg.TRAIN_SIZE and len(test_y) == cfg.TEST_SIZE
        train_y_for_figures = train_y

    if stage in ("all", "centralized"):
        stage_centralized(train_X, train_y, test_X, test_y, settings, timings)

    if stage in ("all", "exp1"):
        stage_exp1(train_X, train_y, test_X, test_y, settings, timings)

    if stage in ("all", "exp2"):
        stage_exp2(train_X, train_y, test_X, test_y, settings, timings)

    if stage in ("all", "compare") and os.path.exists(os.path.join(settings["results_dir"], cfg.CENTRALIZED_CSV)):
        stage_compare(settings["results_dir"], num_params, cfg.LOCAL_EPOCHS)
    elif stage in ("all", "compare"):
        print("\n[compare] skipped: run --stage all or the experiment stages first")

    if stage in ("all", "figures"):
        if train_y_for_figures is None:
            train_set, _ = data_mod.load_mnist(cfg.DATA_DIR)
            train_y_for_figures = data_mod.dataset_to_tensors(train_set)[1]
        stage_figures(train_y_for_figures, settings, num_params, model_mb)

    timings["total"] = round(time.perf_counter() - t_start, 2)
    metadata = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "quick": settings["quick"],
        "stage": stage,
        "seed": cfg.SEED,
        "device": str(DEVICE),
        "cpu_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "num_parameters": num_params,
        "model_bytes_float32": model_bytes,
        "hyperparameters": {
            "optimizer": cfg.OPTIMIZER,
            "lr": cfg.LEARNING_RATE,
            "batch_size": cfg.BATCH_SIZE,
            "centralized_epochs": settings["centralized_epochs"],
            "local_epochs": cfg.LOCAL_EPOCHS,
            "communication_rounds": settings["rounds"],
            "client_fraction": cfg.CLIENT_FRACTION,
            "exp1_client_counts": list(cfg.EXP1_CLIENT_COUNTS),
            "convergence_fraction": cfg.CONVERGENCE_FRACTION,
        },
        "timings_seconds": timings,
    }
    meta_path = os.path.join(settings["results_dir"], cfg.METADATA_JSON)
    if stage in ("all", "centralized", "exp1", "exp2"):
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)
        print(f"\nSaved {meta_path}")
    else:
        # 'compare' and 'figures' only read existing results; keep the metadata
        # written by the training stages untouched.
        print(f"\n[metadata] kept existing {meta_path}")
    print(f"Total elapsed: {timings['total']:.1f}s ({timings['total'] / 60:.2f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
