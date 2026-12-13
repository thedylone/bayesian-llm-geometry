"""Train SAE/SCAE on multiple synthetic datasets."""

import dataclasses
import os
import sys
import argparse
import glob
import concurrent.futures
import queue
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.sae.base import SAE_RESULTS_VERSION
from src.sae.models import ACTIVATIONS, SparseLinearAE, SparseCircularAE
from src.data.load import load_activations, synthetic_metadata

from scripts.config import (
    DEFAULT_PROCESSED_SYNTHETIC_DIR,
    DEFAULT_SAE_SYNTHETIC_RESULTS_DIR,
    DEFAULT_NUM_FEATURES,
    TRAINING_CONFIG,
    DEFAULT_MAX_CONCURRENT_MODELS,
)

METRIC_COLUMNS = (
    "sae_loss",
    "sae_mse",
    "sae_nmse",
    "sae_l1",
    "sae_L0",
    "scae_loss",
    "scae_mse",
    "scae_nmse",
    "scae_l1",
    "scae_L0",
)

REQUIRED_COLUMNS = (
    "results_version",
    "num_features",
    "l1_coeff",
    "activation",
    "k_active",
    "ground_truth",
    "n_samples",
    "dim",
    "sigma2",
    *METRIC_COLUMNS,
)


def _file_stem(path):
    """Return filename stem without .npz extension."""
    return os.path.basename(path).replace(".npz", "")


def _is_current_csv(
    results_file,
    num_features,
    l1_coeff,
    activation,
    k_active,
    expected_files=None,
):
    """Return True only if results_file exists, has all REQUIRED_COLUMNS,
    matches SAE_RESULTS_VERSION and the run hyperparameters, and covers
    expected_files (when supplied)."""
    if not os.path.exists(results_file):
        return False
    try:
        df = pd.read_csv(results_file)
    except (OSError, ValueError):
        return False
    if df.empty or not set(REQUIRED_COLUMNS).issubset(df.columns):
        return False
    if expected_files is not None and (
        "file" not in df.columns or set(df["file"]) != set(expected_files)
    ):
        return False
    if not (df["results_version"] == SAE_RESULTS_VERSION).all():
        return False
    if not (df["num_features"] == num_features).all():
        return False
    if not (df["activation"] == activation).all():
        return False
    if not (df["k_active"] == (k_active or 0)).all():
        return False
    return bool(np.allclose(df["l1_coeff"].to_numpy(dtype=float), l1_coeff))


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Sparse Autoencoders on synthetic activations."
    )
    parser.add_argument(
        "--in",
        dest="input_dir",
        default=DEFAULT_PROCESSED_SYNTHETIC_DIR,
        help="Input directory containing processed activations.",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_SAE_SYNTHETIC_RESULTS_DIR,
        help="Output directory for SAE results.",
    )
    parser.add_argument(
        "--num_features",
        type=int,
        default=DEFAULT_NUM_FEATURES,
        help="Number of features for the Sparse Autoencoder.",
    )
    parser.add_argument(
        "--l1-coeff",
        type=float,
        default=TRAINING_CONFIG.l1_coeff,
        help="L1 sparsity weight (divided by ambient dimension m).",
    )
    parser.add_argument(
        "--activation",
        default="relu",
        choices=ACTIVATIONS,
        help="Sparsity mechanism: relu (with L1) or topk.",
    )
    parser.add_argument(
        "--k-active",
        type=int,
        default=None,
        help="Active features per input when --activation=topk.",
    )
    parser.add_argument(
        "--max_concurrent_models",
        type=int,
        default=DEFAULT_MAX_CONCURRENT_MODELS,
        help="Maximum number of models to train simultaneously.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if up-to-date cached CSVs already exist.",
    )
    return parser.parse_args()


def process_single_file(
    activation_file,
    num_features,
    out_dir,
    config,
    model_kwargs,
    pbar_pos=1,
    force=False,
):
    """Worker function to process a single activation file and compute metrics."""
    data_filename = _file_stem(activation_file)

    results_file = os.path.join(out_dir, f"{data_filename}_results.csv")
    if not force and _is_current_csv(
        results_file,
        num_features,
        config.l1_coeff,
        model_kwargs["activation"],
        model_kwargs["k_active"],
        expected_files={data_filename},
    ):
        return pd.read_csv(results_file).to_dict(orient="records")[0]

    data = load_activations(activation_file)
    meta = synthetic_metadata(data, activation_file)
    X = data["activations"]
    training_dict = {
        "X_train": X,
        "config": config,
        "pbar_pos": pbar_pos,
        "pbar_leave": False,
        # Nested multi-line tqdm bars rely on ANSI cursor movement that
        # non-TTY streams (e.g. Colab cell pipes) do not render cleanly.
        "pbar_disable": not sys.stderr.isatty(),
    }
    input_dim = X.shape[1]

    sae = SparseLinearAE(
        input_dim=input_dim, num_features=num_features, **model_kwargs
    )
    sae.train_model(**training_dict)
    sae_eval = sae.evaluate_np(X, config=config)

    scae = SparseCircularAE(
        input_dim=input_dim, num_features=num_features, **model_kwargs
    )
    scae.train_model(**training_dict)
    scae_eval = scae.evaluate_np(X, config=config)

    row = {
        "results_version": SAE_RESULTS_VERSION,
        "file": data_filename,
        "num_features": num_features,
        "l1_coeff": config.l1_coeff,
        "activation": model_kwargs["activation"],
        "k_active": model_kwargs["k_active"] or 0,
        "ground_truth": meta["ground_truth"],
        "n_samples": meta["n_samples"],
        "dim": meta["dim"],
        "sigma2": meta["sigma2"],
        "sae_loss": sae_eval["loss"],
        "sae_mse": sae_eval["mse"],
        "sae_nmse": sae_eval["nmse"],
        "sae_l1": sae_eval["l1"],
        "sae_L0": sae_eval["info"]["L0"],
        "scae_loss": scae_eval["loss"],
        "scae_mse": scae_eval["mse"],
        "scae_nmse": scae_eval["nmse"],
        "scae_l1": scae_eval["l1"],
        "scae_L0": scae_eval["info"]["L0"],
    }
    pd.DataFrame([row]).to_csv(results_file, index=False)
    return row


def process_single_file_with_queue(
    activation_file,
    num_features,
    out_dir,
    config,
    model_kwargs,
    pos_queue,
    force=False,
):
    """Worker wrapper using a progress-bar position queue."""
    worker_pos = pos_queue.get()
    try:
        return process_single_file(
            activation_file,
            num_features,
            out_dir,
            config,
            model_kwargs,
            pbar_pos=worker_pos,
            force=force,
        )
    finally:
        pos_queue.put(worker_pos)


def process_activations_to_dataframe(
    activation_files,
    num_features,
    out_dir,
    config,
    model_kwargs,
    *,
    max_concurrent_models=DEFAULT_MAX_CONCURRENT_MODELS,
    force=False,
):
    """Process activation files in parallel and collect evaluation metrics."""
    if not activation_files:
        print("No activation files found. Exiting.")
        return None

    eval_list = []
    pos_queue = queue.Queue()
    for i in range(1, max_concurrent_models + 1):
        pos_queue.put(i)

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max_concurrent_models
    ) as executor:
        futures = [
            executor.submit(
                process_single_file_with_queue,
                f,
                num_features,
                out_dir,
                config,
                model_kwargs,
                pos_queue,
                force,
            )
            for f in activation_files
        ]
        with tqdm(
            total=len(futures),
            desc="Training SAE/SCAEs",
            position=0,
            leave=True,
        ) as pbar:
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                    eval_list.append(result)
                except (OSError, KeyError, ValueError) as e:
                    print(f"\nError processing a file: {e}")
                finally:
                    pbar.update(1)

    return pd.DataFrame(eval_list)


def summarise_results(eval_df):
    """Build flattened per-condition summary DataFrame (mean, SD, count)."""
    dataset_columns = ["ground_truth", "n_samples", "dim", "sigma2"]
    grouped = eval_df.groupby(dataset_columns)
    agg_spec = {"n_datasets": ("sae_mse", "count")}
    for col in METRIC_COLUMNS:
        agg_spec[f"{col}_mean"] = (col, "mean")
        agg_spec[f"{col}_std"] = (col, "std")
    return grouped.agg(**agg_spec).reset_index()


def main():
    """Train SAE and SCAE on synthetic datasets and output summary metrics."""
    args = parse_args()
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.out}")
    os.makedirs(args.out, exist_ok=True)
    config = dataclasses.replace(TRAINING_CONFIG, l1_coeff=args.l1_coeff)
    model_kwargs = {
        "activation": args.activation,
        "k_active": args.k_active,
    }

    activation_files = glob.glob(os.path.join(args.input_dir, "*.npz"))
    expected_files = {_file_stem(f) for f in activation_files}
    results_file = os.path.join(args.out, "sae_results.csv")
    if not args.force and _is_current_csv(
        results_file,
        args.num_features,
        args.l1_coeff,
        args.activation,
        args.k_active,
        expected_files=expected_files,
    ):
        print(f"Up-to-date results found at {results_file}. Loading...")
        eval_df = pd.read_csv(results_file)
    else:
        eval_df = process_activations_to_dataframe(
            activation_files,
            args.num_features,
            args.out,
            config,
            model_kwargs,
            max_concurrent_models=args.max_concurrent_models,
            force=args.force,
        )
        if eval_df is None:
            return
        eval_df.to_csv(results_file, index=False)

    summary_df = summarise_results(eval_df)
    summary_file = os.path.join(args.out, "sae_summary.csv")
    summary_df.to_csv(summary_file, index=False)
    print(f"\nSummary Statistics (saved to {summary_file}):")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
