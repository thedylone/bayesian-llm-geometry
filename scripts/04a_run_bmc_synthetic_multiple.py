"""Run BMC on multiple synthetic datasets."""

import os
import argparse
import glob
import concurrent.futures
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.bmc.base import BMC_RESULTS_VERSION, NOISE_MODELS
from src.bmc.models import LinearModel, CircularModel
from src.data.load import load_activations, synthetic_metadata

from scripts.config import (
    DEFAULT_PROCESSED_SYNTHETIC_DIR,
    DEFAULT_BMC_SYNTHETIC_RESULTS_DIR,
)

REQUIRED_COLUMNS = (
    "results_version",
    "noise",
    "s0",
    "ground_truth",
    "n_samples",
    "dim",
    "sigma2",
    "log_bf",
    "log_bf_bic",
)


def _file_stem(path):
    """Return filename stem without .npz extension."""
    return os.path.basename(path).replace(".npz", "")


def _is_current_csv(results_file, noise, s0, expected_files=None):
    """Return True only if results_file exists, has the required columns,
    matches BMC_RESULTS_VERSION, noise, and s0, and covers expected_files."""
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
    if not (df["results_version"] == BMC_RESULTS_VERSION).all():
        return False
    if not (df["noise"] == noise).all():
        return False
    if s0 is None:
        return bool(df["s0"].isna().all())
    return bool(np.allclose(df["s0"].to_numpy(dtype=float), s0))


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Bayesian model comparison on LLM activations."
    )
    parser.add_argument(
        "--in",
        dest="input_dir",
        default=DEFAULT_PROCESSED_SYNTHETIC_DIR,
        help="Input directory containing processed activations.",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_BMC_SYNTHETIC_RESULTS_DIR,
        help="Output directory for BMC results.",
    )
    parser.add_argument(
        "--noise",
        default="isotropic",
        choices=NOISE_MODELS,
        help="Noise covariance model: isotropic (σ²I) or diagonal.",
    )
    parser.add_argument(
        "--s0",
        type=float,
        default=None,
        help="Prior scale for location parameters (default: PC1 std).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if an up-to-date results CSV already exists.",
    )
    return parser.parse_args()


def process_single_file(activation_file, noise="isotropic", s0=None):
    """Worker function to process a single activation file and compute BF."""
    data = load_activations(activation_file)
    meta = synthetic_metadata(data, activation_file)
    activations = data["activations"]
    # Fit linear model
    linear_model = LinearModel(s0=s0, noise=noise)
    linear_params = linear_model.fit(X=activations)
    # Fit circular model
    circular_model = CircularModel(s0=s0, noise=noise)
    circular_params = circular_model.fit(X=activations)
    # Compute Bayes Factors
    log_bf = linear_model.log_evidence - circular_model.log_evidence
    log_bf_bic = linear_model.log_evidence_bic(
        activations, linear_params
    ) - circular_model.log_evidence_bic(activations, circular_params)
    return {
        "results_version": BMC_RESULTS_VERSION,
        "file": _file_stem(activation_file),
        "noise": noise,
        "s0": np.nan if s0 is None else s0,
        "ground_truth": meta["ground_truth"],
        "n_samples": meta["n_samples"],
        "dim": meta["dim"],
        "sigma2": meta["sigma2"],
        "log_bf": log_bf,
        "log_bf_bic": log_bf_bic,
    }


def process_activations_to_dataframe(
    activation_files, noise="isotropic", s0=None
):
    """Process activation files in parallel, compute log BF"""
    if not activation_files:
        print("No activation files found. Exiting.")
        return None

    log_bf_list = []

    with concurrent.futures.ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(process_single_file, f, noise, s0)
            for f in activation_files
        ]
        with tqdm(
            total=len(futures), desc="Processing synthetic datasets"
        ) as pbar:
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                    log_bf_list.append(result)
                except (OSError, KeyError, ValueError) as e:
                    print(f"\nError processing a file: {e}")
                finally:
                    pbar.update(1)

    return pd.DataFrame(log_bf_list)


def summarise_results(log_bf_df):
    """Build per-condition summary DataFrame (mean, SD, accuracy, count)."""
    df = log_bf_df.copy()
    df["correct"] = np.where(
        df["ground_truth"] == "linear", df["log_bf"] > 0, df["log_bf"] < 0
    )
    dataset_columns = ["ground_truth", "n_samples", "dim", "sigma2"]
    summary_df = (
        df.groupby(dataset_columns)
        .agg(
            avg_log_bf=("log_bf", "mean"),
            std_log_bf=("log_bf", "std"),
            avg_log_bf_bic=("log_bf_bic", "mean"),
            std_log_bf_bic=("log_bf_bic", "std"),
            accuracy=("correct", "mean"),
            n_datasets=("log_bf", "count"),
        )
        .reset_index()
    )
    return summary_df


def main():
    """Run Bayesian model comparison on synthetic datasets.

    Gets the log BF (Bayes Factor) for each synthetic dataset
    and outputs statistics on the log BF values across datasets.
    """
    args = parse_args()
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.out}")
    os.makedirs(args.out, exist_ok=True)
    activation_files = glob.glob(os.path.join(args.input_dir, "*.npz"))
    expected_files = {_file_stem(f) for f in activation_files}
    results_file = os.path.join(args.out, "bmc_results.csv")
    if not args.force and _is_current_csv(
        results_file, args.noise, args.s0, expected_files=expected_files
    ):
        print(f"Up-to-date results found at {results_file}. Loading...")
        log_bf_df = pd.read_csv(results_file)
    else:
        log_bf_df = process_activations_to_dataframe(
            activation_files, noise=args.noise, s0=args.s0
        )
        if log_bf_df is None:
            return
        log_bf_df.to_csv(results_file, index=False)

    summary_df = summarise_results(log_bf_df)
    summary_file = os.path.join(args.out, "bmc_summary.csv")
    summary_df.to_csv(summary_file, index=False)
    print(f"\nSummary Statistics (saved to {summary_file}):")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
