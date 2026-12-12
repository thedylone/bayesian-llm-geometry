"""Train Sparse Autoencoders on LLM activations."""

import dataclasses
import os
import argparse
import glob
import numpy as np

from src.sae.base import SAE_RESULTS_VERSION
from src.sae.heldout import cross_validate
from src.sae.models import ACTIVATIONS, SparseLinearAE, SparseCircularAE
from src.data.load import load_activations

from scripts.config import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SAE_RESULTS_DIR,
    DEFAULT_NUM_FEATURES,
    TRAINING_CONFIG,
)


def _is_current_result(
    result_file, num_features, l1_coeff, activation, k_active, cv_folds
):
    """Return True only if result_file exists and matches SAE_RESULTS_VERSION
    and the requested training/model/CV settings."""
    if not os.path.exists(result_file):
        return False
    expected_cv = cv_folds if cv_folds >= 2 else 0
    try:
        with np.load(result_file, allow_pickle=True) as cached:
            if (
                "results_version" not in cached
                or int(cached["results_version"]) != SAE_RESULTS_VERSION
            ):
                return False
            if int(cached["num_features"]) != num_features:
                return False
            if int(cached["cv_folds"]) != expected_cv:
                return False
            if str(cached["activation"]) != activation:
                return False
            if int(cached["k_active"]) != (k_active or 0):
                return False
            return bool(np.isclose(float(cached["l1_coeff"]), l1_coeff))
    except (OSError, KeyError, ValueError):
        return False


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Sparse Autoencoders on LLM activations."
    )
    parser.add_argument(
        "--in",
        dest="input_dir",
        default=DEFAULT_PROCESSED_DIR,
        help="Input directory containing processed activations.",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_SAE_RESULTS_DIR,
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
        "--cv-folds",
        type=int,
        default=0,
        help="If >= 2, also compute held-out k-fold CV metrics.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if up-to-date results already exist.",
    )
    return parser.parse_args()


def _print_eval_summary(
    name, sae_eval, scae_eval, sae_cv=None, scae_cv=None, *, split=None
):
    """Print concise SAE/SCAE metrics (and optional held-out CV summary)."""
    for label, ev, cv in (
        ("SAE ", sae_eval, sae_cv),
        ("SCAE", scae_eval, scae_cv),
    ):
        line = (
            f"  [{name}] {label}: "
            f"mse={ev['mse']:.4f}, nmse={ev['nmse']:.4f}, "
            f"l1={ev['l1']:.4f}, L0={ev['info']['L0']:.2f}"
        )
        if cv is not None:
            n_folds = len(cv["nmse"])
            cv_tag = f"{split}, {n_folds}f" if split else f"{n_folds}f"
            line += (
                f" | CV ({cv_tag}): "
                f"nmse={cv['nmse_mean']:.4f}±{cv['nmse_std']:.4f}, "
                f"L0={cv['L0_mean']:.2f}"
            )
        print(line)


def main():
    """Train Sparse Autoencoders on LLM activations.

    This function loads processed activations from the specified input
    directory and trains Sparse Autoencoders on the data.
    """
    args = parse_args()
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.out}")
    os.makedirs(args.out, exist_ok=True)
    activation_files = glob.glob(os.path.join(args.input_dir, "*.npz"))
    if not activation_files:
        print(f"No activation files found in {args.input_dir}. Exiting.")
        return

    config = dataclasses.replace(TRAINING_CONFIG, l1_coeff=args.l1_coeff)
    model_kwargs = {
        "activation": args.activation,
        "k_active": args.k_active,
    }

    for activation_file in sorted(activation_files):
        data_filename = os.path.basename(activation_file).replace(".npz", "")
        result_file = os.path.join(args.out, f"{data_filename}_sae.npz")
        if not args.force and _is_current_result(
            result_file,
            args.num_features,
            args.l1_coeff,
            args.activation,
            args.k_active,
            args.cv_folds,
        ):
            print(f"Up-to-date results for {data_filename} exist. Skipping.")
            with np.load(result_file, allow_pickle=True) as cached:
                _print_eval_summary(
                    data_filename,
                    cached["sae_eval"].item(),
                    cached["scae_eval"].item(),
                    cached["sae_held_out"].item()
                    if "sae_held_out" in cached
                    else None,
                    cached["scae_held_out"].item()
                    if "scae_held_out" in cached
                    else None,
                )
            continue
        print(f"Training SAE/SCAE on {data_filename}...")
        data = load_activations(activation_file)
        X = data["activations"]
        input_dim = X.shape[1]
        groups = data.get("template_ids")

        # Train and evaluate SAE
        sae = SparseLinearAE(
            input_dim=input_dim,
            num_features=args.num_features,
            **model_kwargs,
        )
        sae_history = sae.train_model(X_train=X, config=config)
        sae_eval = sae.evaluate_np(X, config=config)

        # Train and evaluate SCAE
        scae = SparseCircularAE(
            input_dim=input_dim,
            num_features=args.num_features,
            **model_kwargs,
        )
        scae_history = scae.train_model(X_train=X, config=config)
        scae_eval = scae.evaluate_np(X, config=config)

        extra = {}
        if args.cv_folds >= 2:
            extra["sae_held_out"] = cross_validate(
                lambda: (
                    SparseLinearAE(
                        input_dim=input_dim,
                        num_features=args.num_features,
                        **model_kwargs,
                    ),
                    config,
                ),
                X,
                folds=args.cv_folds,
                groups=groups,
            )
            extra["scae_held_out"] = cross_validate(
                lambda: (
                    SparseCircularAE(
                        input_dim=input_dim,
                        num_features=args.num_features,
                        **model_kwargs,
                    ),
                    config,
                ),
                X,
                folds=args.cv_folds,
                groups=groups,
            )

        np.savez(
            result_file,
            results_version=np.asarray(SAE_RESULTS_VERSION),
            num_features=np.asarray(args.num_features),
            cv_folds=np.asarray(args.cv_folds if args.cv_folds >= 2 else 0),
            l1_coeff=np.asarray(args.l1_coeff),
            activation=np.asarray(args.activation),
            k_active=np.asarray(args.k_active or 0),
            sae_params=sae.model_params(),
            sae_history=sae_history,
            sae_eval=sae_eval,
            scae_params=scae.model_params(),
            scae_history=scae_history,
            scae_eval=scae_eval,
            **extra,
        )

        _print_eval_summary(
            data_filename,
            sae_eval,
            scae_eval,
            extra.get("sae_held_out"),
            extra.get("scae_held_out"),
            split="grouped" if groups is not None else "random",
        )


if __name__ == "__main__":
    main()
