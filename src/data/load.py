"""
load.py — Load and preprocess LLM activations for BMC and SAE/SCAE.
"""

# pylint: disable=invalid-name

import os

import numpy as np


def load_activations(
    path: str,
) -> dict:
    """Load saved activations and optionally filter to a subset of labels.

    Args:
        path:         Path to a .npz file.
    Returns:
        data_dict:    Dictionary containing the loaded data.
    """
    with np.load(path, allow_pickle=True) as data:
        data_dict = dict(data)
    return data_dict


def synthetic_metadata(data: dict, path: str | None = None) -> dict:
    """Return generator settings saved by src.data.synthetic.generate_for_seed.

    Falls back to parsing ``path`` for legacy files written before generator
    metadata was stored inside the ``.npz``.

    Args:
        data: Dictionary returned by load_activations.
        path: Optional file path used only for legacy fallback.

    Returns:
        Dictionary with ground_truth (generator name), n_samples, dim,
        sigma2, and seed.
    """
    if "generator" in data:
        return {
            "ground_truth": str(data["generator"]),
            "n_samples": int(data["n_samples"]),
            "dim": int(data["dim"]),
            "sigma2": float(data["sigma2"]),
            "seed": int(data["seed"]),
        }
    if path is None:
        raise KeyError("Missing 'generator' metadata and no path provided.")
    parts = os.path.basename(path).replace(".npz", "").split("_")
    return {
        "ground_truth": parts[0],
        "n_samples": int(data["activations"].shape[0]),
        "dim": int(parts[2].replace("d", "")),
        "sigma2": float(data["sigma2"]),
        "seed": int(parts[-1].replace("s", "")),
    }
