"""
load.py — Load and preprocess LLM activations for BMC and SAE/SCAE.
"""

# pylint: disable=invalid-name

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


def synthetic_metadata(data: dict) -> dict:
    """Return generator settings saved by src.data.synthetic.generate_for_seed.

    Args:
        data: Dictionary returned by load_activations.

    Returns:
        Dictionary with ground_truth (generator name), n_samples, dim,
        sigma2, and seed.
    """
    return {
        "ground_truth": str(data["generator"]),
        "n_samples": int(data["n_samples"]),
        "dim": int(data["dim"]),
        "sigma2": float(data["sigma2"]),
        "seed": int(data["seed"]),
    }
