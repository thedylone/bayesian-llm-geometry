"""Tests for synthetic dataset naming and metadata."""

import os

import numpy as np

from src.data.load import load_activations, synthetic_metadata
from src.data.synthetic import generate_for_seed, synthetic_filename


def test_synthetic_filename_distinguishes_all_settings():
    base = synthetic_filename("linear", 200, 20, 0.3, 7)
    assert base == "linear_n200_d20_v0.3_s7.npz"
    # Varying any parameter produces a distinct filename
    assert synthetic_filename("circular", 200, 20, 0.3, 7) != base
    assert synthetic_filename("linear", 100, 20, 0.3, 7) != base
    assert synthetic_filename("linear", 200, 3, 0.3, 7) != base
    assert synthetic_filename("linear", 200, 20, 0.05, 7) != base
    assert synthetic_filename("linear", 200, 20, 0.3, 8) != base

    # Downstream scripts split on "_" and expect parts[0] = generator,
    # parts[2] = "d{dim}"
    parts = base.replace(".npz", "").split("_")
    assert parts[0] == "linear"
    assert int(parts[2].replace("d", "")) == 20


def test_sigma2_sweep_in_one_directory_does_not_skip(tmp_path):
    sigma2s = [0.01, 0.05, 0.3, 1.0]
    for s2 in sigma2s:
        generate_for_seed(
            seed=7, n_samples=40, dim=5, sigma2=s2, out_dir=str(tmp_path)
        )

    files = sorted(os.listdir(tmp_path))
    assert len(files) == 2 * len(sigma2s)

    for name in ("linear", "circular"):
        for s2 in sigma2s:
            path = tmp_path / synthetic_filename(name, 40, 5, s2, 7)
            assert path.exists()
            data = load_activations(str(path))
            meta = synthetic_metadata(data)
            assert meta == {
                "ground_truth": name,
                "n_samples": 40,
                "dim": 5,
                "sigma2": s2,
                "seed": 7,
            }
            assert data["activations"].shape == (40, 5)
            assert np.isfinite(data["activations"]).all()


def test_04a_reads_saved_metadata_not_filename(tmp_path):
    import importlib
    import shutil

    run_bmc_mult = importlib.import_module(
        "scripts.04a_run_bmc_synthetic_multiple"
    )
    generate_for_seed(
        seed=3, n_samples=40, dim=4, sigma2=0.1, out_dir=str(tmp_path)
    )
    src = tmp_path / synthetic_filename("linear", 40, 4, 0.1, 3)
    renamed = tmp_path / "arbitrary_name.npz"
    shutil.move(src, renamed)

    row = run_bmc_mult.process_single_file(str(renamed))
    assert row["ground_truth"] == "linear"
    assert row["n_samples"] == 40
    assert row["dim"] == 4
    assert row["sigma2"] == 0.1


def test_synthetic_metadata_legacy_fallback(tmp_path):
    legacy = tmp_path / "circular_data_d6_s9.npz"
    np.savez(legacy, activations=np.zeros((25, 6)), sigma2=np.asarray(0.2))
    data = load_activations(str(legacy))
    assert synthetic_metadata(data, str(legacy)) == {
        "ground_truth": "circular",
        "n_samples": 25,
        "dim": 6,
        "sigma2": 0.2,
        "seed": 9,
    }
