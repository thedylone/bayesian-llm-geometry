"""Regression tests for CLI, caching, preprocessing, and plotting audit fixes."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.bmc.base import BMC_RESULTS_VERSION
from src.data import extract as extract_mod
from src.data.preprocess import pca_reduce_activations
from src.sae.base import SAE_RESULTS_VERSION
from src.vis import plot_helpers
from src.vis.sae import annotate_eval, plot_sae_training

matplotlib.use("Agg")


def test_01_extract_parse_args_out_is_path_and_supports_all():
    cli = importlib.import_module("scripts.01_extract_activations")
    args = cli.parse_args(["--out", "custom/raw", "--concept", "all"])
    assert isinstance(args.out, Path)
    assert args.out == Path("custom/raw")
    assert args.concept == "all"


def test_load_model_and_tokenizer_passes_hf_token_to_both(monkeypatch):
    calls = {}

    class DummyTokenizer:
        eos_token = "<eos>"
        pad_token = None

    class DummyModel:
        config = SimpleNamespace(num_hidden_layers=4, hidden_size=8)

        def eval(self):
            return self

        def to(self, device):
            self.moved_to = device
            return self

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            calls["tokenizer"] = (model_name, kwargs)
            return DummyTokenizer()

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            calls["model"] = (model_name, kwargs)
            return DummyModel()

    monkeypatch.setenv("HF_TOKEN", "hf_dynamic_test_token")
    monkeypatch.setattr(extract_mod, "AutoTokenizer", FakeAutoTokenizer)
    monkeypatch.setattr(extract_mod, "AutoModelForCausalLM", FakeAutoModel)

    model, tokenizer = extract_mod.load_model_and_tokenizer(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        device="cpu",
        dtype=torch.float32,
    )

    assert calls["tokenizer"][1]["token"] == "hf_dynamic_test_token"
    assert calls["model"][1]["token"] == "hf_dynamic_test_token"
    assert tokenizer.pad_token == "<eos>"
    assert model.moved_to == "cpu"


def test_04a_csv_cache_invalidates_when_files_change(tmp_path):
    mod = importlib.import_module("scripts.04a_run_bmc_synthetic_multiple")
    csv_path = tmp_path / "bmc_results.csv"
    df = pd.DataFrame(
        [
            {
                "results_version": BMC_RESULTS_VERSION,
                "file": "linear_n40_d3_v0.3_s0",
                "noise": "isotropic",
                "s0": np.nan,
                "ground_truth": "linear",
                "n_samples": 40,
                "dim": 3,
                "sigma2": 0.3,
                "log_bf": 12.0,
                "log_bf_bic": 10.5,
            },
            {
                "results_version": BMC_RESULTS_VERSION,
                "file": "circular_n40_d3_v0.3_s0",
                "noise": "isotropic",
                "s0": np.nan,
                "ground_truth": "circular",
                "n_samples": 40,
                "dim": 3,
                "sigma2": 0.3,
                "log_bf": -15.0,
                "log_bf_bic": -14.0,
            },
        ]
    )
    df.to_csv(csv_path, index=False)

    exact = {"linear_n40_d3_v0.3_s0", "circular_n40_d3_v0.3_s0"}
    assert mod._is_current_csv(csv_path, "isotropic", None, expected_files=exact)
    # Adding a new dataset in the input folder invalidates the partial CSV
    assert not mod._is_current_csv(
        csv_path,
        "isotropic",
        None,
        expected_files=exact | {"linear_n40_d20_v0.3_s0"},
    )

    summary = mod.summarise_results(df)
    assert set(summary["accuracy"]) == {1.0}
    assert "avg_log_bf_bic" in summary.columns


def test_06a_csv_cache_invalidates_when_files_change(tmp_path):
    mod = importlib.import_module("scripts.06a_train_sae_synthetic_multiple")
    csv_path = tmp_path / "sae_results.csv"
    row = {
        "results_version": SAE_RESULTS_VERSION,
        "file": "linear_n40_d3_v0.3_s0",
        "num_features": 10,
        "l1_coeff": 0.6,
        "activation": "relu",
        "k_active": 0,
        "ground_truth": "linear",
        "n_samples": 40,
        "dim": 3,
        "sigma2": 0.3,
        **{col: 0.5 for col in mod.METRIC_COLUMNS},
    }
    df = pd.DataFrame([row])
    df.to_csv(csv_path, index=False)

    assert mod._is_current_csv(
        csv_path,
        10,
        0.6,
        "relu",
        None,
        expected_files={"linear_n40_d3_v0.3_s0"},
    )
    assert not mod._is_current_csv(
        csv_path,
        10,
        0.6,
        "relu",
        None,
        expected_files={"linear_n40_d3_v0.3_s0", "circular_n40_d3_v0.3_s0"},
    )

    summary = mod.summarise_results(df)
    assert "sae_nmse_mean" in summary.columns
    assert "scae_L0_std" in summary.columns
    assert int(summary["n_datasets"].iloc[0]) == 1


def test_pca_reduce_clamps_components_when_dim_is_smaller(capsys):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    scores = pca_reduce_activations(X, n_components=20)
    captured = capsys.readouterr().out
    assert scores.shape == (30, 3)
    assert "PCA (3 components)" in captured


def test_configure_plotting_falls_back_without_latex(monkeypatch):
    monkeypatch.setattr(plot_helpers.shutil, "which", lambda cmd: None)
    plot_helpers.configure_plotting()
    assert plt.rcParams["text.usetex"] is False
    assert plt.rcParams["mathtext.fontset"] == "cm"


def test_plot_sae_training_handles_zero_l1_and_has_legend():
    plot_helpers.configure_plotting(usetex=False)
    hist = {
        "loss": [1.0, 0.5, 0.2],
        "mse": [1.0, 0.5, 0.2],
        "l1": [0.0, 0.0, 0.0],
    }
    fig, axs = plt.subplots(3, 1)
    plot_sae_training(hist, hist, axs=axs)
    assert axs[0].get_yscale() == "log"
    assert axs[2].get_yscale() == "linear"
    assert axs[0].get_legend() is not None
    plt.close(fig)


def test_annotate_eval_formats_nmse_and_l0():
    plot_helpers.configure_plotting(usetex=False)
    fig, ax = plt.subplots()
    annotate_eval(ax, {"mse": 0.004, "nmse": 0.012, "l1": 0.5, "info": {"L0": 1.0}})
    assert any("nMSE: 0.012" in t.get_text() for t in ax.texts)
    plt.close(fig)


def test_06_print_eval_summary_with_real_cross_validate(capsys):
    from src.sae.base import TrainingConfig
    from src.sae.heldout import cross_validate
    from src.sae.models import SparseCircularAE, SparseLinearAE

    train_sae = importlib.import_module("scripts.06_train_sae")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 4)).astype(np.float32)
    groups = np.repeat(np.arange(4), 6)
    cfg = TrainingConfig(num_epochs=2, batch_size=12, device="cpu", seed=0)

    sae = SparseLinearAE(input_dim=4, num_features=3)
    sae.train_model(X, config=cfg, pbar_leave=False)
    sae_eval = sae.evaluate_np(X, config=cfg)

    scae = SparseCircularAE(input_dim=4, num_features=3)
    scae.train_model(X, config=cfg, pbar_leave=False)
    scae_eval = scae.evaluate_np(X, config=cfg)

    sae_cv = cross_validate(
        lambda: (SparseLinearAE(input_dim=4, num_features=3), cfg),
        X,
        folds=2,
        groups=groups,
        device="cpu",
    )
    scae_cv = cross_validate(
        lambda: (SparseCircularAE(input_dim=4, num_features=3), cfg),
        X,
        folds=2,
        groups=groups,
        device="cpu",
    )

    train_sae._print_eval_summary(
        "days_layer16", sae_eval, scae_eval, sae_cv, scae_cv, split="grouped"
    )
    out = capsys.readouterr().out
    assert "[days_layer16] SAE :" in out
    assert "[days_layer16] SCAE:" in out
    assert "CV (grouped, 2f):" in out

    # Also verify cached-load call without explicit split
    train_sae._print_eval_summary(
        "days_layer16", sae_eval, scae_eval, sae_cv, scae_cv
    )
    out_cached = capsys.readouterr().out
    assert "CV (2f):" in out_cached


def test_train_model_pbar_disable_suppresses_stderr(capsys):
    from src.sae.base import TrainingConfig
    from src.sae.models import SparseLinearAE

    rng = np.random.default_rng(0)
    X = rng.normal(size=(16, 4)).astype(np.float32)
    cfg = TrainingConfig(num_epochs=3, batch_size=8, device="cpu", seed=0)
    sae = SparseLinearAE(input_dim=4, num_features=3)
    capsys.readouterr()
    sae.train_model(X, config=cfg, pbar_disable=True)
    captured = capsys.readouterr()
    assert captured.err == ""
