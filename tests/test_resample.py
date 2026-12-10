"""Tests for dead-atom resampling and stale SAE/SCAE cache rejection."""

# pylint: disable=invalid-name,protected-access

import importlib

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.synthetic import generate_circular
from src.sae.base import ATOM_METRICS, TrainingConfig
from src.sae.models import (
    RESAMPLE_ENCODER_SCALE,
    SparseCircularAE,
    SparseLinearAE,
    worst_inputs,
)

M, K = 6, 4

MODELS = {
    "sae": lambda: SparseLinearAE(M, K),
    "scae": lambda: SparseCircularAE(M, K),
    "sae-topk": lambda: SparseLinearAE(M, K, activation="topk", k_active=2),
    "scae-topk": lambda: SparseCircularAE(M, K, activation="topk", k_active=2),
}


@pytest.fixture(scope="module")
def X():
    data, _ = generate_circular(n_samples=40, dim=M, seed=1, sigma2=0.05)
    return torch.as_tensor(data, dtype=torch.float32)


def initialised(key, X):
    model = MODELS[key]()
    model.init_from_data(X, torch.Generator().manual_seed(0))
    return model


def make_loader(X, batch_size=10):
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )


def kill_sae_atom(model, k):
    """Make SAE atom k inactive on every input, with zero gradient."""
    with torch.no_grad():
        model.W_enc[k] = 0.0
        model.b_enc[k] = -1e3


def test_worst_inputs_cycle_in_decreasing_score():
    score = torch.tensor([0.5, 3.0, 1.0])
    assert worst_inputs(score, 2).tolist() == [1, 2]
    assert worst_inputs(score, 5).tolist() == [1, 2, 0, 1, 2]


@pytest.mark.parametrize("key", MODELS)
def test_atom_parameters_index_the_atoms(key, X):
    model = initialised(key, X)
    params = model.atom_parameters()
    assert params
    for param, dim in params:
        assert param.shape[dim] == K


@pytest.mark.parametrize("key", MODELS)
def test_resample_reseeds_only_the_dead_atoms(key, X):
    model = initialised(key, X)
    with torch.no_grad():
        encoding = model.encode(X)
    before = [p.detach().clone() for p, _ in model.atom_parameters()]
    dead = torch.tensor([False, True, False, True])
    with torch.no_grad():
        assert model.resample(X, encoding, dead) == 2
    for (param, dim), old in zip(model.atom_parameters(), before):
        live = (~dead).nonzero().squeeze(1)
        torch.testing.assert_close(
            param.index_select(dim, live), old.index_select(dim, live)
        )
        assert torch.isfinite(param).all()
    with torch.no_grad():
        z = model.encode(X).z
    assert (z[:, dead] > 0).any(dim=0).all()


def test_sae_resampling_starts_weak(X):
    model = initialised("sae", X)
    with torch.no_grad():
        encoding = model.encode(X)
        residual = (X - model.decode(encoding)).pow(2).sum(dim=1)
        model.resample(X, encoding, torch.tensor([False, True, False, False]))
    worst = residual.argmax()
    direction = (X[worst] - model.mu) / (X[worst] - model.mu).norm()
    torch.testing.assert_close(model.W_dec[:, 1], direction)
    torch.testing.assert_close(
        model.W_enc[1], RESAMPLE_ENCODER_SCALE * direction
    )
    assert model.b_enc[1] == 0
    assert model.encode(X[worst][None]).z[0, 1] > 0


def test_scae_resampling_gives_an_orthonormal_plane(X):
    model = initialised("scae", X)
    with torch.no_grad():
        model.g_enc[1:] = torch.tensor([5.0, 0.04, 2.0])
        encoding = model.encode(X)
        residual = (X - model.decode(encoding)).pow(2).sum(dim=1)
        model.resample(X, encoding, torch.tensor([True, False, False, False]))
    W = model.W_dec[:, 0, :]
    torch.testing.assert_close(W.T @ W, torch.eye(2), atol=1e-5, rtol=0)
    worst = residual.argmax()
    xc = X[worst] - model.mu
    torch.testing.assert_close(W[:, 0], xc / xc.norm())
    gain = torch.tensor(RESAMPLE_ENCODER_SCALE)
    torch.testing.assert_close(model.g_enc[0], gain)
    torch.testing.assert_close(model.b_enc[0], 0.9 * gain * xc.norm())
    a = model.encode(X[worst][None]).z[0, 0]
    torch.testing.assert_close(a, 0.1 * gain * xc.norm())


def test_topk_scae_resampling_shares_the_input_between_k_atoms(X):
    model = initialised("scae-topk", X)
    with torch.no_grad():
        encoding = model.encode(X)
        residual = (X - model.decode(encoding)).pow(2).sum(dim=1)
        model.resample(X, encoding, torch.tensor([True, False, False, False]))
    torch.testing.assert_close(model.g_enc[0], torch.tensor(1 / 2))
    assert model.b_enc[0] == 0
    worst = residual.argmax()
    xc = X[worst] - model.mu
    W = model.W_dec[:, 0, :]
    pre = model.g_enc[0] * (W.T @ xc).norm() - model.b_enc[0]
    torch.testing.assert_close(pre, xc.norm() / 2)
    with torch.no_grad():
        assert (model.encode(X).z[:, 0] > 0).any()


def test_topk_scae_resampled_atom_enters_the_top_one(X):
    model = SparseCircularAE(M, K, activation="topk", k_active=1)
    model.init_from_data(X, torch.Generator().manual_seed(0))
    with torch.no_grad():
        encoding = model.encode(X)
        residual = (X - model.decode(encoding)).pow(2).sum(dim=1)
        model.resample(X, encoding, torch.tensor([False, False, True, False]))
        z = model.encode(X[residual.argmax()][None]).z[0]
    assert z[2] > 0 and (z > 0).sum() == 1


def test_scae_resampling_without_spread_uses_a_coordinate_axis():
    model = SparseCircularAE(3, 2)
    X_const = torch.tensor([[1.0, 2.0, 0.0]]).repeat(4, 1)
    with torch.no_grad():
        encoding = model.encode(X_const)
        model.resample(X_const, encoding, torch.tensor([True, False]))
    W = model.W_dec[:, 0, :]
    torch.testing.assert_close(W.T @ W, torch.eye(2), atol=1e-6, rtol=0)


def test_clear_atom_state_zeroes_only_the_dead_entries(X):
    model = initialised("sae", X)
    adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    x_hat, encoding, _ = model(X)
    model.loss(X, x_hat, encoding, TrainingConfig())[0].backward()
    adam.step()
    dead = torch.tensor([False, True, False, False])
    model._clear_atom_state(dead, [adam])
    for param, dim in model.atom_parameters():
        for name in ("exp_avg", "exp_avg_sq"):
            buffer = adam.state[param][name]
            assert not buffer.select(dim, 1).any()
            assert buffer.select(dim, 0).any()
    assert adam.state[model.mu]["exp_avg"].any()


def test_training_resamples_a_dead_atom_and_logs_it(X):
    model = initialised("sae", X)
    kill_sae_atom(model, 3)
    batches = make_loader(X)
    config = TrainingConfig(
        num_epochs=3, resample_every=len(batches), device="cpu"
    )
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=config.num_epochs, eta_min=config.lr * 0.01
    )
    history = model._train(
        batches, opt, sched, config, device=torch.device("cpu")
    )
    for key in ATOM_METRICS:
        assert len(history[key]) == 3
    assert history["resampled"][0] == 1
    assert history["dead_fraction"][0] == pytest.approx(0.25)
    assert history["dead_fraction"][-1] == 0
    assert model.b_enc[3] > -1e3


def test_training_without_resampling_still_logs_dead_atoms(X, monkeypatch):
    model = initialised("sae", X)
    kill_sae_atom(model, 3)

    def fail(*args):
        raise AssertionError("resample called with resample_every=0")

    monkeypatch.setattr(model, "resample", fail)
    config = TrainingConfig(num_epochs=2, resample_every=0, device="cpu")
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=config.num_epochs, eta_min=config.lr * 0.01
    )
    history = model._train(
        make_loader(X), opt, sched, config, device=torch.device("cpu")
    )
    assert history["resampled"] == [0, 0]
    np.testing.assert_allclose(history["dead_fraction"], [0.25, 0.25])


def test_no_resampling_in_the_last_window(X, monkeypatch):
    model = initialised("sae", X)
    kill_sae_atom(model, 3)
    calls = []

    def record(x, encoding, dead):
        calls.append(dead.clone())
        return 0

    monkeypatch.setattr(model, "resample", record)
    batches = make_loader(X)
    config = TrainingConfig(
        num_epochs=2, resample_every=len(batches), device="cpu"
    )
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=config.num_epochs, eta_min=config.lr * 0.01
    )
    model._train(batches, opt, sched, config, device=torch.device("cpu"))
    assert len(calls) == 1
    assert calls[0][3]


@pytest.mark.parametrize("key", MODELS)
def test_every_model_trains_with_frequent_resampling(key, X):
    model = MODELS[key]()
    config = TrainingConfig(num_epochs=3, resample_every=1, device="cpu")
    history = model.train_model(X, config, pbar_leave=False)
    assert np.isfinite(history["loss"]).all()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(0 <= f <= 1 for f in history["dead_fraction"])


def test_negative_resample_every_is_an_error(X):
    model = MODELS["sae"]()
    config = TrainingConfig(num_epochs=1, resample_every=-1, device="cpu")
    with pytest.raises(ValueError):
        model.train_model(X, config, pbar_leave=False)


def test_stale_sae_caches_are_rejected(tmp_path):
    from src.sae.base import SAE_RESULTS_VERSION

    train_sae = importlib.import_module("scripts.06_train_sae")
    train_mult = importlib.import_module(
        "scripts.06a_train_sae_synthetic_multiple"
    )
    plot_sae = importlib.import_module("scripts.07_plot_sae")

    # Stale CSV from before per-coordinate L1 / nmse / L0 / results_version
    stale_csv = tmp_path / "linear_data_d20_s0_results.csv"
    pd.DataFrame(
        [
            {
                "ground_truth": "linear",
                "n_samples": 200,
                "dim": 20,
                "sigma2": 0.3,
                "sae_loss": 0.2,
                "sae_mse": 0.1,
                "sae_l1": 1.0,
                "scae_loss": 0.4,
                "scae_mse": 0.3,
                "scae_l1": 1.0,
            }
        ]
    ).to_csv(stale_csv, index=False)
    assert not train_mult._is_current_csv(str(stale_csv), 10, 0.6, "relu", None)

    # Current CSV matches only when num_features, l1_coeff, activation, k_active match
    current_csv = tmp_path / "current_results.csv"
    pd.DataFrame(
        [
            {
                "results_version": SAE_RESULTS_VERSION,
                "num_features": 10,
                "l1_coeff": 0.6,
                "activation": "relu",
                "k_active": 0,
                "ground_truth": "linear",
                "n_samples": 200,
                "dim": 20,
                "sigma2": 0.3,
                "sae_loss": 0.2,
                "sae_mse": 0.1,
                "sae_nmse": 0.05,
                "sae_l1": 1.0,
                "sae_L0": 2.0,
                "scae_loss": 0.4,
                "scae_mse": 0.3,
                "scae_nmse": 0.15,
                "scae_l1": 1.0,
                "scae_L0": 1.0,
            }
        ]
    ).to_csv(current_csv, index=False)
    assert train_mult._is_current_csv(str(current_csv), 10, 0.6, "relu", None)
    assert not train_mult._is_current_csv(
        str(current_csv), 20, 0.6, "relu", None
    )

    # Stale .npz without results_version
    stale_npz = tmp_path / "days_layer16_sae.npz"
    np.savez(stale_npz, sae_params={})
    assert not train_sae._is_current_result(
        str(stale_npz), 10, 0.6, "relu", None, 0
    )
    with pytest.raises(ValueError, match="results_version"):
        plot_sae.load_sae_results(str(stale_npz))

    # Current .npz matches only when num_features and cv_folds also match
    current_npz = tmp_path / "current_sae.npz"
    np.savez(
        current_npz,
        results_version=np.asarray(SAE_RESULTS_VERSION),
        num_features=np.asarray(10),
        cv_folds=np.asarray(0),
        l1_coeff=np.asarray(0.6),
        activation=np.asarray("relu"),
        k_active=np.asarray(0),
    )
    assert train_sae._is_current_result(
        str(current_npz), 10, 0.6, "relu", None, 0
    )
    assert not train_sae._is_current_result(
        str(current_npz), 20, 0.6, "relu", None, 0
    )
    assert not train_sae._is_current_result(
        str(current_npz), 10, 0.6, "relu", None, 5
    )


def test_06a_reads_saved_metadata_not_filename(tmp_path):
    train_mult = importlib.import_module(
        "scripts.06a_train_sae_synthetic_multiple"
    )
    X, truth = generate_circular(n_samples=32, dim=4, seed=1, sigma2=0.1)
    path = tmp_path / "arbitrary_name.npz"
    np.savez(
        path,
        activations=X,
        generator="circular",
        n_samples=32,
        dim=4,
        seed=1,
        sigma2=truth["sigma2"],
    )
    cfg = TrainingConfig(
        num_epochs=2, batch_size=16, lr=1e-2, resample_every=0, device="cpu"
    )
    row = train_mult.process_single_file(
        str(path),
        num_features=3,
        out_dir=str(tmp_path),
        config=cfg,
        model_kwargs={"activation": "relu", "k_active": None},
    )
    assert row["ground_truth"] == "circular"
    assert row["n_samples"] == 32
    assert row["dim"] == 4
    assert row["sigma2"] == pytest.approx(0.1)
