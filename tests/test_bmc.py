"""Tests for the linear and circular BMC generative models."""

# pylint: disable=invalid-name,protected-access

import math

import numpy as np
import pytest
import torch

from src.bmc.base import data_scale, map_log_sigma
from src.bmc.models import ROTATION, CircularModel, LinearModel
from src.data.synthetic import generate_circular, generate_linear


def _direct_log_likelihood(X, means, sigma2):
    """sum_n log (1/K) sum_k N(x_n; means_k, diag(sigma2))."""
    m, s = X.shape[1], len(means)
    sigma2 = np.broadcast_to(sigma2, (m,))
    sq = np.sum((X[:, None, :] - means[None]) ** 2 / sigma2, axis=2)
    log_N = -0.5 * (np.sum(np.log(2 * np.pi * sigma2)) + sq)
    top = log_N.max(axis=1, keepdims=True)
    return np.sum(np.log(np.exp(log_N - top).mean(axis=1)) + top[:, 0])


def _params(model, theta):
    """Parameter dict (of np.ndarrays) of a parameter vector θ."""
    tensors = model._unpack(torch.as_tensor(theta, dtype=torch.float64))
    return {key: value.numpy() for key, value in tensors.items()}


def _log_integral(log_f, axes):
    """log of the integral of exp(log_f) over the grid spanned by axes."""
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    grid = grid.reshape(-1, len(axes))
    values = np.asarray(log_f(grid)).reshape([len(ax) for ax in axes])
    top = values.max()
    integral = np.exp(values - top)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    for ax in axes:
        integral = trapezoid(integral, ax, axis=0)
    return top + np.log(integral)


def _projected(model, params, grad, H):
    """Gradient and Hessian restricted to the complement of flat directions."""
    flat = model._flat_directions(params)
    if flat is None:
        return grad, H
    Q = np.linalg.qr(flat, mode="complete")[0][:, flat.shape[1] :]
    return Q.T @ grad, Q.T @ H @ Q


@pytest.mark.parametrize(
    "model",
    [
        LinearModel(),
        CircularModel(K=50),
        LinearModel(noise="diagonal"),
        CircularModel(K=50, noise="diagonal"),
    ],
    ids=repr,
)
def test_em_log_posterior_does_not_decrease(model):
    X, _ = generate_circular(n_samples=60, dim=4, seed=0, sigma2=0.1)
    params = model.fit(X, max_iter=50)
    log_posteriors = np.asarray(params["log_posteriors"])
    assert np.all(
        np.diff(log_posteriors) >= -1e-6 * np.abs(log_posteriors[1:])
    )
    np.testing.assert_allclose(
        log_posteriors[-1], model.log_posterior(X, params)
    )
    assert np.isfinite(model.log_evidence)


def test_log_likelihoods_match_direct_sums():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 3)) + 5.0
    mu, W = rng.standard_normal(3), rng.standard_normal((3, 2))
    circular = CircularModel(K=40)
    np.testing.assert_allclose(
        circular.log_likelihood(X, {"mu": mu, "W": W, "sigma2": 0.7}),
        _direct_log_likelihood(X, mu + circular.phi_grid @ W.T, 0.7),
    )
    w = rng.standard_normal(3)
    cov = 0.7 * np.eye(3) + np.outer(w, w)
    diff = X - mu
    direct = -0.5 * np.sum(
        np.log(np.linalg.det(2 * np.pi * cov))
        + np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff)
    )
    np.testing.assert_allclose(
        LinearModel().log_likelihood(X, {"mu": mu, "w": w, "sigma2": 0.7}),
        direct,
    )


def test_diagonal_log_likelihoods_match_direct_sums():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((30, 3)) + 5.0
    sigma2 = np.array([0.2, 0.7, 1.5])
    mu, W = rng.standard_normal(3), rng.standard_normal((3, 2))
    circular = CircularModel(K=40, noise="diagonal")
    np.testing.assert_allclose(
        circular.log_likelihood(X, {"mu": mu, "W": W, "sigma2": sigma2}),
        _direct_log_likelihood(X, mu + circular.phi_grid @ W.T, sigma2),
    )
    w = rng.standard_normal(3)
    cov = np.diag(sigma2) + np.outer(w, w)
    diff = X - mu
    direct = -0.5 * np.sum(
        np.log(np.linalg.det(2 * np.pi * cov))
        + np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff)
    )
    linear = LinearModel(noise="diagonal")
    np.testing.assert_allclose(
        linear.log_likelihood(X, {"mu": mu, "w": w, "sigma2": sigma2}),
        direct,
    )


def test_default_prior_is_centred_on_data_with_pc1_scale():
    X, _ = generate_linear(n_samples=50, dim=3, seed=0)
    model = LinearModel()
    model.set_prior(X)
    np.testing.assert_allclose(model.prior_center, X.mean(axis=0))
    S = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    assert model.s0 == pytest.approx(S[0] / np.sqrt(len(X)))
    assert data_scale(X) == pytest.approx(model.s0)
    model = LinearModel(s0=3.0)
    model.set_prior(X)
    assert model.s0 == 3.0


def test_log_prior_integrates_to_one():
    X = np.random.default_rng(0).normal(1.5, 0.8, size=(40, 1))
    model = LinearModel(s_ell=2.0)
    model.set_prior(X)
    n_log = model.n_log_params(1)
    centre = np.concatenate([model._prior_mean(1), np.zeros(n_log)])
    scale = [model.s0] * (len(centre) - n_log) + [model.s_ell] * n_log
    axes = [
        np.linspace(c - 8 * s, c + 8 * s, 21) for c, s in zip(centre, scale)
    ]

    def log_prior(points):
        return [model.log_prior(_params(model, theta)) for theta in points]

    assert _log_integral(log_prior, axes) == pytest.approx(0.0, abs=1e-8)


def test_map_log_sigma_is_stationary():
    S, n, s_ell = 12.0, 40, 0.5
    u = 0.5 * math.log(map_log_sigma(S, n, s_ell))
    grad = -n + S * math.exp(-2 * u) - u / s_ell**2
    assert grad == pytest.approx(0.0, abs=1e-9)
    assert map_log_sigma(S, n, 1e6) == pytest.approx(S / n)
    S_dims = np.array([12.0, 0.3, 50.0, 1e-14])
    np.testing.assert_allclose(
        map_log_sigma(S_dims, n, s_ell),
        [map_log_sigma(S_i, n, s_ell) for S_i in S_dims],
    )
    assert isinstance(map_log_sigma(S, n, s_ell), float)


@pytest.mark.parametrize(
    "model",
    [
        LinearModel(),
        CircularModel(K=100),
        LinearModel(noise="diagonal"),
        CircularModel(K=100, noise="diagonal"),
    ],
    ids=repr,
)
def test_em_finds_posterior_mode(model):
    X, _ = generate_circular(n_samples=100, dim=3, seed=0, sigma2=0.05)
    params = model.fit(X, max_iter=20000, tol=1e-12)
    theta = torch.as_tensor(model._pack(params))
    grad = torch.func.grad(model.neg_log_posterior_fn(X))(theta).numpy()
    grad, H = _projected(model, params, grad, model.hessian(X, params))
    assert grad @ np.linalg.solve(H, grad) < 1e-6


@pytest.mark.parametrize("noise", ["isotropic", "diagonal"])
def test_circular_hessian_is_flat_only_along_rotation(noise):
    X, _ = generate_circular(n_samples=200, dim=4, seed=0, sigma2=0.05)
    model = CircularModel(K=200, noise=noise)
    params = model.fit(X)
    eigvals, eigvecs = np.linalg.eigh(model.hessian(X, params))
    m = X.shape[1]
    u = np.concatenate(
        [
            np.zeros(m),
            (params["W"] @ ROTATION).flatten(),
            np.zeros(model.n_log_params(m)),
        ]
    )
    u /= np.linalg.norm(u)
    assert abs(eigvals[0]) < 1e-3
    assert eigvals[1] > 1e2
    assert abs(eigvecs[:, 0] @ u) > 1 - 1e-6
    assert np.isfinite(model.log_evidence)


def test_circular_evidence_at_zero_radius():
    X, _ = generate_circular(n_samples=50, dim=3, seed=0, sigma2=0.05)
    model = CircularModel(K=50)
    params = model.fit(X)
    params = {**params, "W": np.zeros_like(params["W"])}
    assert model._flat_directions(params) is None
    assert model._log_mode_volume(params) == 0.0
    assert np.isfinite(model.log_evidence_laplace(X, params))


def test_circular_counts_one_reflection_for_a_rank_1_w():
    model = CircularModel(K=50)
    W = np.outer([1.0, 2.0, 0.5], [0.6, 0.8])
    norm = np.linalg.norm(W)
    assert model._log_mode_volume({"W": W}) == pytest.approx(
        math.log(2 * math.pi * norm)
    )
    W[0, 1] += 0.1
    norm = np.linalg.norm(W)
    assert model._log_mode_volume({"W": W}) == pytest.approx(
        math.log(4 * math.pi * norm)
    )


def test_bmc_recovers_synthetic_geometry():
    X_lin, _ = generate_linear(n_samples=200, dim=10, seed=7, sigma2=0.3)
    lin, circ = LinearModel(), CircularModel()
    lin.fit(X_lin)
    circ.fit(X_lin)
    assert lin.log_evidence - circ.log_evidence > 10.0

    X_circ, _ = generate_circular(n_samples=200, dim=10, seed=7, sigma2=0.3)
    lin, circ = LinearModel(), CircularModel()
    lin.fit(X_circ)
    circ.fit(X_circ)
    assert lin.log_evidence - circ.log_evidence < -10.0


@pytest.mark.parametrize(
    "model, n_loc",
    [
        (LinearModel(noise="diagonal"), 2 * 5),
        (CircularModel(noise="diagonal"), 3 * 5),
    ],
    ids=repr,
)
def test_diagonal_noise_parameter_vector(model, n_loc):
    """Diagonal noise has m log σ_i entries in θ, adding m - 1 parameters."""
    m = 5
    isotropic = type(model)()
    assert model.n_params(m) == isotropic.n_params(m) + m - 1
    assert model.n_params(m) == n_loc + m

    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, m))
    model.set_prior(X)
    params = model._initial_params(X)[-1]
    sigma2 = np.linspace(0.1, 0.5, m)
    params = {**params, "sigma2": sigma2}
    theta = model._pack(params)
    assert len(theta) == model.n_params(m)
    unpacked = _params(model, theta)
    np.testing.assert_allclose(unpacked["sigma2"], sigma2)
    assert np.isfinite(model.log_prior(params))
    with pytest.raises(ValueError, match="sigma2"):
        model._pack({**params, "sigma2": 0.3})
    with pytest.raises(ValueError, match="sigma2"):
        isotropic._pack({**params, "sigma2": sigma2})
    with pytest.raises(ValueError, match="noise"):
        type(model)(noise="full")


def _anisotropic(clean, sigma2, seed):
    rng = np.random.default_rng(seed)
    return clean + rng.standard_normal(clean.shape) * np.sqrt(sigma2)


def test_diagonal_noise_recovers_variances_linear():
    N, sigma2 = 2000, np.array([0.02, 0.05, 0.1, 0.2, 0.4])
    z = np.random.default_rng(10).standard_normal(N)
    X = _anisotropic(1.0 + np.outer(z, np.ones(5)), sigma2, seed=0)
    diagonal, isotropic = LinearModel(noise="diagonal"), LinearModel()
    params = diagonal.fit(X)
    isotropic.fit(X)
    np.testing.assert_allclose(params["sigma2"], sigma2, rtol=0.15)
    np.testing.assert_allclose(np.abs(params["w"]), 1.0, rtol=0.1)
    assert diagonal.log_evidence > isotropic.log_evidence + 100


def test_diagonal_noise_recovers_variances_circular():
    N, sigma2 = 1000, np.array([0.01, 0.04, 0.16, 0.64])
    z = np.random.default_rng(10).uniform(0, 2 * np.pi, N)
    W = np.zeros((4, 2))
    W[0, 0] = W[1, 1] = 2.0
    W[2, 0] = 1.0
    clean = 1.0 + np.stack([np.cos(z), np.sin(z)], axis=1) @ W.T
    X = _anisotropic(clean, sigma2, seed=0)
    diagonal, isotropic = CircularModel(noise="diagonal"), CircularModel()
    params = diagonal.fit(X)
    isotropic.fit(X)
    np.testing.assert_allclose(params["sigma2"], sigma2, rtol=0.15)
    assert diagonal.log_evidence > isotropic.log_evidence + 100


def test_stale_bmc_results_are_rejected(tmp_path):
    import importlib

    run_bmc = importlib.import_module("scripts.04_run_bmc")
    plot_bmc = importlib.import_module("scripts.05_plot_bmc")

    stale = tmp_path / "old_bmc.npz"
    np.savez(
        stale,
        log_bf=np.asarray(1.0),
        linear_mu=np.zeros(3),
        linear_w=np.ones(3),
        linear_sigma2=np.asarray(0.1),
        linear_log_mls=np.array([-10.0]),
        circular_mu=np.zeros(3),
        circular_W=np.ones((3, 2)),
        circular_sigma2=np.asarray(0.1),
        circular_log_mls=np.array([-10.0]),
    )
    assert not run_bmc._is_current_result(str(stale), "isotropic", None)
    with pytest.raises(ValueError, match="results_version"):
        plot_bmc.load_bmc_params(str(stale))
