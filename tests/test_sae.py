"""Tests for SAE and SCAE constraints, gradients, resampling, and evaluation."""

# pylint: disable=invalid-name

import numpy as np
import pytest
import torch

from src.data.synthetic import generate_circular
from src.sae.base import TrainingConfig
from src.sae.models import (
    SparseCircularAE,
    SparseLinearAE,
    orthonormal_frames,
)

M, K = 6, 4
TOL = 1e-5


@pytest.fixture(scope="module")
def X():
    data, _ = generate_circular(n_samples=60, dim=M, seed=2, sigma2=0.05)
    return torch.as_tensor(data, dtype=torch.float32)


def sae_norms(model):
    return model.W_dec.norm(dim=0)


def scae_gram_error(model):
    W = model.W_dec.permute(1, 0, 2)
    gram = W.transpose(1, 2) @ W
    return (gram - torch.eye(2)).abs().max()


def constraint_error(model):
    if isinstance(model, SparseLinearAE):
        return (sae_norms(model) - 1).abs().max()
    return scae_gram_error(model)


def recording(cls):
    class Recorder(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.errors = []

        def post_step(self, x, encoding, config, lr):
            super().post_step(x, encoding, config, lr)
            self.errors.append(float(constraint_error(self)))

        def resample(self, x, encoding, dead):
            n = super().resample(x, encoding, dead)
            self.errors.append(float(constraint_error(self)))
            return n

    return Recorder


def random_sae(seed=0, **kwargs):
    g = torch.Generator().manual_seed(seed)
    model = SparseLinearAE(M, K, **kwargs)
    with torch.no_grad():
        model.mu.copy_(torch.randn(M, generator=g))
        model.W_enc.copy_(torch.randn(K, M, generator=g))
        model.b_enc.copy_(torch.randn(K, generator=g))
        model.W_dec.copy_(torch.randn(M, K, generator=g) * 3)
    return model


def random_scae(seed=0, **kwargs):
    g = torch.Generator().manual_seed(seed)
    model = SparseCircularAE(M, K, **kwargs)
    with torch.no_grad():
        model.mu.copy_(torch.randn(M, generator=g))
        model.W_dec.copy_(torch.randn(M, K, 2, generator=g))
        model.b_enc.copy_(torch.rand(K, generator=g))
        model.g_enc.copy_(0.5 + torch.rand(K, generator=g))
    return model


def encoder_parameters(model):
    if isinstance(model, SparseLinearAE):
        return [model.W_enc, model.b_enc]
    return [model.g_enc, model.b_enc]


TRAIN_MODELS = {
    "sae": lambda cls: cls(M, K),
    "sae-topk": lambda cls: cls(M, K, activation="topk", k_active=2),
    "scae": lambda cls: cls(M, K),
    "scae-topk": lambda cls: cls(M, K, activation="topk", k_active=2),
}
BASE = {
    "sae": SparseLinearAE,
    "sae-topk": SparseLinearAE,
    "scae": SparseCircularAE,
    "scae-topk": SparseCircularAE,
}


@pytest.mark.parametrize("key", TRAIN_MODELS)
@pytest.mark.parametrize("resample_every", [0, 1])
def test_norm_constraint_holds_after_every_step(key, resample_every, X):
    model = TRAIN_MODELS[key](recording(BASE[key]))
    model.init_from_data(X)
    assert constraint_error(model) < TOL
    config = TrainingConfig(
        num_epochs=3,
        batch_size=16,
        lr=1e-2,
        resample_every=resample_every,
        normalise_every=0,
        device="cpu",
        seed=0,
    )
    model.train_model(X.numpy(), config, pbar_leave=False)
    steps = 3 * int(np.ceil(len(X) / 16))
    assert len(model.errors) >= steps
    assert max(model.errors) < TOL


@pytest.mark.parametrize("key", ["sae", "scae"])
def test_post_step_projects_decoder_without_rescaling_encoder(key, X):
    model = random_sae() if key == "sae" else random_scae()
    model.normalise_decoder()
    with torch.no_grad():
        scale = torch.tensor([0.5, 2.0, 1.5, 3.0])
        if key == "sae":
            model.W_dec.mul_(scale)
        else:
            model.W_dec.mul_(scale[None, :, None])
    before_enc = [p.detach().clone() for p in encoder_parameters(model)]
    model.post_step(X, model.encode(X), TrainingConfig(), lr=0.01)
    assert constraint_error(model) < TOL
    for before, after in zip(before_enc, encoder_parameters(model)):
        torch.testing.assert_close(after.detach(), before, rtol=0, atol=0)


def test_sae_decoder_gradient_is_tangential(X):
    model = random_sae().double()
    Xd = X.double()
    model.loss(Xd, model(Xd)[0], model.encode(Xd), TrainingConfig())[
        0
    ].backward()
    grad = model.W_dec.grad.clone()
    with torch.no_grad():
        model.project_gradients()
    d = model.W_dec / sae_norms(model)
    projected = model.W_dec.grad
    assert (projected * d).sum(dim=0).abs().max() < TOL
    tangential = grad - d * (grad * d).sum(dim=0)
    torch.testing.assert_close(projected, tangential)


def test_scae_decoder_gradient_is_tangent_to_stiefel_frames(X):
    model = random_scae().double()
    model.normalise_decoder()
    Xd = X.double()
    x_hat, encoding, _ = model(Xd)
    model.loss(Xd, x_hat, encoding, TrainingConfig())[0].backward()
    grad = model.W_dec.grad.clone()
    with torch.no_grad():
        model.project_gradients()
    W = model.W_dec.detach().permute(1, 0, 2)
    G = model.W_dec.grad.permute(1, 0, 2)
    WtG = W.transpose(1, 2) @ G
    normal = WtG + WtG.transpose(1, 2)
    torch.testing.assert_close(
        normal, torch.zeros_like(normal), rtol=0, atol=1e-10
    )
    G0 = grad.permute(1, 0, 2)
    WtG0 = W.transpose(1, 2) @ G0
    tangent = G0 - W @ (0.5 * (WtG0 + WtG0.transpose(1, 2)))
    torch.testing.assert_close(G, tangent)


def test_orthonormal_frames_is_polar_factor():
    g = torch.Generator().manual_seed(1)
    Q = torch.linalg.qr(torch.randn(K, M, 2, generator=g)).Q
    A = torch.randn(K, 2, 2, generator=g)
    P = A @ A.transpose(1, 2) + torch.eye(2)
    frames, s = orthonormal_frames(Q @ P)
    torch.testing.assert_close(frames, Q, rtol=1e-4, atol=1e-4)
    rms = (Q @ P).norm(dim=(1, 2)) / np.sqrt(2)
    torch.testing.assert_close(s, rms)


def test_scae_normalisation_keeps_output_of_scaled_frames(X):
    model = random_scae()
    model.normalise_decoder()
    with torch.no_grad():
        c = torch.tensor([0.5, 2.0, 1.5, 3.0])
        model.W_dec.mul_(c[None, :, None])
        g, b = model.g_enc.clone(), model.b_enc.clone()
        before = model(X)[0]
        model.normalise_decoder()
        after = model(X)[0]
    assert scae_gram_error(model) < TOL
    torch.testing.assert_close(after, before, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(model.g_enc.detach(), g * c**2)
    torch.testing.assert_close(model.b_enc.detach(), b * c)


@pytest.mark.parametrize("kwargs", [{}, {"activation": "topk", "k_active": 2}])
def test_scae_gradients_are_finite_at_offset(kwargs, X):
    model = random_scae(**kwargs)
    x = torch.cat([X[:4], model.mu.detach()[None]])
    encoding = model.encode(x)
    loss = model.loss(x, model.decode(encoding), encoding, TrainingConfig())
    loss[0].backward()
    for name, param in model.named_parameters():
        assert torch.isfinite(param.grad).all(), name


@pytest.mark.parametrize("cls", [SparseLinearAE, SparseCircularAE])
@pytest.mark.parametrize("activation", ["relu", "topk"])
def test_loss_is_per_coordinate_and_evaluate_uses_config(cls, activation, X):
    model = (
        random_sae(activation=activation, k_active=2)
        if cls is SparseLinearAE
        else random_scae(activation=activation, k_active=2)
    )
    cfg = TrainingConfig(l1_coeff=0.9, device="cpu")
    res = model.evaluate(X, config=cfg)
    expected = (
        res["mse"] + 0.9 * res["l1"] / M
        if activation == "relu"
        else res["mse"]
    )
    assert res["loss"] == pytest.approx(expected, rel=1e-5)
    assert np.isfinite(res["nmse"])


@pytest.mark.parametrize("cls", [SparseLinearAE, SparseCircularAE])
def test_checkpoint_round_trip_and_legacy_defaults(cls, X):
    model = (
        random_sae(activation="topk", k_active=2)
        if cls is SparseLinearAE
        else random_scae(activation="topk", k_active=2)
    )
    params = model.model_params()
    loaded = cls.load_checkpoint(params)
    assert loaded.activation == "topk"
    assert loaded.k_active == 2
    with torch.no_grad():
        torch.testing.assert_close(loaded(X)[0], model(X)[0])

    # Legacy checkpoints without activation/k_active (or g_enc) still load
    del params["activation"], params["k_active"]
    if "g_enc" in params:
        del params["g_enc"]
    legacy = cls.load_checkpoint(params)
    assert legacy.activation == "relu"
    assert legacy.k_active is None


def test_get_manifold_shapes(X):
    sae = random_sae()
    scae = random_scae()
    z = sae.encode(X).z.detach().numpy()
    assert sae.get_manifold(num_points=50, z=z).shape == (K, 50, M)
    assert scae.get_manifold(num_points=50, z=z).shape == (K, 50, M)
