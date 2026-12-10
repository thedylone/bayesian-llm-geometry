"""
models.py — Sparse Linear Autoencoder (SAE) and Sparse Circular Autoencoder (SCAE)
"""

# pylint: disable=invalid-name

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.sae.base import AutoEncoder, Encoding, randn

RESAMPLE_ENCODER_SCALE = 0.2
"""Strength of a resampled atom's encoder so new atoms start weak."""

ACTIVATIONS = ("relu", "topk")
"""Sparsity mechanisms: ReLU + L1 penalty, or TopK fixed budget."""


def check_activation(activation, k_active, num_features):
    """Validate activation mode and k_active."""
    if activation not in ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {ACTIVATIONS}, got {activation!r}"
        )
    if activation == "topk" and not (
        k_active is not None and 1 <= k_active <= num_features
    ):
        raise ValueError(
            "topk needs 1 <= k_active <= num_features, "
            f"got k_active={k_active}"
        )


def keep_top(scores, values, k):
    """Zero every entry of values except the k largest scores per row."""
    top = scores.topk(k, dim=1).indices
    keep = torch.zeros_like(values, dtype=torch.bool)
    keep.scatter_(1, top, True)
    return torch.where(keep, values, torch.zeros_like(values))


def orthonormal_frames(W):
    """Nearest matrices with orthonormal columns (polar factor U V^T)
    and RMS singular value ||W||_F / sqrt(r) for each slice of W.

    Args:
        W: Tensor of shape (..., m, r), with m >= r.

    Returns:
        (Q, s): Polar factor Q with same shape as W, and RMS singular
        value s of shape (...).
    """
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    s = S.pow(2).mean(dim=-1).sqrt()
    return U @ Vh, s


def residuals(model, x, encoding):
    """Per-input squared reconstruction error ||x - x_hat||^2, shape (B,)."""
    return (x - model.decode(encoding)).pow(2).sum(dim=1)


def unit_rows(X):
    """Rows of X scaled to unit norm; zero rows stay zero."""
    return X / X.norm(dim=1, keepdim=True).clamp(min=1e-12)


def reject(X, U):
    """Rows of X minus their projections onto the unit rows of U."""
    return X - (X * U).sum(dim=1, keepdim=True) * U


@torch.no_grad()
def worst_inputs(score: torch.Tensor, n: int) -> torch.Tensor:
    """Indices of the n inputs with the largest score, cycling if needed."""
    order = score.argsort(descending=True)
    return order[torch.arange(n, device=order.device) % len(order)]


def default_neighbours(N: int, K: int) -> int:
    """Default neighbourhood size for seeding a local tangent direction."""
    return max(2, -(-N // K))


def local_segments(
    X: torch.Tensor, centres: torch.Tensor, num_neighbours: int
) -> torch.Tensor:
    """Principal local direction around each centre from its nearest
    neighbours in X."""
    n = min(num_neighbours, X.shape[0])
    out = torch.zeros_like(centres)
    if n < 2:
        return out
    chunk = max(2**25 // max(X.shape[0], 1), 1)
    for start in range(0, centres.shape[0], chunk):
        c = centres[start : start + chunk]
        nearest = torch.cdist(c, X).topk(n, dim=1, largest=False).indices
        nb = X[nearest]  # (c, n, m)
        nb = nb - nb.mean(dim=1, keepdim=True)
        _, S, Vh = torch.linalg.svd(nb, full_matrices=False)
        std = S[:, 0] / (n - 1) ** 0.5
        out[start : start + chunk] = (std / 3**0.5)[:, None] * Vh[:, 0]
    return out


class SparseLinearAE(AutoEncoder):
    """Sparse Linear Autoencoder (SAE) with unit-norm decoder columns.

    Decoder columns are projected back to unit norm after every step
    without rescaling the encoder (Bricken et al., 2023), and decoder
    gradients are projected onto the sphere tangent space before each step.
    """

    def __init__(
        self, input_dim, num_features, activation="relu", k_active=None
    ):
        super().__init__(input_dim, num_features)
        check_activation(activation, k_active, num_features)
        self.activation = activation
        self.k_active = k_active
        self.mu = nn.Parameter(torch.zeros(input_dim))
        self.W_enc = nn.Parameter(torch.randn(num_features, input_dim) * 0.01)
        self.b_enc = nn.Parameter(torch.zeros(num_features))
        self.W_dec = nn.Parameter(torch.randn(input_dim, num_features) * 0.01)

    @torch.no_grad()
    def model_params(self):
        return {
            "input_dim": self.input_dim,
            "num_features": self.num_features,
            "activation": self.activation,
            "k_active": self.k_active or 0,
            "mu": self.mu.detach().cpu().numpy(),
            "W_enc": self.W_enc.detach().cpu().numpy(),
            "b_enc": self.b_enc.detach().cpu().numpy(),
            "W_dec": self.W_dec.detach().cpu().numpy(),
        }

    @staticmethod
    def load_checkpoint(params: dict):
        sae = SparseLinearAE(
            input_dim=int(params["input_dim"]),
            num_features=int(params["num_features"]),
            activation=str(params.get("activation", "relu")),
            k_active=int(params.get("k_active", 0)) or None,
        )
        sae.mu.data.copy_(torch.from_numpy(params["mu"]))
        sae.W_enc.data.copy_(torch.from_numpy(params["W_enc"]))
        sae.b_enc.data.copy_(torch.from_numpy(params["b_enc"]))
        sae.W_dec.data.copy_(torch.from_numpy(params["W_dec"]))
        return sae

    def encode(self, x):
        pre = F.linear(x - self.mu, self.W_enc, self.b_enc)
        z = F.relu(pre)
        if self.activation == "topk":
            z = keep_top(pre, z, self.k_active)
        return Encoding(z)

    def decode(self, encoding):
        z = encoding.z if isinstance(encoding, Encoding) else encoding
        return F.linear(z, self.W_dec) + self.mu

    def loss(self, x, x_hat, encoding, config):
        mse = F.mse_loss(x_hat, x, reduction="mean")
        l1 = encoding.z.sum(dim=1).mean()
        loss = mse
        if self.activation == "relu":
            loss = loss + config.l1_coeff * l1 / self.input_dim
        return loss, mse, l1

    @torch.no_grad()
    def project_gradients(self):
        """Remove the radial component of each decoder column's gradient."""
        grad = self.W_dec.grad
        if grad is None:
            return
        d = self.W_dec / self.W_dec.norm(dim=0).clamp(min=1e-8)
        grad.sub_(d * (grad * d).sum(dim=0, keepdim=True))

    @torch.no_grad()
    def post_step(self, x, encoding, config, lr):
        """Project each decoder column back to unit norm without rescaling
        the encoder."""
        self.W_dec.div_(self.W_dec.norm(dim=0).clamp(min=1e-8))

    @torch.no_grad()
    def init_from_data(self, X, generator=None):
        for W in (self.W_enc, self.W_dec):
            W.copy_(0.01 * randn(*W.shape, generator=generator, device=X.device))
        self.mu.copy_(X.mean(dim=0))
        X_c = X - self.mu
        _, _, Vt = torch.linalg.svd(X_c, full_matrices=False)
        K = min(self.num_features, Vt.shape[0])
        self.W_dec[:, :K] = Vt[:K].T
        self.W_enc[:K] = Vt[:K]
        self.normalise_decoder()

    @torch.no_grad()
    def resample(self, x, encoding, dead):
        """Reinitialise dead atoms at the batch's worst-fitted inputs."""
        atoms = dead.nonzero().squeeze(1)
        inputs = worst_inputs(residuals(self, x, encoding), len(atoms))
        direction = unit_rows(x[inputs] - self.mu)
        self.W_dec[:, atoms] = direction.T
        self.W_enc[atoms] = RESAMPLE_ENCODER_SCALE * direction
        self.b_enc[atoms] = 0.0
        return len(atoms)

    def atom_parameters(self):
        return [(self.W_enc, 0), (self.b_enc, 0), (self.W_dec, 1)]

    @torch.no_grad()
    def normalise_decoder(self):
        """Rescale decoder columns to unit norm, compensating the encoder."""
        norms = self.W_dec.norm(dim=0).clamp(min=1e-8)
        self.W_dec.div_(norms)
        self.W_enc.mul_(norms[:, None])
        self.b_enc.mul_(norms)

    @torch.no_grad()
    def atom_vectors(self, z=None):
        """Return (mu, delta) where delta[:, k] is decoder column k scaled
        by its maximum activation in z (or 1)."""
        mu = self.mu.detach().cpu().numpy().copy()
        dec = self.W_dec.detach().cpu().numpy().copy()
        if z is not None:
            dec = dec * np.asarray(z).max(axis=0)[None, :]
        return mu, dec

    @torch.no_grad()
    def get_manifold(self, *, num_points=200, z=None):
        """Sample each atom's segment mu + a d_k, shape (K, num_points, d)."""
        mu, delta = self.atom_vectors(z)
        a = np.linspace(0.0, 1.0, num_points)
        return mu[None, None, :] + a[None, :, None] * delta.T[:, None, :]


class SparseCircularAE(AutoEncoder):
    """Sparse Circular Autoencoder (SCAE) with orthonormal 2-D subspaces.

    Each atom k has an orthonormal frame W_k in R^{m x 2} (W_k^T W_k = I_2),
    a tied encoder p_k = W_k^T (x - mu), a learned gain g_k and threshold b_k:
        a_k = ReLU(g_k ||p_k|| - b_k),   phi_hat_k = p_k / ||p_k||,
        x_hat = mu + sum_k a_k W_k phi_hat_k.

    W_k is retracted onto the Stiefel manifold via its polar factor after
    every step (without rescaling g_k or b_k), and its gradient is projected
    onto the Stiefel tangent space before each step.
    """

    def __init__(
        self, input_dim, num_features, activation="relu", k_active=None
    ):
        super().__init__(input_dim, num_features)
        check_activation(activation, k_active, num_features)
        self.activation = activation
        self.k_active = k_active
        self.mu = nn.Parameter(torch.zeros(input_dim))
        self.b_enc = nn.Parameter(torch.zeros(num_features))
        self.g_enc = nn.Parameter(torch.ones(num_features))
        self.W_dec = nn.Parameter(
            torch.randn(input_dim, num_features, 2) * 0.01
        )

    @torch.no_grad()
    def model_params(self):
        return {
            "input_dim": self.input_dim,
            "num_features": self.num_features,
            "activation": self.activation,
            "k_active": self.k_active or 0,
            "mu": self.mu.detach().cpu().numpy(),
            "b_enc": self.b_enc.detach().cpu().numpy(),
            "g_enc": self.g_enc.detach().cpu().numpy(),
            "W_dec": self.W_dec.detach().cpu().numpy(),
        }

    @property
    def W_enc(self):
        """Encoder weights: decoder weights transposed on the fly."""
        return self.W_dec.transpose(0, 1)

    @staticmethod
    def load_checkpoint(params: dict):
        scae = SparseCircularAE(
            input_dim=int(params["input_dim"]),
            num_features=int(params["num_features"]),
            activation=str(params.get("activation", "relu")),
            k_active=int(params.get("k_active", 0)) or None,
        )
        scae.mu.data.copy_(torch.from_numpy(params["mu"]))
        scae.b_enc.data.copy_(torch.from_numpy(params["b_enc"]))
        if "g_enc" in params:
            scae.g_enc.data.copy_(torch.from_numpy(params["g_enc"]))
        scae.W_dec.data.copy_(torch.from_numpy(params["W_dec"]))
        return scae

    def encode(self, x):
        xc = x - self.mu
        p = torch.einsum("bd,kdi->bki", xc, self.W_enc)  # (B, K, 2)
        # Smooth norm at p = 0 so gradients stay finite when x = mu
        p_norm = torch.sqrt(p.pow(2).sum(dim=-1) + 1e-12)
        p_unit = p / p_norm.unsqueeze(-1)
        pre = self.g_enc * p_norm - self.b_enc
        a = F.relu(pre)
        if self.activation == "topk":
            a = keep_top(pre, a, self.k_active)
        return Encoding(a, {"p_unit": p_unit})

    def decode(self, encoding):
        if isinstance(encoding, Encoding):
            a, p_unit = encoding.z, encoding.extras["p_unit"]
        else:
            a, p_unit = encoding
        d = torch.einsum("dki,bki->bkd", self.W_dec, p_unit)  # (B, K, d)
        x_hat = self.mu + (a.unsqueeze(-1) * d).sum(dim=1)  # (B, d)
        return x_hat

    def loss(self, x, x_hat, encoding, config):
        if self.activation == "relu":
            return super().loss(x, x_hat, encoding, config)
        mse = F.mse_loss(x_hat, x, reduction="mean")
        l1 = encoding.z.sum(dim=1).mean()
        return mse, mse, l1

    def extra_info(self, encoding):
        """Return recovered angle (B, K) and unit phase (B, K, 2)."""
        p_unit = encoding.extras["p_unit"]
        with torch.no_grad():
            angles = torch.atan2(p_unit[:, :, 1], p_unit[:, :, 0])
        return {"angles": angles, "p_unit": p_unit}

    @torch.no_grad()
    def init_from_data(self, X, generator=None):
        self.g_enc.fill_(1.0)
        self.W_dec.copy_(
            0.01
            * randn(*self.W_dec.shape, generator=generator, device=X.device)
        )
        self.mu.copy_(X.mean(dim=0))
        X_c = X - self.mu
        _, _, Vt = torch.linalg.svd(X_c, full_matrices=False)
        for k in range(self.num_features):
            i1, i2 = 2 * k, 2 * k + 1
            if i2 < Vt.shape[0]:
                self.W_dec.data[:, k, 0] = Vt[i1]
                self.W_dec.data[:, k, 1] = Vt[i2]
        self.normalise_decoder()

    @torch.no_grad()
    def resample(self, x, encoding, dead):
        """Reinitialise dead atoms as orthonormal circles through the
        batch's worst-fitted inputs."""
        atoms = dead.nonzero().squeeze(1)
        inputs = worst_inputs(residuals(self, x, encoding), len(atoms))
        xc = x - self.mu
        centres = xc[inputs]
        first = unit_rows(centres)
        n = default_neighbours(x.shape[0], self.num_features)
        second = reject(local_segments(xc, centres, n), first)
        flat = second.norm(dim=1) < 1e-6 * centres.norm(dim=1)
        if flat.any():
            axis = first[flat].abs().argmin(dim=1)
            axis = F.one_hot(axis, self.input_dim).to(x.dtype)
            second[flat] = reject(axis, first[flat])
        second = unit_rows(second)
        self.W_dec[:, atoms, 0] = first.T
        self.W_dec[:, atoms, 1] = second.T
        if self.activation == "topk":
            self.g_enc[atoms] = 1.0 / self.k_active
            self.b_enc[atoms] = 0.0
            return len(atoms)
        gain = RESAMPLE_ENCODER_SCALE
        self.g_enc[atoms] = gain
        self.b_enc[atoms] = 0.9 * gain * centres.norm(dim=1)
        return len(atoms)

    def atom_parameters(self):
        return [(self.b_enc, 0), (self.g_enc, 0), (self.W_dec, 1)]

    @torch.no_grad()
    def project_gradients(self):
        """Project each W_k gradient onto the Stiefel tangent space
        {Z : W_k^T Z + Z^T W_k = 0}."""
        grad = self.W_dec.grad
        if grad is None:
            return
        W = self.W_dec.permute(1, 0, 2)  # (K, m, 2)
        G = grad.permute(1, 0, 2)
        WtG = W.transpose(1, 2) @ G  # (K, 2, 2)
        sym = 0.5 * (WtG + WtG.transpose(1, 2))
        grad.sub_((W @ sym).permute(1, 0, 2))

    @torch.no_grad()
    def post_step(self, x, encoding, config, lr):
        """Retract each W_k onto the orthonormal frames (polar factor)
        without rescaling g_enc or b_enc."""
        W = self.W_dec.permute(1, 0, 2)
        self.W_dec.copy_(orthonormal_frames(W)[0].permute(1, 0, 2))

    @torch.no_grad()
    def normalise_decoder(self):
        """Replace each W_k by its polar factor U_k V_k^T and scale g_enc
        by s_k^2 and b_enc by s_k (where s_k = ||W_k||_F / sqrt(2))."""
        W = self.W_dec.permute(1, 0, 2)
        Q, s = orthonormal_frames(W)
        self.W_dec.copy_(Q.permute(1, 0, 2))
        self.g_enc.mul_(s.pow(2))
        self.b_enc.mul_(s)

    @torch.no_grad()
    def get_manifold(self, *, num_points=200, z=None):
        curves = []
        for k in range(self.num_features):
            if z is not None:
                z_k = z[:, k]
                active = z_k[z_k > 0]
                scale = active.mean().item() if active.size > 0 else 1.0
            else:
                scale = 1.0

            theta = np.linspace(0, 2 * np.pi, num_points)
            phi = np.stack([np.cos(theta), np.sin(theta)], axis=1)
            W_k = self.W_dec[:, k].detach().cpu().numpy()
            loop = self.mu.detach().cpu().numpy() + scale * (phi @ W_k.T)
            curves.append(loop)
        return np.stack(curves, axis=0)
