"""
models.py — Bayesian Model Comparison implementations

EM inference for both generative models, plus Laplace-approximated
marginal likelihood for Bayes factor computation.

Models:
  ML (Linear):   z ~ N(0,1),  x|z ~ N(mu + w*z, Psi)
  MC (Circular): z ~ Uniform(0,2pi),
                 x|z ~ N(mu + W @ [cos(z), sin(z)], Psi)

The noise covariance Psi is sigma^2 I (isotropic, the default) or
diag(sigma_1^2, ..., sigma_m^2) (diagonal), in both models alike.

EM finds the posterior mode under the priors of src.bmc.base.Model,
at which the Laplace approximation to the log-evidence is taken.
"""

# pylint: disable=invalid-name
# Mathematical convention: uppercase for matrices (X, W, N), lowercase for
# vectors (w, z, mu). Disabling invalid-name globally for readability.

import math

import numpy as np
import torch

from src.bmc.base import DEFAULT_S_ELL, Model

ROTATION = np.array([[0.0, -1.0], [1.0, 0.0]])
"""Generator J of rotations in the plane: d/dφ R(φ) at φ = 0."""

MIN_ORBIT_RADIUS = 1e-12
"""||W||_F below which the circular model has no rotation orbit: at W = 0
every rotation leaves θ unchanged, so there is no flat direction to
project out and no orbit volume to count."""

REFLECTION_RANK_TOL = 1e-6
"""Ratio of W's singular values sigma_2 / sigma_1 below which the circular
model counts one rotation orbit, not two: a rank-1 W = w v^T has
W F = w (F v)^T = W R for some rotation R, so its reflections lie on its
own rotation orbit (as for linear data, where sigma_2 -> 0)."""


class LinearModel(Model):
    """Linear generative model:
    - z ~ N(0,1)
    - x|z ~ N(mu + w*z, Psi), Psi = sigma^2 I or diag(sigma_i^2)

    With diagonal noise this is factor analysis with one factor.

    θ = (mu, w, log sigma), or (mu, w, log sigma_1, ..., log sigma_m)
    for diagonal noise. The sign flip w -> -w gives two equivalent
    posterior modes.
    """

    def n_params(self, m=None):
        """2m + 1 (+ m - 1): mu (m) + w (m) + sigma2 (1, or m for
        diagonal noise)."""
        if m is None:
            raise ValueError("m must be specified")
        return 2 * m + self.n_log_params(m)

    def _pack(self, params):
        return np.concatenate(
            [params["mu"], params["w"], self._pack_noise(params["sigma2"])]
        )

    def _unpack(self, theta):
        m = self._theta_dim(len(theta), 2)
        return {
            "mu": theta[:m],
            "w": theta[m : 2 * m],
            "sigma2": self._unpack_noise(theta[2 * m :]),
        }

    def _prior_mean(self, m):
        return np.concatenate([self.prior_center, np.zeros(m)])

    def _log_mode_volume(self, params):
        return math.log(2)

    def _log_likelihood_t(self, X, params):
        """Log-likelihood of the linear model.

        log p(X|θ,M) = sum_n log N(x_n | mu, Psi + w w^T)

        Uses the matrix determinant lemma and Woodbury identity to avoid
        forming the full m x m covariance, reducing cost from O(Nm² + m³)
        to O(Nm). In the whitened coordinates x~ = Psi^{-1/2} x and
        w~ = Psi^{-1/2} w:

        Determinant:  |Psi + ww^T| = |Psi| (1 + w~^T w~)
        Inverse:      x^T (Psi + ww^T)^{-1} x
                          = ||x~||² - (w~^T x~)² / (1 + w~^T w~)
        """
        mu, w = params["mu"], params["w"]
        N, m = X.shape
        sigma2 = params["sigma2"].expand(m)  # (m,), also when isotropic
        scale = torch.rsqrt(sigma2)
        X_white = (X - mu) * scale  # (N, m)
        w_white = w * scale  # (m,)

        wtw = torch.dot(w_white, w_white)  # scalar
        log_det = torch.sum(torch.log(sigma2)) + torch.log1p(wtw)

        proj = X_white @ w_white  # (N,)
        quad = torch.sum(X_white**2) - torch.sum(proj**2) / (1 + wtw)

        return -0.5 * (N * (log_det + m * math.log(2 * math.pi)) + quad)

    def closed_form_mle(self, X):
        """Closed-form MLE parameters for the isotropic linear model."""
        N, _ = X.shape
        mu = np.mean(X, axis=0)
        X_centered = X - mu
        cov = X_centered.T @ X_centered / N
        eigvals, eigvecs = np.linalg.eigh(cov)
        idx = np.argsort(eigvals)[::-1]
        sigma2 = float(np.mean(eigvals[idx[1:]]))
        w = eigvecs[:, idx[0]] * np.sqrt(max(eigvals[idx[0]] - sigma2, 0.0))
        return {"mu": mu, "w": w, "sigma2": sigma2}

    def _initial_params(self, X):
        """One start: mu the data mean, w along the first PC with its
        standard deviation, sigma2 the mean variance (the variance of
        each dimension for diagonal noise)."""
        mu = np.mean(X, axis=0)
        X_centered = X - mu
        _, _, Vt = np.linalg.svd(X_centered, full_matrices=False)
        w = Vt[0] * np.std(X_centered @ Vt[0])
        return [{"mu": mu, "w": w, "sigma2": self._initial_noise(X)}]

    def _em(self, X, start, max_iter=1000, tol=1e-8, verbose=False):
        """Fit the linear model via EM.

        The M-step maximises the expected complete-data log-likelihood
        plus the log-prior, one parameter at a time (ECM). With diagonal
        noise this is EM for factor analysis with one factor: z is
        scalar and the noise diagonal, so the M-step for (mu_i, w_i,
        sigma_i^2) is separate for each dimension i.

        Returns:
            dict: Posterior-mode parameters and log-posterior history.
        """
        N, m = X.shape
        c = self.prior_center
        mu, w, sigma2 = start["mu"], start["w"], start["sigma2"]
        X_centered = X - mu

        log_posteriors = []
        for it in range(max_iter):
            # E-step: compute posterior over z
            w_prec = w / sigma2  # Psi^{-1} w
            sigma_z2 = 1 / (1 + np.dot(w, w_prec))  # Var[z|x]
            z_hat = sigma_z2 * (X_centered @ w_prec)  # E[z|x]

            # M-step: update parameters sequentially, with the prior
            # N(c, s0²) on mu and N(0, s0²) on w as ridges, one per row
            ridge = self._ridge(sigma2, m)  # (m,)
            mu = (
                np.sum(X - z_hat[:, None] * w[None, :], axis=0) + ridge * c
            ) / (N + ridge)
            X_centered = X - mu
            sum_expected_z2 = np.sum(z_hat**2 + sigma_z2)
            w = (X_centered.T @ z_hat) / (sum_expected_z2 + ridge)
            # Σ_n E[(x_ni - mu_i - w_i z_n)²], per dimension i
            expected_quad = (
                np.sum(X_centered**2, axis=0)
                - 2 * w * (X_centered.T @ z_hat)
                + sum_expected_z2 * w**2
            )
            sigma2 = self._m_step_noise(expected_quad, N)

            params = {"mu": mu, "w": w, "sigma2": sigma2}
            log_posteriors.append(self.log_posterior(X, params))

            if verbose and (it + 1) % 10 == 0:
                print(
                    f"  EM iter {it + 1:4d}: "
                    f"||μ||={np.linalg.norm(mu):.4f}, "
                    f"||w||={np.linalg.norm(w):.4f}, "
                    f"mean σ^2={np.mean(sigma2):.4f}, "
                    f"log p(X,θ)={log_posteriors[-1]:.2f}"
                )
            if it > 0 and abs(log_posteriors[-1] - log_posteriors[-2]) < tol:
                if verbose:
                    print(
                        f" Converged: iter {it + 1}, "
                        f"log p(X,θ)={log_posteriors[-1]:.2f}"
                    )
                break
        return {
            "mu": mu,
            "w": w,
            "sigma2": sigma2,
            "log_posteriors": log_posteriors,
        }

    def manifold_samples(self, params, n_pts=100):
        """Generate samples from the linear manifold given parameters."""
        t = np.linspace(-3, 3, n_pts)
        return params["mu"] + t[:, None] * params["w"]


class CircularModel(Model):
    """Circular generative model:
    - z ~ Uniform(0,2pi)
    - x|z ~ N(mu + W @ [cos(z), sin(z)], Psi),
      Psi = sigma^2 I or diag(sigma_i^2)

    θ = (mu, vec W, log sigma), or (mu, vec W, log sigma_1, ...,
    log sigma_m) for diagonal noise. The likelihood and prior are
    invariant under W -> W R for R in O(2), so the posterior is flat
    along the rotation orbit and has two orbits related by a reflection.

    Parameters:
        K (int): Number of grid points for numerical integration over z
        s0, s_ell: Prior scales (see src.bmc.base.Model).
        noise (str): Noise covariance, "isotropic" or "diagonal".
    """

    def n_params(self, m=None):
        """3m + 1 (+ m - 1): mu (m) + W (2m) + sigma2 (1, or m for
        diagonal noise)."""
        if m is None:
            raise ValueError("m must be specified")
        return 3 * m + self.n_log_params(m)

    def __init__(self, K=200, s0=None, s_ell=DEFAULT_S_ELL, noise="isotropic"):
        super().__init__(s0=s0, s_ell=s_ell, noise=noise)
        self.K = K
        """number of grid points for numerical integration over z"""
        # Precompute grid
        self.grid = np.linspace(0, 2 * np.pi, K, endpoint=False)
        self.dz = self.grid[1] - self.grid[0]
        self.phi_grid = np.stack(
            [np.cos(self.grid), np.sin(self.grid)], axis=1
        )  # (K, 2)

    def _pack(self, params):
        return np.concatenate(
            [
                params["mu"],
                np.asarray(params["W"]).flatten(),
                self._pack_noise(params["sigma2"]),
            ]
        )

    def _unpack(self, theta):
        m = self._theta_dim(len(theta), 3)
        return {
            "mu": theta[:m],
            "W": theta[m : 3 * m].reshape(m, 2),
            "sigma2": self._unpack_noise(theta[3 * m :]),
        }

    def _prior_mean(self, m):
        return np.concatenate([self.prior_center, np.zeros(2 * m)])

    def _flat_directions(self, params):
        """The rotation direction vec(W J) of θ, or None at W = 0, where
        it vanishes (and a QR of it would drop a regular direction)."""
        W = np.asarray(params["W"])
        if np.linalg.norm(W) < MIN_ORBIT_RADIUS:
            return None
        m = W.shape[0]
        u = np.concatenate(
            [
                np.zeros(m),
                (W @ ROTATION).flatten(),
                np.zeros(self.n_log_params(m)),
            ]
        )
        return u[:, None]

    def _log_mode_volume(self, params):
        """log(2 · 2π ||W||_F): two reflections of a rotation orbit of
        radius ||W||_F; log(2π ||W||_F) for a rank-1 W, whose
        reflections lie on the orbit itself (see REFLECTION_RANK_TOL);
        0 at W = 0, a single mode."""
        W = np.asarray(params["W"])
        norm = np.linalg.norm(W)
        if norm < MIN_ORBIT_RADIUS:
            return 0.0
        singular = np.linalg.svd(W, compute_uv=False)
        reflections = (
            1 if singular[1] < REFLECTION_RANK_TOL * singular[0] else 2
        )
        return math.log(reflections * 2 * math.pi * norm)

    def _log_likelihood_t(self, X, params):
        """Log-likelihood of the circular model.

        log p(X|θ,M) = sum_n log[1/K*sum_k N(x_n; mu + W*phi(z^k), Psi)]
        where K uniform grid points numerically integrate over z ~ U(0,2pi).
        """
        mu, W = params["mu"], params["W"]
        _, m = X.shape
        sigma2 = params["sigma2"].expand(m)  # (m,), also when isotropic
        scale = torch.rsqrt(sigma2)
        phi = torch.as_tensor(self.phi_grid, dtype=X.dtype)  # (K, 2)
        # Whitened by Psi^{-1/2}, so that squared distances are
        # Mahalanobis distances
        X_white = (X - mu) * scale  # (N, m)
        W_white = W * scale[:, None]  # (m, 2)
        # ||x_n - mu - W phi_k||², expanded to avoid an (N, K, m) tensor
        curve_sq = torch.sum((phi @ (W_white.T @ W_white)) * phi, dim=1)
        sq_dist = (
            torch.sum(X_white**2, dim=1, keepdim=True)
            - 2 * (X_white @ W_white) @ phi.T
            + curve_sq
        )  # (N, K)
        log_N_nk = -0.5 * (
            torch.sum(torch.log(2 * math.pi * sigma2)) + sq_dist
        )
        return torch.sum(torch.logsumexp(log_N_nk, dim=1) - math.log(self.K))

    def _e_step(self, X_centered, W, sigma2):
        """E-step: compute grid posteriors and sufficient statistics.

        Returns:
            E_phi:     E[phi(z_n)],          shape (N, 2)
            E_phiphi:  E[phi(z_n)phi(z_n)^T], shape (N, 2, 2)
        """
        # log p(z^k | x_n) ∝ -1/2 Σ_i (x_ni - μ_i - (W φ(z^k))_i)² / σ_i²
        residuals = (
            X_centered[:, None, :] - (self.phi_grid @ W.T)[None, :, :]
        )  # (N, K, m)
        log_p_nk = -0.5 * np.sum(residuals**2 / sigma2, axis=2)  # (N, K)
        # Normalise with log-sum-exp for numerical stability
        log_p_nk -= np.log(
            np.sum(
                np.exp(log_p_nk - log_p_nk.max(axis=1, keepdims=True)),
                axis=1,
                keepdims=True,
            )
        ) + log_p_nk.max(axis=1, keepdims=True)
        p_nk = np.exp(log_p_nk)  # (N, K)
        # Sufficient statistics
        E_phi = p_nk @ self.phi_grid  # (N, 2)
        E_phiphi = np.einsum(
            "nk,ki,kj->nij", p_nk, self.phi_grid, self.phi_grid
        )  # (N, 2, 2)
        return E_phi, E_phiphi

    def _initial_params(self, X):
        """One start: mu the data mean, W spanning the first two PCs with
        their standard deviations, sigma2 the mean variance (the
        variance of each dimension for diagonal noise)."""
        mu = np.mean(X, axis=0)
        X_centered = X - mu
        _, _, Vt = np.linalg.svd(X_centered, full_matrices=False)
        W = Vt[:2].T * np.std(
            X_centered @ Vt[:2].T, axis=0, keepdims=True
        )  # (m, 2)
        return [{"mu": mu, "W": W, "sigma2": self._initial_noise(X)}]

    def _em(self, X, start, max_iter=1000, tol=1e-8, verbose=False):
        """Fit the circular model via EM.

        The M-step maximises the expected complete-data log-likelihood
        plus the log-prior, one parameter at a time (ECM).

        Returns:
            dict: Posterior-mode parameters and log-posterior history.
        """
        N, m = X.shape
        c = self.prior_center
        mu, W, sigma2 = start["mu"], start["W"], start["sigma2"]
        X_centered = X - mu

        log_posteriors = []
        for it in range(max_iter):
            # E-step: compute sufficient statistics
            E_phi, E_phiphi = self._e_step(X_centered, W, sigma2)
            # (N,2), (N,2,2)

            # M-step: sequential updates, with the prior N(c, s0²) on mu
            # and N(0, s0²) on W as ridges, one per row
            ridge = self._ridge(sigma2, m)  # (m,)
            mu = (np.sum(X - E_phi @ W.T, axis=0) + ridge * c) / (N + ridge)
            X_centered = X - mu
            sum_E_phiphi = np.sum(E_phiphi, axis=0)  # (2, 2)
            # Row i: W_i (Σ E[φφ^T] + ρ_i I) = (X_centered^T E[φ])_i
            W = np.linalg.solve(
                sum_E_phiphi + ridge[:, None, None] * np.eye(2),
                (X_centered.T @ E_phi)[:, :, None],
            )[:, :, 0]  # (m, 2)

            # Σ_n E[(x_ni - μ_i - (Wφ(z_n))_i)²], per dimension i
            # expanded: (x_ni-μ_i)² - 2(x_ni-μ_i) (W E[φ])_i
            #           + (W E[φφ^T] W^T)_ii
            expected_quad = (
                np.sum(X_centered**2, axis=0)
                - 2 * np.sum(X_centered * (E_phi @ W.T), axis=0)
                + np.sum((W @ sum_E_phiphi) * W, axis=1)
            )
            sigma2 = self._m_step_noise(expected_quad, N)

            params = {"mu": mu, "W": W, "sigma2": sigma2}
            log_posteriors.append(self.log_posterior(X, params))

            if verbose and (it + 1) % 10 == 0:
                print(
                    f"  EM iter {it + 1:4d}: "
                    f"||μ||={np.linalg.norm(mu):.4f}, "
                    f"||W||={np.linalg.norm(W):.4f}, "
                    f"mean σ^2={np.mean(sigma2):.4f}, "
                    f"log p(X,θ)={log_posteriors[-1]:.2f}"
                )
            if it > 0 and abs(log_posteriors[-1] - log_posteriors[-2]) < tol:
                if verbose:
                    print(
                        f"  Converged: iter {it + 1}, "
                        f"log p(X,θ)={log_posteriors[-1]:.2f}"
                    )
                break

        return {
            "mu": mu,
            "W": W,
            "sigma2": sigma2,
            "log_posteriors": log_posteriors,
        }

    def manifold_samples(self, params, n_pts=100):
        theta = np.linspace(0, 2 * np.pi, n_pts)
        phi = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        return params["mu"] + phi @ params["W"].T
