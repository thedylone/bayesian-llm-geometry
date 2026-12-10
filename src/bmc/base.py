"""
base.py — Base class for generative models

EM inference for both generative models, plus Laplace-approximated
marginal likelihood for Bayes factor computation.

Each model maps its parameters to one vector θ (location-type
parameters, then log-parameters) and writes its log-likelihood in
torch, so that the Hessian of the negative log-posterior at the
posterior mode is computed exactly by automatic differentiation.
"""

# pylint: disable=invalid-name
# Mathematical convention: uppercase for matrices (X, W, N), lowercase for
# vectors (w, z, mu). Disabling invalid-name globally for readability.

import logging
import math

import numpy as np
import torch

logger = logging.getLogger(__name__)

DEFAULT_S_ELL = 10.0
"""Default prior scale of the log-parameters (such as log σ)."""

NOISE_MODELS = ("isotropic", "diagonal")
"""Noise covariances: σ² I, or diag(σ_1², ..., σ_m²)."""

BMC_RESULTS_VERSION = 2
"""Schema/methodology version for saved BMC result files. Results written
before normalised priors, MAP EM, full Hessian, and O(2) symmetry fixes
have no results_version field and must be recomputed."""


def data_scale(X):
    """Standard deviation of the data along its first principal component.

    Args:
        X: Data, shape (N, m).

    Returns:
        float: The default prior scale s0 of location-type parameters.
    """
    X_centered = X - np.mean(X, axis=0)
    cov = X_centered.T @ X_centered / X.shape[0]
    return float(np.sqrt(max(np.linalg.eigvalsh(cov)[-1], 1e-12)))


def map_log_sigma(S, n, s_ell, sigma2_min=1e-10):
    """M-step for the noise: the MAP value of σ² under the prior on log σ.

    Maximises g(u) = -n u - S exp(-2u) / 2 - u² / (2 s_ell²) over
    u = log σ, where S is the expected sum of squared residuals over n
    scalar observations. g is concave, so Newton's method from the
    maximum-likelihood value u = log(S/n) / 2 converges. An array S
    solves one such problem per entry, as for diagonal noise, where S_i
    is the expected sum of squared residuals in dimension i and n = N.

    Args:
        S: Expected sum of squared residuals, a scalar or an array.
        n: Number of scalar observations per entry of S (N m for
            isotropic noise, N for diagonal noise).
        s_ell: Prior scale of log σ.
        sigma2_min: Floor on σ².

    Returns:
        float or np.ndarray: σ², of the shape of S.
    """
    S = np.asarray(S, dtype=float)
    u_min = 0.5 * math.log(sigma2_min)
    u = np.maximum(0.5 * np.log(np.maximum(S / n, sigma2_min)), u_min)
    for _ in range(50):
        grad = -n + S * np.exp(-2 * u) - u / s_ell**2
        hess = -2 * S * np.exp(-2 * u) - 1 / s_ell**2
        step = grad / hess
        u = np.maximum(u - step, u_min)
        if np.all(np.abs(step) < 1e-12):
            break
    sigma2 = np.exp(2 * u)
    return float(sigma2) if sigma2.ndim == 0 else sigma2


class Model:
    """Base class for generative models.

    Parameters θ = (location-type parameters, log-parameters) take
    independent Gaussian priors: N(c, s0²) on each location-type
    parameter, where c is the data mean for parameters that are points
    in data space and 0 otherwise, and N(0, s_ell²) on each
    log-parameter. EM finds the posterior mode, at which the Laplace
    approximation to the log-evidence is taken.

    The noise is isotropic, σ² I, or diagonal, diag(σ_1², ..., σ_m²).
    The parameter dict holds sigma2 as a float or as an array of shape
    (m,), and θ holds log σ or (log σ_1, ..., log σ_m), right after the
    location-type entries.

    Subclasses must implement:
    - n_params(m): number of free parameters
    - _initial_params(X): starting parameters for EM, one or more
    - _em(X, start): EM algorithm from a start to a posterior mode
    - _pack(params) / _unpack(theta): parameters to and from θ
    - _prior_mean(m): prior mean of the location-type entries of θ
    - _log_likelihood_t(X, params): log p(X|θ,M) in torch
    and may override:
    - _flat_directions(params): directions in which H is singular
    - _log_mode_volume(params): log of the number (or volume) of
      equivalent posterior modes
    """

    def __init__(self, s0=None, s_ell=DEFAULT_S_ELL, noise="isotropic"):
        """
        Args:
            s0: Prior scale of location-type parameters, or None for the
                data scale (see data_scale), set by fit.
            s_ell: Prior scale of log-parameters.
            noise: Noise covariance, "isotropic" or "diagonal".
        """
        if noise not in NOISE_MODELS:
            raise ValueError(
                f"noise must be one of {NOISE_MODELS}, got {noise!r}"
            )
        self.noise = noise
        """Noise covariance, "isotropic" or "diagonal"."""
        self.prior_s0 = s0
        """Configured prior scale of location parameters (None: data)"""
        self.s0 = s0
        """Prior scale of location parameters, resolved by fit"""
        self.s_ell = s_ell
        """Prior scale of log-parameters"""
        self.prior_center = None
        """Prior mean of location parameters in data space (data mean)"""
        self.params_map = None
        """Posterior-mode parameters dict, set after fit()"""
        self.log_evidence = None
        """log-evidence, set after fit()"""
        self.start_log_posteriors = None
        """Final log-posterior of EM from each start, set after fit()"""

    def __repr__(self):
        name = self.__class__.__name__
        if self.noise == "isotropic":
            return name
        return f"{name}(noise='diagonal')"

    def n_params(self, m=None):
        """Number of free parameters in the model."""
        raise NotImplementedError

    def n_noise_params(self, m):
        """Number of noise parameters: 1 (isotropic) or m (diagonal)."""
        return m if self.noise == "diagonal" else 1

    def n_log_params(self, m):
        """Number of log-parameters at the end of θ."""
        return self.n_noise_params(m)

    def set_prior(self, X):
        """Set the data-dependent parts of the prior from the data: its
        centre (the data mean) and, unless configured, s0."""
        self.prior_center = np.mean(X, axis=0)
        self.s0 = data_scale(X) if self.prior_s0 is None else self.prior_s0

    # --- parameter vector θ ------------------------------------------------

    def _pack(self, params):
        """Parameter dict to the vector θ (np.ndarray)."""
        raise NotImplementedError

    def _unpack(self, theta):
        """Vector θ (torch tensor) to a dict of torch tensors."""
        raise NotImplementedError

    def _prior_mean(self, m):
        """Prior mean of the location-type entries of θ, shape (k - n_log,)."""
        raise NotImplementedError

    def _theta_dim(self, k, n_loc_per_dim):
        """Data dimension m from the length k of θ, for a model with
        n_loc_per_dim location-type entries per dimension."""
        diagonal = self.noise == "diagonal"
        n_fixed = int(not diagonal)
        return (k - n_fixed) // (n_loc_per_dim + int(diagonal))

    def _pack_noise(self, sigma2):
        """The noise entries of θ: log σ, shape (1,), or log σ_i, shape
        (m,), from sigma2 (a float or an array of shape (m,))."""
        sigma2 = np.asarray(sigma2, dtype=float)
        if self.noise == "isotropic" and sigma2.size != 1:
            raise ValueError(
                f"isotropic noise needs one sigma2, got shape {sigma2.shape}"
            )
        if self.noise == "diagonal" and sigma2.ndim != 1:
            raise ValueError(
                f"diagonal noise needs sigma2 of shape (m,), got shape "
                f"{sigma2.shape}"
            )
        return 0.5 * np.log(sigma2.reshape(-1))

    def _unpack_noise(self, log_sigma):
        """sigma2 from the noise entries of θ: a 0-d tensor (isotropic)
        or a tensor of shape (m,) (diagonal)."""
        sigma2 = torch.exp(2 * log_sigma)
        return sigma2 if self.noise == "diagonal" else sigma2[0]

    def _initial_noise(self, X):
        """Starting sigma2 for EM: the mean variance of the data, or the
        variance of each dimension for diagonal noise."""
        variance = np.var(X - np.mean(X, axis=0), axis=0)
        return variance if self.noise == "diagonal" else np.mean(variance)

    def _ridge(self, sigma2, m):
        """Ridge σ_i² / s0² of the M-step of each row of the location
        parameters, from the prior N(c, s0²), shape (m,)."""
        return np.broadcast_to(sigma2, (m,)) / self.s0**2

    def _m_step_noise(self, S, N):
        """MAP noise from the expected sum of squared residuals in each
        dimension, S of shape (m,), over N data points (see
        map_log_sigma)."""
        if self.noise == "diagonal":
            return map_log_sigma(S, N, self.s_ell)
        return map_log_sigma(np.sum(S), N * len(S), self.s_ell)

    def _log_likelihood_t(self, X, params):
        """log p(X|θ,M) in torch, from a dict of tensors."""
        raise NotImplementedError

    def _flat_directions(self, params):
        """Directions in θ along which the posterior is flat, as an array
        of shape (k, r), or None. Their eigenvalues are dropped from H."""
        return None

    def _log_mode_volume(self, params):
        """Log of the number of equivalent posterior modes (or of the
        volume of the orbit of modes, for flat directions)."""
        return 0.0

    # --- log-posterior ------------------------------------------------------

    def _log_prior_t(self, theta, m):
        """Normalised log-prior of θ in torch (see log_prior)."""
        n_log = self.n_log_params(m)
        loc, logs = theta[: len(theta) - n_log], theta[len(theta) - n_log :]
        mean = torch.as_tensor(self._prior_mean(m), dtype=theta.dtype)
        return _log_normal(loc - mean, self.s0) + _log_normal(logs, self.s_ell)

    def log_prior(self, params):
        """Normalised log-prior log p(θ|M).

        Independent Gaussians on the entries of θ: N(c, s0²) on each
        location-type parameter and N(0, s_ell²) on each log-parameter,
        each including its normalising constant -log(2π s²) / 2.
        """
        theta = torch.as_tensor(self._pack(params), dtype=torch.float64)
        m = len(self.prior_center)
        return float(self._log_prior_t(theta, m))

    def log_likelihood(self, X, params):
        """Log-likelihood of the model given parameters."""
        with torch.no_grad():
            tensors = {
                key: torch.as_tensor(
                    np.array(value, order="C"), dtype=torch.float64
                )
                for key, value in params.items()
                if key != "log_posteriors"
            }
            return float(self._log_likelihood_t(_tensor(X), tensors))

    def log_posterior(self, X, params):
        """Unnormalised log-posterior log p(X|θ,M) + log p(θ|M)."""
        return self.log_likelihood(X, params) + self.log_prior(params)

    def neg_log_posterior_fn(self, X):
        """The negative log-posterior as a torch function of θ."""
        X_t = _tensor(X)
        m = X.shape[1]

        def neg_log_post(theta):
            ll = self._log_likelihood_t(X_t, self._unpack(theta))
            return -(ll + self._log_prior_t(theta, m))

        return neg_log_post

    def hessian(self, X, params):
        """Full Hessian of the negative log-posterior w.r.t. θ.

        Args:
            X: Activations, shape (N, m).
            params: Parameter dict.

        Returns:
            np.ndarray: H, shape (k, k).
        """
        theta = torch.as_tensor(self._pack(params), dtype=torch.float64)
        f = self.neg_log_posterior_fn(X)
        return torch.func.hessian(f)(theta).numpy()

    def log_evidence_laplace(self, X, params):
        """Laplace approximation to the log-evidence at the posterior mode.

        log p(X|M) ≈ log p(X|θ̂,M) + log p(θ̂|M) + (k'/2) log(2π)
                     - (1/2) log det' H + log N_modes

        where H is the full Hessian of the negative log-posterior at θ̂.
        Flat directions of the posterior (see _flat_directions) are
        projected out of H, leaving k' = k - r dimensions, and their
        integral is the volume of the orbit of modes, which, with the
        number of discrete equivalent modes, is in log N_modes.
        """
        ll = self.log_likelihood(X, params)
        lp = self.log_prior(params)
        H = self.hessian(X, params)
        flat = self._flat_directions(params)
        if flat is not None:
            # Orthonormal basis of the complement of the flat directions
            Q, _ = np.linalg.qr(flat, mode="complete")
            Q = Q[:, flat.shape[1] :]
            H = Q.T @ H @ Q
        eigvals = np.linalg.eigvalsh(0.5 * (H + H.T))
        floor = 1e-10 * max(eigvals.max(), 1.0)
        if eigvals.min() < floor:
            logger.warning(
                "%r: Hessian of the negative log-posterior is not positive "
                "definite (smallest eigenvalue %.3g); clipping to %.3g",
                self,
                eigvals.min(),
                floor,
            )
            eigvals = np.maximum(eigvals, floor)
        k = H.shape[0]
        return (
            ll
            + lp
            + 0.5 * k * np.log(2 * np.pi)
            - 0.5 * np.sum(np.log(eigvals))
            + self._log_mode_volume(params)
        )

    def log_evidence_bic(self, X, params):
        """BIC approximation to log-evidence.

        log p(X|M) ≈ log p(X|θ̂,M) - (k/2) log(N)

        Simpler than Laplace: replaces the Hessian-based Occam penalty
        with a flat penalty of (k/2) log(N) per parameter. More robust
        when the posterior is far from Gaussian.
        """
        N = X.shape[0]
        k = self.n_params(m=X.shape[1])
        ll = self.log_likelihood(X, params)
        return ll - 0.5 * k * np.log(N)

    def fit(
        self, X: np.ndarray, max_iter=1000, tol=1e-8, verbose=False, init=None
    ):
        """Fit the parameters via EM and store the posterior mode.

        EM finds a local optimum, so it runs from each of the model's
        starts (see _initial_params), and from init if given, and keeps
        the run with the highest log-posterior.

        Args:
            X (np.ndarray): Activations, shape (N, m)
            max_iter (int): Maximum number of EM iterations per start.
            tol (float): Convergence tolerance for the log-posterior.
            verbose (bool): If True, print EM progress.
            init (dict): Optional extra start, a parameter dict.

        Returns:
            dict: Posterior-mode parameters and the log-posterior history
                ("log_posteriors") of the best start.
        """
        self.set_prior(X)
        starts = self._initial_params(X)
        if init is not None:
            starts.append(init)
        runs = [
            self._em(X, start, max_iter=max_iter, tol=tol, verbose=verbose)
            for start in starts
        ]
        self.start_log_posteriors = [run["log_posteriors"][-1] for run in runs]
        self.params_map = runs[int(np.argmax(self.start_log_posteriors))]
        self.log_evidence = self.log_evidence_laplace(X, self.params_map)
        return self.params_map

    def _initial_params(self, X):
        """Starting parameter dicts for EM (see fit)."""
        raise NotImplementedError

    def _em(self, X, start, max_iter=1000, tol=1e-8, verbose=False):
        """EM algorithm from the parameter dict start to a posterior mode.
        Returns:
            dict: Posterior-mode parameters and log-posterior history.
        """
        raise NotImplementedError

    def manifold_samples(self, params, n_pts=100):
        """Generate samples from the model's manifold given parameters."""
        raise NotImplementedError


def _log_normal(x, s):
    """Sum of log N(x_i; 0, s²) over the entries of a torch tensor."""
    return -0.5 * (
        x.numel() * math.log(2 * math.pi * s**2) + torch.sum(x**2) / s**2
    )


def _tensor(X):
    """Data as a float64 torch tensor."""
    return torch.as_tensor(np.asarray(X), dtype=torch.float64)
