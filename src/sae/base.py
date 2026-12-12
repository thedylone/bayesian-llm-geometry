"""
base.py — Base Sparse Autoencoder training and evaluation interface
"""

# pylint: disable=invalid-name

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm


@dataclass
class TrainingConfig:
    """Autoencoder training hyperparameters."""

    num_epochs: int = 2000
    batch_size: int = 64
    lr: float = 1e-3
    l1_coeff: float = 0.2
    """Weight of the sparsity penalty, divided by the dimension m like
    the squared error (see AutoEncoder.loss)."""
    normalise_every: int = 0
    """Epochs between extra normalise_decoder calls; 0 disables them
    (SAE and SCAE project back onto their constraints after every step
    via post_step)."""
    resample_every: int = 500
    """Training steps between dead-atom checks. Atoms with zero
    activation mass over the window are reinitialised at the batch's
    worst-fitted inputs. 0 disables resampling."""
    device: str | torch.device | None = None
    seed: int | None = 0
    """Seed for initialisation and batch order; None draws a fresh seed."""


@dataclass
class Encoding:
    """Output of AutoEncoder.encode."""

    z: torch.Tensor
    """Latent activations, shape (batch_size, num_features)."""
    extras: dict[str, torch.Tensor] = field(default_factory=dict)
    """Model-specific tensors needed by decode, loss, or extra_info."""


BATCH_METRICS = ("loss", "mse", "l1", "sparsity", "L0")
ATOM_METRICS = ("dead_fraction", "resampled")
SAE_RESULTS_VERSION = 2
"""Schema/methodology version for saved SAE/SCAE result files. Results
written before unit-norm/Stiefel constraints, per-coordinate L1, and
dead-atom resampling have no results_version field and must be recomputed."""
OPTIMISER_BUFFERS = (
    "exp_avg",
    "exp_avg_sq",
    "max_exp_avg_sq",
    "momentum_buffer",
)


def randn(*shape, generator=None, device=None):
    """Standard normal tensor drawn on CPU from generator, then moved."""
    return torch.randn(*shape, generator=generator).to(device)


class AtomUsage(nn.Module):
    """Activation mass of each atom over a window of steps, to detect
    dead atoms for resampling."""

    def __init__(self, num_atoms: int, every: int):
        super().__init__()
        if every < 0:
            raise ValueError(f"every must be non-negative, got {every}")
        self.every = every
        self.steps = 0
        self.register_buffer("mass", torch.zeros(num_atoms), persistent=False)

    def reset(self) -> None:
        self.mass.zero_()
        self.steps = 0

    def update(self, mass: torch.Tensor) -> torch.Tensor | None:
        """Add one step's mass; return boolean dead mask at window end."""
        self.mass.add_(mass.detach().to(self.mass.dtype))
        self.steps += 1
        if not self.every or self.steps % self.every:
            return None
        dead = self.mass == 0
        self.mass.zero_()
        return dead


class AutoEncoder(nn.Module, ABC):
    """Base class for autoencoders.

    Args:
        input_dim: Ambient dimension of inputs
        num_features: Number of features (latent dimension)
    """

    def __init__(self, input_dim: int, num_features: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_features = num_features

    @abstractmethod
    def model_params(self) -> dict:
        """Return model parameters as a dict of plain arrays/scalars."""

    @staticmethod
    @abstractmethod
    def load_checkpoint(params: dict) -> "AutoEncoder":
        """Create a model instance from saved parameters."""

    def forward(self, x: torch.Tensor):
        """Encode and decode input data.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            (x_recon, encoding, info): Reconstructed tensor, Encoding
            (with latent features encoding.z), and info dict.
        """
        encoding = self.encode(x)
        x_recon = self.decode(encoding)
        active = (encoding.z > 0).float()
        info = {
            "sparsity": active.mean().item(),
            "L0": active.sum(dim=1).mean().item(),
            "feature_activity": active.mean(dim=0).cpu().numpy(),
            **self.extra_info(encoding),
        }
        return x_recon, encoding, info

    @abstractmethod
    def encode(self, x: torch.Tensor) -> Encoding:
        """Encode input data to latent features."""

    @abstractmethod
    def decode(self, encoding: Encoding) -> torch.Tensor:
        """Decode latent features to reconstruct input data."""

    def extra_info(self, encoding: Encoding) -> dict:
        """Model-specific entries of the info dict returned by forward."""
        return {}

    def loss(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        encoding: Encoding,
        config: TrainingConfig,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute SAE loss: per-coordinate MSE + per-coordinate L1 penalty.

        (1/m) E_x[||x - x_hat||^2 + l1_coeff * ||z||_1]

        Dividing both terms by m keeps l1_coeff comparable across
        ambient dimensions m.
        """
        mse = F.mse_loss(x_hat, x, reduction="mean")
        l1 = encoding.z.abs().sum(dim=1).mean()
        loss = mse + config.l1_coeff * l1 / self.input_dim
        return loss, mse, l1

    def project_gradients(self) -> None:
        """Project gradients onto constraint tangent spaces before step."""

    def post_step(
        self,
        x: torch.Tensor,
        encoding: Encoding,
        config: TrainingConfig,
        lr: float,
    ) -> None:
        """Apply post-step projections/constraints under torch.no_grad."""

    def resample(
        self, x: torch.Tensor, encoding: Encoding, dead: torch.Tensor
    ) -> int:
        """Reinitialise dead atoms; returns number of atoms reinitialised."""
        return 0

    def atom_parameters(self) -> list[tuple[nn.Parameter, int]]:
        """List of (parameter, atom_dim) whose optimiser state is cleared
        when atoms are resampled."""
        return []

    def parameter_counts(self) -> dict[str, int]:
        """Number of trainable parameters."""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"parameters": total, "effective_parameters": total}

    @abstractmethod
    def init_from_data(
        self, X: torch.Tensor, generator: torch.Generator | None = None
    ) -> None:
        """Initialise model parameters from data using PCA."""

    @abstractmethod
    def normalise_decoder(self) -> None:
        """Normalise decoder weights onto their constraint set."""

    def train_model(
        self,
        X_train: np.ndarray | torch.Tensor,
        config: TrainingConfig | None = None,
        *,
        pbar_pos: int = 0,
        pbar_leave: bool = True,
        pbar_disable: bool = False,
        desc: str = "Training",
    ) -> dict[str, list]:
        """Train on data.

        Args:
            X_train: Training data of shape (N, d).
            config: TrainingConfig; None uses defaults.
            pbar_pos: Progress bar position.
            pbar_leave: Whether to leave the progress bar after training.
            pbar_disable: If True, disable the per-epoch progress bar.
            desc: Progress bar description.

        Returns:
            Dict with per-epoch training history.
        """
        if config is None:
            config = TrainingConfig()
        device = self._get_device(config.device)
        self.to(device)
        X_t = torch.as_tensor(X_train, dtype=torch.float32).to(device)

        generator = torch.Generator()
        if config.seed is None:
            generator.seed()
        else:
            generator.manual_seed(config.seed)
        self.init_from_data(X_t, generator=generator)

        dataset = torch.utils.data.TensorDataset(X_t)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=False,
            generator=generator,
        )

        optimiser = torch.optim.Adam(self.parameters(), lr=config.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=config.num_epochs, eta_min=config.lr * 0.01
        )

        return self._train(
            loader,
            optimiser,
            scheduler,
            config,
            device=device,
            pbar_pos=pbar_pos,
            pbar_leave=pbar_leave,
            pbar_disable=pbar_disable,
            desc=desc,
        )

    def _train(
        self,
        loader,
        optimiser,
        scheduler,
        config: TrainingConfig,
        *,
        device: torch.device,
        pbar_pos: int = 0,
        pbar_leave: bool = True,
        pbar_disable: bool = False,
        desc: str = "Training",
    ) -> dict[str, list]:
        """Default training loop with constraint projections, dead-atom
        resampling, and batch-size-weighted epoch metrics."""
        usage = AtomUsage(self.num_features, config.resample_every)
        usage.to(device)
        steps_left = config.num_epochs * len(loader)

        history = {key: [] for key in BATCH_METRICS + ATOM_METRICS}
        pbar = tqdm(
            range(config.num_epochs),
            desc=desc,
            unit="epoch",
            position=pbar_pos,
            leave=pbar_leave,
            disable=pbar_disable,
        )

        for epoch in pbar:
            sums = dict.fromkeys(BATCH_METRICS, 0.0)
            n_inputs = 0
            epoch_mass = torch.zeros(self.num_features, device=device)
            resampled = 0

            for (batch,) in loader:
                batch = batch.to(device)
                x_hat, encoding, info = self(batch)
                loss, mse, l1 = self.loss(batch, x_hat, encoding, config)

                optimiser.zero_grad()
                loss.backward()
                with torch.no_grad():
                    self.project_gradients()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                optimiser.step()

                with torch.no_grad():
                    lr = optimiser.param_groups[0]["lr"]
                    self.post_step(batch, encoding, config, lr)
                    mass = encoding.z.detach().sum(dim=0)
                    epoch_mass += mass
                    dead = usage.update(mass)
                    steps_left -= 1
                    if (
                        dead is not None
                        and dead.any()
                        and steps_left >= config.resample_every
                    ):
                        n_resampled = self.resample(batch, encoding, dead)
                        if n_resampled:
                            self._clear_atom_state(dead, [optimiser])
                        resampled += n_resampled

                n = len(batch)
                sums["loss"] += loss.item() * n
                sums["mse"] += mse.item() * n
                sums["l1"] += l1.item() * n
                sums["sparsity"] += info["sparsity"] * n
                sums["L0"] += info["L0"] * n
                n_inputs += n

            scheduler.step()

            if (
                config.normalise_every
                and (epoch + 1) % config.normalise_every == 0
            ):
                self.normalise_decoder()

            for key, total in sums.items():
                history[key].append(total / n_inputs)
            history["dead_fraction"].append(
                (epoch_mass == 0).float().mean().item()
            )
            history["resampled"].append(resampled)

            pbar.set_postfix(
                {
                    "loss": f"{history['loss'][-1]:.5f}",
                    "mse": f"{history['mse'][-1]:.5f}",
                    "l1": f"{history['l1'][-1]:.5f}",
                    "L0": f"{history['L0'][-1]:.2f}",
                }
            )

        return history

    def _clear_atom_state(self, dead: torch.Tensor, optimisers) -> None:
        """Zero optimiser state slices for reinitialised dead atoms."""
        atoms = dead.nonzero().squeeze(1)
        for param, dim in self.atom_parameters():
            for opt in optimisers:
                state = opt.state.get(param, {})
                for name in OPTIMISER_BUFFERS:
                    buffer = state.get(name)
                    if torch.is_tensor(buffer) and buffer.dim() > dim:
                        buffer.index_fill_(dim, atoms.to(buffer.device), 0)

    def _get_device(self, device) -> torch.device:
        """Get the appropriate device."""
        if device is None:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def evaluate(
        self,
        X_test: torch.Tensor,
        config: TrainingConfig | None = None,
        device=None,
    ):
        """Evaluate model on test data.

        Args:
            X_test: Test data tensor of shape (N, d).
            config: TrainingConfig of the reported loss; None uses defaults.
            device: torch.device or string; None auto-selects GPU if available.

        Returns:
            Dict with z, loss, mse, nmse, l1, info, and parameter counts.
        """
        if config is None:
            config = TrainingConfig()
        device = self._get_device(device if device is not None else config.device)

        self.to(device)
        X_t = X_test.to(device)

        with torch.no_grad():
            x_hat, encoding, info = self.forward(X_t)
            loss, mse, l1 = self.loss(X_t, x_hat, encoding, config)
            variance = float(X_t.var(dim=0, unbiased=False).mean().item())
            mse_val = mse.item()
            nmse = mse_val / variance if variance > 0 else float("nan")

        info_np = {
            k: v.detach().cpu().numpy() if torch.is_tensor(v) else v
            for k, v in info.items()
        }
        return {
            "z": encoding.z.cpu().numpy(),
            "loss": loss.item(),
            "mse": mse_val,
            "nmse": nmse,
            "l1": l1.item(),
            "info": info_np,
            **self.parameter_counts(),
        }

    def evaluate_np(
        self,
        X_test: np.ndarray,
        config: TrainingConfig | None = None,
        device=None,
    ):
        """Evaluate model on test data (numpy array)."""
        X_t = torch.as_tensor(X_test, dtype=torch.float32)
        return self.evaluate(X_t, config=config, device=device)

    @abstractmethod
    def get_manifold(self, *, num_points: int = 200, z=None):
        """Get points along the fitted manifold per feature.

        Returns:
            Points of shape (num_features, num_points, input_dim).
        """
