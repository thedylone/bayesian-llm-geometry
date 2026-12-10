"""Tests for held-out k-fold cross-validation."""

# pylint: disable=invalid-name

import numpy as np
import pytest

from src.data.synthetic import generate_circular
from src.sae.base import TrainingConfig
from src.sae.heldout import cross_validate, fold_assignments
from src.sae.models import SparseCircularAE, SparseLinearAE


def test_fold_assignments_random_and_grouped():
    fold = fold_assignments(20, folds=4, seed=0)
    assert fold.shape == (20,)
    assert np.bincount(fold).tolist() == [5, 5, 5, 5]

    groups = np.repeat(np.arange(10), 3)
    gfold = fold_assignments(len(groups), folds=5, groups=groups, seed=0)
    for g in range(10):
        assert len(np.unique(gfold[groups == g])) == 1
    assert np.bincount(gfold).tolist() == [6, 6, 6, 6, 6]


def test_fold_assignments_validation():
    with pytest.raises(ValueError):
        fold_assignments(10, folds=1)
    with pytest.raises(ValueError):
        fold_assignments(3, folds=4)
    with pytest.raises(ValueError):
        fold_assignments(6, folds=4, groups=[0, 0, 1, 1, 2, 2])


@pytest.mark.parametrize("cls", [SparseLinearAE, SparseCircularAE])
def test_cross_validate_runs_and_pools_metrics(cls):
    X, _ = generate_circular(n_samples=30, dim=4, seed=0, sigma2=0.05)
    groups = np.repeat(np.arange(6), 5)
    cfg = TrainingConfig(
        num_epochs=3,
        batch_size=16,
        lr=1e-2,
        resample_every=0,
        device="cpu",
        seed=0,
    )
    res = cross_validate(
        lambda: (cls(input_dim=4, num_features=3), cfg),
        X,
        folds=3,
        groups=groups,
        seed=0,
    )
    assert res["fold"].shape == (30,)
    assert res["nmse"].shape == (3,)
    assert np.isfinite(res["nmse_mean"])
    assert np.isfinite(res["L0_mean"])
    assert res["nmse_mean"] == pytest.approx(float(res["nmse"].mean()))
