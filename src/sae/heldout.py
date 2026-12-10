"""
heldout.py — Held-out evaluation of autoencoders by k-fold cross-validation.

Folds are random for i.i.d. synthetic data, and grouped by template_ids for
LLM concept activations so a model is never evaluated on a template it was
trained on.
"""

# pylint: disable=invalid-name

import numpy as np

HELD_OUT_METRICS = ("nmse", "mse", "L0")


def fold_assignments(n, folds, groups=None, seed=0):
    """Assign each input to a fold in [0, folds).

    Args:
        n: Number of inputs.
        folds: Number of folds, at least 2.
        groups: Optional (n,) group labels (e.g. template_ids): all inputs
            of a group fall in one fold.
        seed: Random seed for shuffling.

    Returns:
        Integer array of shape (n,).
    """
    if folds < 2:
        raise ValueError(f"folds must be at least 2, got {folds}")
    rng = np.random.default_rng(seed)
    if groups is None:
        if n < folds:
            raise ValueError(f"{n} inputs cannot fill {folds} folds")
        fold = np.empty(n, dtype=int)
        fold[rng.permutation(n)] = np.arange(n) % folds
        return fold
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError(f"{len(groups)} group labels for {n} inputs")
    labels, index = np.unique(groups, return_inverse=True)
    if len(labels) < folds:
        raise ValueError(f"{len(labels)} groups cannot fill {folds} folds")
    group_fold = np.empty(len(labels), dtype=int)
    group_fold[rng.permutation(len(labels))] = np.arange(len(labels)) % folds
    return group_fold[index]


def cross_validate(build, X, folds, groups=None, seed=0, device=None):
    """Held-out metrics of an autoencoder by k-fold cross-validation.

    Args:
        build: Callable returning a fresh (model, TrainingConfig).
        X: Inputs, numpy array of shape (N, m).
        folds: Number of folds.
        groups: Optional (N,) group labels (e.g. template_ids).
        seed: Seed for fold assignment.
        device: Optional device override.

    Returns:
        Dict with fold assignments, per-fold arrays for HELD_OUT_METRICS,
        pooled weighted means (<metric>_mean), and nmse_std.
    """
    fold = fold_assignments(len(X), folds, groups, seed)
    variance = float(np.var(X, axis=0).mean())
    values = {key: [] for key in HELD_OUT_METRICS}
    sizes = []
    for k in range(folds):
        train, test = X[fold != k], X[fold == k]
        model, training = build()
        model.train_model(
            X_train=train,
            config=training,
            pbar_leave=False,
            desc=f"Fold {k + 1}/{folds}",
        )
        evaluation = model.evaluate_np(
            test, training, device=device or training.device
        )
        values["mse"].append(evaluation["mse"])
        values["nmse"].append(evaluation["mse"] / variance)
        values["L0"].append(float(evaluation["info"]["L0"]))
        sizes.append(len(test))
    result = {"fold": fold}
    for key, per_fold in values.items():
        result[key] = np.asarray(per_fold)
        result[f"{key}_mean"] = float(np.average(per_fold, weights=sizes))
    result["nmse_std"] = float(np.std(values["nmse"]))
    return result
