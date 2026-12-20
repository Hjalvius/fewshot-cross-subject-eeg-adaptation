"""Leak-free evaluation metrics, subject-level paired bootstrap CI, and tail audit."""

from __future__ import annotations

import numpy as np


def _normalize_probs(prob: np.ndarray) -> np.ndarray:
    p = np.asarray(prob, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"Expected 2D probability matrix (N, C), got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("Non-finite predicted probabilities.")
    p = np.clip(p, 0.0, 1.0)
    row_sum = p.sum(axis=-1, keepdims=True)
    if (row_sum <= 0.0).any():
        raise ValueError("Zero probability sum encountered.")
    return p / row_sum


def balanced_accuracy_pct(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-averaged recall (Balanced Accuracy) in percent [0, 100]."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    classes = np.unique(yt)
    recalls = [float(np.mean(yp[yt == c] == c)) for c in classes]
    return float(np.mean(recalls) * 100.0)


def macro_f1_pct(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Macro-F1 across present classes in percent [0, 100]."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    f1s = []
    for c in range(num_classes):
        tp = float(np.sum((yt == c) & (yp == c)))
        fp = float(np.sum((yt != c) & (yp == c)))
        fn = float(np.sum((yt == c) & (yp != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append(0.0 if denom == 0.0 else (2.0 * tp) / denom)
    return float(np.mean(f1s) * 100.0)


def classification_summary(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    """Compute BA (%), Acc (%), Macro-F1 (%), Cross-Entropy, and multi-class Brier."""
    yt = np.asarray(y_true, dtype=np.int64)
    p = _normalize_probs(prob)
    if p.shape[0] != len(yt) or len(yt) == 0:
        raise ValueError(f"Shape mismatch: y={yt.shape}, prob={p.shape}")
    pred = p.argmax(axis=-1)
    n, c = p.shape
    p_true = np.clip(p[np.arange(n), yt], 1e-8, 1.0)
    ce = float(-np.log(p_true).mean())
    one_hot = np.zeros((n, c), dtype=np.float64)
    one_hot[np.arange(n), yt] = 1.0
    brier = float(np.sum((p - one_hot) ** 2, axis=-1).mean())
    return {
        "ba": balanced_accuracy_pct(yt, pred),
        "acc": float(np.mean(pred == yt) * 100.0),
        "macro_f1": macro_f1_pct(yt, pred, c),
        "ce": ce,
        "brier": brier,
    }


def paired_bootstrap_ci(
    diffs: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261220,
) -> tuple[float, float]:
    """Resample subjects/patients (never pooled trials) for 95% paired bootstrap CI."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or not np.isfinite(arr).all():
        raise ValueError("diffs must be a non-empty finite 1D array.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def worst_k_tail(
    subject_ids: list[str],
    deltas: np.ndarray,
    k: int = 3,
) -> list[dict[str, float | str]]:
    """Return the k worst negatively impacted subjects/patients for tail auditing."""
    arr = np.asarray(deltas, dtype=np.float64)
    if len(subject_ids) != len(arr):
        raise ValueError("subject_ids and deltas must have identical length.")
    order = np.argsort(arr, kind="stable")[: min(k, len(arr))]
    return [{"subject": subject_ids[i], "delta_pp": float(arr[i])} for i in order]
