"""Parameter-free cosine prototypes and Empirical-Bayes shrinkage readouts.

All fitting helpers accept strictly calibration-set arrays (never target_test).
"""

from __future__ import annotations

import numpy as np

DEFAULT_PROTO_TAU = 0.2
DEFAULT_SHRINK_KAPPA = 2.0


def l2_normalize(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-wise L2 normalization with safe lower bound."""
    arr = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values encountered in l2_normalize.")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def compute_class_means(z: np.ndarray, y: np.ndarray, classes: int) -> np.ndarray:
    """Compute unnormalized class centroids from labeled features (N, D)."""
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if len(z) != len(y):
        raise ValueError(f"Feature/label length mismatch: {len(z)} vs {len(y)}")
    if not np.isfinite(z).all():
        raise ValueError("Non-finite features in compute_class_means.")
    means = np.empty((classes, z.shape[1]), dtype=np.float64)
    for c in range(classes):
        mask = y == c
        if not mask.any():
            raise ValueError(f"Missing class {c} when computing class means.")
        means[c] = z[mask].mean(axis=0)
    return means


def cosine_softmax_probs(
    z_query: np.ndarray,
    prototypes: np.ndarray,
    tau: float = DEFAULT_PROTO_TAU,
) -> np.ndarray:
    """Evaluate cosine-similarity softmax probabilities row-independently.

    Each query vector is normalized and scored independently, preventing any
    cross-query batch leakage.
    """
    if tau <= 0.0:
        raise ValueError(f"Temperature tau must be positive, got {tau}")
    zq = l2_normalize(z_query)
    pn = l2_normalize(prototypes)
    logits = (zq @ pn.T) / tau
    logits = logits - logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits)
    probs = ex / ex.sum(axis=-1, keepdims=True)
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite probabilities in cosine_softmax_probs.")
    return probs


def shrinkage_prototypes(
    src_means: np.ndarray,
    tgt_sum: np.ndarray,
    tgt_counts: np.ndarray,
    kappa: float = DEFAULT_SHRINK_KAPPA,
) -> np.ndarray:
    """Empirical-Bayes spherical shrinkage bridging K=0 (source) to large K (target).

    p_c(K) = L2Norm( (K_c / (K_c + kappa)) * z_tgt_c + (kappa / (K_c + kappa)) * z_src_c )

    where both z_tgt_c and z_src_c are L2-normalized class prototypes.
    """
    if kappa < 0.0:
        raise ValueError(f"Shrinkage strength kappa must be >= 0, got {kappa}")
    src_unit = l2_normalize(src_means)
    tgt_sum = np.asarray(tgt_sum, dtype=np.float64)
    tgt_counts = np.asarray(tgt_counts, dtype=np.float64)
    if src_unit.shape != tgt_sum.shape or len(src_unit) != len(tgt_counts):
        raise ValueError("Shape mismatch between src_means, tgt_sum, and tgt_counts.")
    out = np.empty_like(src_unit)
    for c in range(len(src_unit)):
        n_c = float(tgt_counts[c])
        if n_c < 0.0:
            raise ValueError(f"Negative count for class {c}: {n_c}")
        if n_c == 0.0:
            out[c] = src_unit[c]
        else:
            tgt_unit = l2_normalize(tgt_sum[c : c + 1])[0]
            w_t = n_c / (n_c + kappa)
            blended = w_t * tgt_unit + (1.0 - w_t) * src_unit[c]
            out[c] = l2_normalize(blended[None, :])[0]
    return out


def shrink_proto_loo_oof_probs(
    z_sup: np.ndarray,
    y_sup: np.ndarray,
    src_means: np.ndarray,
    classes: int,
    kappa: float = DEFAULT_SHRINK_KAPPA,
    tau: float = DEFAULT_PROTO_TAU,
) -> np.ndarray:
    """Exact leave-one-trial-out (LOO) OOF probabilities for shrinkage prototype.

    When K=1, removing the lone sample of class c cleanly falls back to the
    source prototype z_src_c (n_c = 0) instead of collapsing or leaking itself.
    """
    z_sup = np.asarray(z_sup, dtype=np.float64)
    y_sup = np.asarray(y_sup, dtype=np.int64)
    if len(z_sup) != len(y_sup):
        raise ValueError(f"Support length mismatch: {len(z_sup)} vs {len(y_sup)}")
    tgt_sum = np.zeros((classes, z_sup.shape[1]), dtype=np.float64)
    tgt_counts = np.zeros(classes, dtype=np.float64)
    for c in range(classes):
        mask = y_sup == c
        tgt_sum[c] = z_sup[mask].sum(axis=0)
        tgt_counts[c] = float(mask.sum())

    oof = np.empty((len(y_sup), classes), dtype=np.float64)
    for i in range(len(y_sup)):
        c = int(y_sup[i])
        loo_sum = tgt_sum.copy()
        loo_cnt = tgt_counts.copy()
        loo_sum[c] -= z_sup[i]
        loo_cnt[c] -= 1.0
        protos = shrinkage_prototypes(src_means, loo_sum, loo_cnt, kappa=kappa)
        oof[i] = cosine_softmax_probs(z_sup[i : i + 1], protos, tau=tau)[0]
    return oof


def target_proto_oof_probs(
    z_sup: np.ndarray,
    y_sup: np.ndarray,
    src_means: np.ndarray,
    classes: int,
    shots: int,
    tau: float = DEFAULT_PROTO_TAU,
) -> np.ndarray:
    """Leave-one-per-class-out OOF for K>=2; source-prototype fallback for K=1."""
    z_sup = np.asarray(z_sup, dtype=np.float64)
    y_sup = np.asarray(y_sup, dtype=np.int64)
    if shots <= 1:
        return cosine_softmax_probs(z_sup, l2_normalize(src_means), tau=tau)
    per_cls = [np.flatnonzero(y_sup == c) for c in range(classes)]
    if any(len(idx) < shots for idx in per_cls):
        raise ValueError(f"Every class needs at least shots={shots} support trials.")
    oof = np.empty((len(y_sup), classes), dtype=np.float64)
    for fold in range(shots):
        held = np.asarray([per_cls[c][fold] for c in range(classes)], dtype=np.int64)
        keep = np.setdiff1d(np.arange(len(y_sup)), held)
        protos = compute_class_means(z_sup[keep], y_sup[keep], classes)
        oof[held] = cosine_softmax_probs(z_sup[held], protos, tau=tau)
    return oof
