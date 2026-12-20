"""Support OOF-CE multi-source expert weighting, pruning, and safe prior gating.

All weighting functions consume strictly out-of-fold calibration probabilities
(N_support, E_experts, C_classes) and support labels (N_support,).
Target query predictions never enter weight computation.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

DEFAULT_WEIGHT_TEMP = 1.0
DEFAULT_WEIGHT_SHRINK = 0.5


def _validate_oof(oof_probs: np.ndarray, y_sup: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(oof_probs, dtype=np.float64)
    y = np.asarray(y_sup, dtype=np.int64)
    if probs.ndim != 3:
        raise ValueError(f"Expected oof_probs shape (N, E, C), got {probs.shape}")
    if probs.shape[0] != len(y) or probs.shape[0] == 0 or probs.shape[1] == 0:
        raise ValueError(f"Incompatible shapes: oof_probs={probs.shape}, y_sup={y.shape}")
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite values in oof_probs.")
    if (y < 0).any() or (y >= probs.shape[2]).any():
        raise ValueError("Support labels out of class range.")
    return probs, y


def expert_oof_ce(oof_probs: np.ndarray, y_sup: np.ndarray) -> np.ndarray:
    """Compute mean out-of-fold cross-entropy loss per expert, shape (E,)."""
    probs, y = _validate_oof(oof_probs, y_sup)
    n = probs.shape[0]
    truth = np.clip(probs[np.arange(n), :, y], 1e-8, 1.0)
    return -np.log(truth).mean(axis=0)


def support_ce_weights(
    oof_probs: np.ndarray,
    y_sup: np.ndarray,
    temp: float = DEFAULT_WEIGHT_TEMP,
    shrink: float = DEFAULT_WEIGHT_SHRINK,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute shrunk softmax weights inversely proportional to OOF CE.

    w = (1 - shrink) * softmax(-ell / temp) + shrink * uniform
    """
    if temp <= 0.0:
        raise ValueError(f"temp must be positive, got {temp}")
    if not 0.0 <= shrink <= 1.0:
        raise ValueError(f"shrink must lie in [0, 1], got {shrink}")
    ell = expert_oof_ce(oof_probs, y_sup)
    e = len(ell)
    score = -(ell - ell.min()) / temp
    raw = np.exp(score)
    raw = raw / raw.sum()
    uniform = np.full(e, 1.0 / e, dtype=np.float64)
    weights = (1.0 - shrink) * raw + shrink * uniform
    return ell, weights


def top_quarter_weights(
    ce_scores: np.ndarray,
    *,
    mode: Literal["ceil", "round"] = "ceil",
) -> np.ndarray:
    """Prune the bottom 3/4 experts and assign uniform weight to the best 1/4.

    Uses stable sorting for deterministic tie-breaking. Clinical epilepsy runs
    (CHSZ/NICU) use mode='ceil' (ceil(E/4)); Table-S6 BNCI (E=8) gives 2 under
    both 'ceil' and 'round'.
    """
    scores = np.asarray(ce_scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) == 0 or not np.isfinite(scores).all():
        raise ValueError("ce_scores must be a non-empty finite 1D array.")
    e = len(scores)
    if mode == "ceil":
        top_k = max(1, math.ceil(e / 4))
    elif mode == "round":
        top_k = max(1, round(e * 0.25))
    else:
        raise ValueError(f"Unsupported rounding mode: {mode}")
    chosen = np.argsort(scores, kind="stable")[:top_k]
    w = np.zeros(e, dtype=np.float64)
    w[chosen] = 1.0 / top_k
    return w


def physiology_ce_weights(
    oof_probs: np.ndarray,
    y_sup: np.ndarray,
    prior: np.ndarray,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    shrink: float = DEFAULT_WEIGHT_SHRINK,
) -> np.ndarray:
    """Fixed prior-fused weighting used in the Path 2 boundary audit.

    w = shrink * uniform + (1 - shrink) * softmax(alpha * log(prior) - beta * OOF_CE)

    Setting alpha=0 or a uniform prior recovers pure support_ce_weights.
    """
    ell = expert_oof_ce(oof_probs, y_sup)
    p = np.asarray(prior, dtype=np.float64)
    if p.shape != ell.shape or (p < 0).any() or not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("prior must be a non-negative finite array matching expert count.")
    p = p / p.sum()
    logits = alpha * np.log(np.clip(p, 1e-12, 1.0)) - beta * ell
    logits = logits - logits.max()
    raw = np.exp(logits)
    raw = raw / raw.sum()
    uniform = np.full(len(ell), 1.0 / len(ell), dtype=np.float64)
    return (1.0 - shrink) * raw + shrink * uniform


def conservative_prior_fallback(
    p_ce: np.ndarray,
    p_phys_ce: np.ndarray,
    gate: float,
) -> np.ndarray:
    """Conservative convex fallback gate for future validation (non-deployed draft).

    p_final = (1 - g) * p_CE + g * p_physCE, defaulting to g = 0 when evidence
    for the unsupervised prior is insufficient.
    """
    if not 0.0 <= gate <= 1.0:
        raise ValueError(f"gate must lie in [0, 1], got {gate}")
    a = np.asarray(p_ce, dtype=np.float64)
    b = np.asarray(p_phys_ce, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Probability shape mismatch: {a.shape} vs {b.shape}")
    return (1.0 - gate) * a + gate * b


def entropy_weighted_blend(probs_qec: np.ndarray) -> np.ndarray:
    """Strictly per-trial predictive-entropy weighting; zero cross-query leakage."""
    p = np.asarray(probs_qec, dtype=np.float64)
    if p.ndim != 3:
        raise ValueError(f"Expected probs_qec shape (Q, E, C), got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("Non-finite values in probs_qec.")
    ent = -(p * np.log(np.clip(p, 1e-8, 1.0))).sum(axis=-1)  # (Q, E)
    raw = np.exp(-(ent - ent.min(axis=-1, keepdims=True)))
    w = raw / raw.sum(axis=-1, keepdims=True)
    return np.einsum("qe,qec->qc", w, p)
