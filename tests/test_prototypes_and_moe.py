"""Mathematical invariant tests for prototypes, shrinkage, OOF-CE, and pruning."""

from __future__ import annotations

import numpy as np
import pytest

from fewshot_eeg.moe_pruning import (
    conservative_prior_fallback,
    entropy_weighted_blend,
    physiology_ce_weights,
    support_ce_weights,
    top_quarter_weights,
)
from fewshot_eeg.prototypes import (
    compute_class_means,
    cosine_softmax_probs,
    l2_normalize,
    shrink_proto_loo_oof_probs,
    shrinkage_prototypes,
    target_proto_oof_probs,
)


def test_shrinkage_boundary_limits() -> None:
    rng = np.random.default_rng(7)
    src = rng.normal(size=(4, 12))
    tgt = rng.normal(size=(4, 12))
    # K = 0 strictly recovers L2-normalized source prototypes.
    p_zero = shrinkage_prototypes(src, tgt, np.zeros(4), kappa=2.0)
    assert np.allclose(p_zero, l2_normalize(src))
    # kappa = 0 strictly recovers L2-normalized target prototypes when K > 0.
    p_tgt = shrinkage_prototypes(src, tgt, np.full(4, 3.0), kappa=0.0)
    assert np.allclose(p_tgt, l2_normalize(tgt))
    # Huge kappa shrinks smoothly back toward source prototypes.
    p_heavy = shrinkage_prototypes(src, tgt, np.ones(4), kappa=1e6)
    assert np.allclose(p_heavy, l2_normalize(src), atol=1e-5)
    # K = kappa gives exact normalized midpoint of unit vectors.
    p_mid = shrinkage_prototypes(src, tgt, np.full(4, 2.0), kappa=2.0)
    expected = l2_normalize(0.5 * l2_normalize(tgt) + 0.5 * l2_normalize(src))
    assert np.allclose(p_mid, expected)
    assert np.allclose(np.linalg.norm(p_mid, axis=-1), 1.0)


def test_shrink_proto_loo_k1_falls_back_to_source_proto() -> None:
    rng = np.random.default_rng(11)
    src = rng.normal(size=(4, 8))
    z_sup = rng.normal(size=(4, 8))
    y_sup = np.arange(4)
    oof = shrink_proto_loo_oof_probs(z_sup, y_sup, src, classes=4, kappa=2.0, tau=0.2)
    # For K=1, holding out sample i leaves count=0 for class y_i -> source prototype.
    # Holding out sample i leaves count=1 for other classes, so compare exact LOO manually.
    for i in range(4):
        tgt_sum = np.zeros_like(src)
        tgt_cnt = np.zeros(4)
        for j in range(4):
            if j != i:
                tgt_sum[y_sup[j]] += z_sup[j]
                tgt_cnt[y_sup[j]] += 1.0
        protos = shrinkage_prototypes(src, tgt_sum, tgt_cnt, kappa=2.0)
        expected = cosine_softmax_probs(z_sup[i : i + 1], protos, tau=0.2)[0]
        assert np.allclose(oof[i], expected)
    assert np.allclose(oof.sum(axis=-1), 1.0)


def test_target_proto_oof_k1_and_k2() -> None:
    rng = np.random.default_rng(19)
    src = rng.normal(size=(3, 6))
    z_k1 = rng.normal(size=(3, 6))
    y_k1 = np.arange(3)
    oof_k1 = target_proto_oof_probs(z_k1, y_k1, src, classes=3, shots=1, tau=0.2)
    assert np.allclose(oof_k1, cosine_softmax_probs(z_k1, l2_normalize(src), tau=0.2))

    z_k2 = rng.normal(size=(6, 6))
    y_k2 = np.array([0, 0, 1, 1, 2, 2])
    oof_k2 = target_proto_oof_probs(z_k2, y_k2, src, classes=3, shots=2, tau=0.2)
    # First held fold holds indices [0, 2, 4], uses [1, 3, 5] as prototypes.
    protos_fold0 = compute_class_means(z_k2[[1, 3, 5]], y_k2[[1, 3, 5]], classes=3)
    assert np.allclose(oof_k2[[0, 2, 4]], cosine_softmax_probs(z_k2[[0, 2, 4]], protos_fold0, 0.2))


def test_support_ce_weights_and_top_quarter_pruning() -> None:
    # Expert 0 is sharp & right, Expert 1 is uniform, Expert 2 & 3 are wrong.
    y = np.array([0, 1, 2, 3])
    oof = np.zeros((4, 8, 4), dtype=np.float64)
    oof[:] = 0.25
    for i, c in enumerate(y):
        oof[i, 0, :] = 0.02
        oof[i, 0, c] = 0.94
        oof[i, 1, :] = 0.05
        oof[i, 1, c] = 0.85
        oof[i, 7, :] = 0.30
        oof[i, 7, c] = 0.10

    ell, w = support_ce_weights(oof, y, temp=1.0, shrink=0.5)
    assert np.isclose(w.sum(), 1.0)
    assert ell[0] < ell[1] < ell[2] < ell[7]
    assert w[0] > w[1] > w[2] > w[7]
    assert np.all(w >= 0.5 / 8.0)

    # Top-1/4 on 8 experts keeps exact best 2 under both 'ceil' and 'round'.
    w_ceil = top_quarter_weights(ell, mode="ceil")
    w_round = top_quarter_weights(ell, mode="round")
    assert np.allclose(w_ceil, w_round)
    assert np.isclose(w_ceil[0], 0.5)
    assert np.isclose(w_ceil[1], 0.5)
    assert np.all(w_ceil[2:] == 0.0)

    # Clinical cohort size E=26: ceil(26/4)=7 vs round(6.5)=6.
    scores = np.arange(26, dtype=np.float64)
    assert np.count_nonzero(top_quarter_weights(scores, mode="ceil")) == 7
    assert np.count_nonzero(top_quarter_weights(scores, mode="round")) == 6


def test_physiology_prior_reduces_to_pure_ce_and_fallback_gate() -> None:
    rng = np.random.default_rng(23)
    oof = rng.dirichlet(np.ones(2), size=(4, 6))
    y = np.array([0, 1, 0, 1])
    _, w_ce = support_ce_weights(oof, y, temp=1.0, shrink=0.5)
    w_unif_prior = physiology_ce_weights(oof, y, np.ones(6), alpha=1.0, beta=1.0, shrink=0.5)
    w_zero_alpha = physiology_ce_weights(
        oof, y, np.array([0.01, 0.5, 0.1, 0.2, 0.1, 0.09]), alpha=0.0, beta=1.0, shrink=0.5
    )
    assert np.allclose(w_unif_prior, w_ce)
    assert np.allclose(w_zero_alpha, w_ce)

    p_a = np.array([[0.8, 0.2], [0.3, 0.7]])
    p_b = np.array([[0.1, 0.9], [0.6, 0.4]])
    assert np.allclose(conservative_prior_fallback(p_a, p_b, 0.0), p_a)
    assert np.allclose(conservative_prior_fallback(p_a, p_b, 1.0), p_b)
    with pytest.raises(ValueError):
        conservative_prior_fallback(p_a, p_b, 1.5)


def test_entropy_weighted_blend_prefers_confident_expert() -> None:
    # Query 0: expert 0 confident, expert 1 uniform -> blended output leans toward expert 0.
    p = np.array([[[0.9, 0.1], [0.5, 0.5]]])
    blended = entropy_weighted_blend(p)
    assert blended.shape == (1, 2)
    assert np.isclose(blended.sum(), 1.0)
    assert blended[0, 0] > 0.70
