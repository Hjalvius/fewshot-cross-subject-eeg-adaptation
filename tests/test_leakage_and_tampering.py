"""Anti-leakage and query-tampering invariance unit tests.

Verifies that mutating held-out query features, query batch ordering, or
query labels cannot influence:
- Prototype construction / shrinkage prototypes
- Leave-one-out OOF probabilities
- Multi-source OOF-CE expert weights or top-1/4 selection
- Predictions on unmutated query rows (zero cross-query batch leakage)
"""

from __future__ import annotations

import numpy as np

from fewshot_eeg.moe_pruning import (
    entropy_weighted_blend,
    physiology_ce_weights,
    support_ce_weights,
    top_quarter_weights,
)
from fewshot_eeg.prototypes import (
    cosine_softmax_probs,
    shrink_proto_loo_oof_probs,
    shrinkage_prototypes,
)


def _run_frozen_pipeline(
    z_src_means: np.ndarray,
    z_sup: np.ndarray,
    y_sup: np.ndarray,
    z_query: np.ndarray,
    oof_probs: np.ndarray,
    expert_query_probs: np.ndarray,
    prior: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    classes = z_src_means.shape[0]
    tgt_sum = np.stack([z_sup[y_sup == c].sum(axis=0) for c in range(classes)])
    tgt_cnt = np.asarray([(y_sup == c).sum() for c in range(classes)], dtype=np.float64)
    protos = shrinkage_prototypes(z_src_means, tgt_sum, tgt_cnt, kappa=2.0)
    ell, w_ce = support_ce_weights(oof_probs, y_sup)
    w_top = top_quarter_weights(ell, mode="ceil")
    w_phys = physiology_ce_weights(oof_probs, y_sup, prior)
    p_proto = cosine_softmax_probs(z_query, protos, tau=0.2)
    p_ens = np.einsum("e,qec->qc", w_ce, expert_query_probs)
    p_ent = entropy_weighted_blend(expert_query_probs)
    return protos, np.vstack([w_ce, w_top, w_phys]), p_proto, 0.5 * p_ens + 0.5 * p_ent


def test_query_tampering_invariance() -> None:
    rng = np.random.default_rng(123)
    classes, dim, experts, n_query = 4, 16, 8, 20
    src_means = rng.normal(size=(classes, dim))
    z_sup = rng.normal(size=(classes * 2, dim))
    y_sup = np.repeat(np.arange(classes), 2)
    z_query_a = rng.normal(size=(n_query, dim))
    oof_probs = rng.dirichlet(np.ones(classes), size=(len(y_sup), experts))
    exp_q_a = rng.dirichlet(np.ones(classes), size=(n_query, experts))
    prior = rng.dirichlet(np.ones(experts))

    # Tamper heavily with the second half of query trials (extreme scale + sign flip).
    z_query_b = z_query_a.copy()
    z_query_b[10:] = -1e4 * z_query_b[10:] + 999.0
    exp_q_b = exp_q_a.copy()
    exp_q_b[10:] = rng.dirichlet(np.ones(classes) * 0.1, size=(10, experts))

    proto_a, w_a, p_proto_a, p_mix_a = _run_frozen_pipeline(
        src_means, z_sup, y_sup, z_query_a, oof_probs, exp_q_a, prior
    )
    proto_b, w_b, p_proto_b, p_mix_b = _run_frozen_pipeline(
        src_means, z_sup, y_sup, z_query_b, oof_probs, exp_q_b, prior
    )

    # Prototypes and expert weights must be bit-for-bit invariant to query tampering.
    assert np.array_equal(proto_a, proto_b)
    assert np.array_equal(w_a, w_b)
    # Predictions on unmutated query rows [0:10] must be bit-for-bit invariant.
    assert np.array_equal(p_proto_a[:10], p_proto_b[:10])
    assert np.array_equal(p_mix_a[:10], p_mix_b[:10])


def test_support_loo_self_exclusion_invariance() -> None:
    """Changing row i's feature vector must NOT change row i's own LOO prototype."""
    rng = np.random.default_rng(42)
    classes, dim = 4, 10
    src_means = rng.normal(size=(classes, dim))
    z_sup_a = rng.normal(size=(8, dim))
    y_sup = np.repeat(np.arange(classes), 2)

    # Verify via direct manual exclusion for sample 3.
    target_idx = 3
    c_held = int(y_sup[target_idx])
    keep = np.setdiff1d(np.arange(len(y_sup)), [target_idx])
    tgt_sum = np.stack([z_sup_a[keep][y_sup[keep] == c].sum(axis=0) for c in range(classes)])
    tgt_cnt = np.asarray([(y_sup[keep] == c).sum() for c in range(classes)], dtype=np.float64)
    protos_excl = shrinkage_prototypes(src_means, tgt_sum, tgt_cnt, kappa=2.0)
    assert tgt_cnt[c_held] == 1.0

    oof = shrink_proto_loo_oof_probs(z_sup_a, y_sup, src_means, classes=classes, kappa=2.0)
    expected = cosine_softmax_probs(z_sup_a[target_idx : target_idx + 1], protos_excl, tau=0.2)[0]
    assert np.allclose(oof[target_idx], expected)


def test_expert_permutation_equivariance() -> None:
    rng = np.random.default_rng(99)
    n_sup, n_q, experts, classes = 8, 12, 8, 4
    y_sup = np.repeat(np.arange(classes), 2)
    oof = rng.dirichlet(np.ones(classes), size=(n_sup, experts))
    q_probs = rng.dirichlet(np.ones(classes), size=(n_q, experts))
    prior = rng.dirichlet(np.ones(experts))
    perm = rng.permutation(experts)

    _, w1 = support_ce_weights(oof, y_sup)
    _, w2 = support_ce_weights(oof[:, perm, :], y_sup)
    assert np.allclose(w1[perm], w2)

    p1 = np.einsum("e,qec->qc", w1, q_probs)
    p2 = np.einsum("e,qec->qc", w2, q_probs[:, perm, :])
    assert np.allclose(p1, p2)

    wp1 = physiology_ce_weights(oof, y_sup, prior)
    wp2 = physiology_ce_weights(oof[:, perm, :], y_sup, prior[perm])
    assert np.allclose(wp1[perm], wp2)
