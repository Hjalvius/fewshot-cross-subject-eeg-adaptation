"""Leak-free few-shot cross-subject EEG adaptation toolkit."""

from fewshot_eeg.metrics import (
    classification_summary,
    paired_bootstrap_ci,
    worst_k_tail,
)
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
from fewshot_eeg.s6_config import (
    TABLE_S6_COCV,
    TABLE_S6_LOSO,
    DBConformerS6Config,
    EEGNetSpec,
    compute_effective_samples,
    get_s6_config,
)

__all__ = [
    "DBConformerS6Config",
    "EEGNetSpec",
    "TABLE_S6_COCV",
    "TABLE_S6_LOSO",
    "classification_summary",
    "compute_class_means",
    "compute_effective_samples",
    "conservative_prior_fallback",
    "cosine_softmax_probs",
    "entropy_weighted_blend",
    "get_s6_config",
    "l2_normalize",
    "paired_bootstrap_ci",
    "physiology_ce_weights",
    "shrink_proto_loo_oof_probs",
    "shrinkage_prototypes",
    "support_ce_weights",
    "target_proto_oof_probs",
    "top_quarter_weights",
    "worst_k_tail",
]
