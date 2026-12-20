"""Exact IEEE JBHI Table-S6 DBConformer & EEGNet specs plus non-invasive adapters.

Fixes two subtle upstream DBConformer discrepancies without modifying upstream code:
1. TransformerEncoder hardcodes num_heads=10 instead of Table-S6 num_heads=2.
2. Stem.forward silently drops 1 trailing sample when data_name != 'MI1-7'.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

Scenario = Literal["LOSO", "CO/CV"]


@dataclass(frozen=True)
class DBConformerS6Config:
    """Exact Table-S6 hyperparameter tuple for DBConformer."""

    dataset: str
    task: Scenario
    patch_size: int
    emb_size: int
    tem_depth: int
    tem_heads: int
    chn_depth: int
    chn_heads: int
    spa_dim: int = 16
    note: str = "IEEE JBHI Table S6"

    @property
    def latent_dim(self) -> int:
        return self.emb_size * 2

    def validate(self) -> None:
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if self.emb_size % self.tem_heads != 0:
            raise ValueError(
                f"emb_size ({self.emb_size}) not divisible by tem_heads ({self.tem_heads})"
            )
        if self.emb_size % self.chn_heads != 0:
            raise ValueError(
                f"emb_size ({self.emb_size}) not divisible by chn_heads ({self.chn_heads})"
            )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["latent_dim"] = self.latent_dim
        return data


@dataclass(frozen=True)
class EEGNetSpec:
    """Standard EEGNet constructor parameters used across matched comparisons."""

    f1: int = 8
    d: int = 2
    kernel_length_divisor: int = 2
    dropout: float = 0.5
    pool_1: int = 4
    pool_2: int = 8

    def kernel_length(self, sample_rate: int) -> int:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        return sample_rate // self.kernel_length_divisor


TABLE_S6_COCV: dict[str, DBConformerS6Config] = {
    "BNCI2014001": DBConformerS6Config("BNCI2014001", "CO/CV", 125, 40, 2, 2, 2, 2),
    "BNCI2014004": DBConformerS6Config("BNCI2014004", "CO/CV", 125, 40, 2, 2, 2, 2),
    "Zhou2016": DBConformerS6Config("Zhou2016", "CO/CV", 125, 40, 2, 2, 2, 2),
    "Blankertz2007": DBConformerS6Config("Blankertz2007", "CO/CV", 125, 40, 2, 2, 2, 2),
    "BNCI2014002": DBConformerS6Config("BNCI2014002", "CO/CV", 128, 40, 4, 2, 4, 2),
    "OpenBMI": DBConformerS6Config("OpenBMI", "CO/CV", 32, 40, 4, 2, 4, 2),
}

TABLE_S6_LOSO: dict[str, DBConformerS6Config] = {
    "BNCI2014001": DBConformerS6Config("BNCI2014001", "LOSO", 125, 40, 2, 2, 2, 2),
    "BNCI2014004": DBConformerS6Config("BNCI2014004", "LOSO", 125, 40, 2, 2, 2, 2),
    "Zhou2016": DBConformerS6Config("Zhou2016", "LOSO", 125, 40, 6, 2, 6, 2),
    "Blankertz2007": DBConformerS6Config("Blankertz2007", "LOSO", 125, 40, 6, 2, 6, 2),
    "BNCI2014002": DBConformerS6Config("BNCI2014002", "LOSO", 128, 40, 6, 2, 6, 2),
    "OpenBMI": DBConformerS6Config("OpenBMI", "LOSO", 32, 40, 6, 2, 6, 2),
    "CHSZ": DBConformerS6Config("CHSZ", "LOSO", 100, 60, 2, 2, 2, 2),
    "NICU": DBConformerS6Config("NICU", "LOSO", 128, 60, 2, 2, 2, 2),
    "self_collected_mi_3class_250hz": DBConformerS6Config(
        "self_collected_mi_3class_250hz",
        "LOSO",
        125,
        40,
        2,
        2,
        2,
        2,
        note="250 Hz 3-class MI extension matching BNCI2014001 Table-S6 LOSO",
    ),
}

_ALIASES = {
    "bnci2014001": "BNCI2014001",
    "bnci2014002": "BNCI2014002",
    "bnci2014004": "BNCI2014004",
    "zhou2016": "Zhou2016",
    "blankertz2007": "Blankertz2007",
    "mi1-7": "Blankertz2007",
    "openbmi": "OpenBMI",
    "chsz": "CHSZ",
    "nicu": "NICU",
    "session2": "self_collected_mi_3class_250hz",
    "self_collected_mi_3class_250hz": "self_collected_mi_3class_250hz",
}


def get_s6_config(dataset_key: str, scenario: Scenario = "LOSO") -> DBConformerS6Config:
    """Resolve a Table-S6 DBConformer configuration by dataset alias and protocol."""
    canonical = _ALIASES.get(dataset_key.lower(), dataset_key)
    table = TABLE_S6_LOSO if scenario == "LOSO" else TABLE_S6_COCV
    if canonical not in table:
        raise KeyError(
            f"Unknown dataset '{dataset_key}' for scenario '{scenario}'. Available: {sorted(table)}"
        )
    cfg = table[canonical]
    cfg.validate()
    return cfg


def compute_effective_samples(samples: int, patch_size: int) -> int:
    """Deterministic floor-to-patch-multiple length replacing implicit :-1 slicing.

    Examples: (1001, 125) -> 1000, (1126, 125) -> 1125, (1250, 125) -> 1250,
    (2000, 100) -> 2000, (1024, 128) -> 1024.
    """
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    eff = (samples // patch_size) * patch_size
    if eff <= 0:
        raise ValueError(f"Input length {samples} is smaller than patch_size {patch_size}.")
    return eff


def build_s6_adapter(
    backbone: Any,
    name: Literal["EEGNet", "DBConformer_S6"],
    samples: int,
    *,
    kind: Literal["features", "tuple"],
    feature_dim: int,
    head: Any | None = None,
    s6_config: DBConformerS6Config | None = None,
) -> Any:
    """Wrap any PyTorch EEG backbone into a unified (latent, logits) interface.

    Requires torch at call time so NumPy-only users remain lightweight.
    """
    import torch
    from torch import nn

    if s6_config is not None:
        s6_config.validate()
        eff_samples = compute_effective_samples(samples, s6_config.patch_size)
    else:
        eff_samples = samples

    class _Adapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.name = name
            self.backbone = backbone
            self.kind = kind
            self.feature_dim = feature_dim
            self.head = head
            self.effective_samples = eff_samples
            self.s6_config = s6_config

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if x.ndim != 3:
                raise ValueError(f"Expected (B, C, T) input, got {tuple(x.shape)}")
            if x.shape[-1] < self.effective_samples:
                raise ValueError(
                    f"Input length {x.shape[-1]} < effective_samples {self.effective_samples}"
                )
            if x.shape[-1] != self.effective_samples:
                x = x[..., : self.effective_samples]
            x = x.unsqueeze(1)
            out = self.backbone(x)
            if self.kind == "tuple":
                z, logits = out
                return z.flatten(1), logits
            z = out.flatten(1)
            if self.head is None:
                raise RuntimeError("Feature backbone requires a classification head.")
            return z, self.head(z)

    return _Adapter()


def patch_dbconformer_heads(
    net: Any,
    cfg: DBConformerS6Config,
    block_factory: Callable[..., Any],
) -> Any:
    """Replace DBConformer temporal/spatial transformer blocks to match Table-S6 heads."""
    from torch import nn

    cfg.validate()
    net.temporal_transformer = nn.Sequential(
        *[block_factory(cfg.emb_size, num_heads=cfg.tem_heads) for _ in range(cfg.tem_depth)]
    )
    net.spatial_transformer = nn.Sequential(
        *[block_factory(cfg.emb_size, num_heads=cfg.chn_heads) for _ in range(cfg.chn_depth)]
    )
    for layer in net.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.reset_running_stats()
    return net
