"""Tests for Table-S6 DBConformer configs, adapter trimming, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fewshot_eeg.metrics import (
    classification_summary,
    paired_bootstrap_ci,
    worst_k_tail,
)
from fewshot_eeg.s6_config import (
    TABLE_S6_COCV,
    TABLE_S6_LOSO,
    EEGNetSpec,
    build_s6_adapter,
    compute_effective_samples,
    get_s6_config,
    patch_dbconformer_heads,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_table_s6_registry_matches_json_config() -> None:
    cfg_json = json.loads(
        (REPO_ROOT / "configs" / "table_s6_loso.json").read_text(encoding="utf-8")
    )
    for name, entry in cfg_json["LOSO"].items():
        cfg = get_s6_config(name, scenario="LOSO")
        assert cfg.patch_size == entry["patch_size"]
        assert cfg.emb_size == entry["emb_size"]
        assert cfg.tem_depth == entry["tem_depth"]
        assert cfg.tem_heads == entry["tem_heads"] == 2
        assert cfg.chn_depth == entry["chn_depth"]
        assert cfg.chn_heads == entry["chn_heads"] == 2
        assert cfg.latent_dim == entry["latent_dim"]
    assert set(TABLE_S6_COCV) == {
        "BNCI2014001",
        "BNCI2014004",
        "Zhou2016",
        "Blankertz2007",
        "BNCI2014002",
        "OpenBMI",
    }
    assert len(TABLE_S6_LOSO) == 9


def test_deterministic_patch_trimming() -> None:
    assert compute_effective_samples(1001, 125) == 1000
    assert compute_effective_samples(1126, 125) == 1125
    assert compute_effective_samples(1250, 125) == 1250
    assert compute_effective_samples(2000, 100) == 2000
    assert compute_effective_samples(1024, 128) == 1024
    with pytest.raises(ValueError):
        compute_effective_samples(64, 125)


def test_eegnet_spec_and_torch_adapter_and_head_patch() -> None:
    torch = pytest.importorskip("torch")
    from torch import nn

    spec = EEGNetSpec()
    assert spec.kernel_length(250) == 125

    class _DummyBlock(nn.Module):
        def __init__(self, emb_size: int, num_heads: int = 10) -> None:
            super().__init__()
            self.emb_size = emb_size
            self.num_heads = num_heads

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _DummyDB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(1)
            self.temporal_transformer = nn.Sequential(_DummyBlock(40, num_heads=10))
            self.spatial_transformer = nn.Sequential(_DummyBlock(40, num_heads=10))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = x.mean(dim=(-1, -2)).repeat(1, 80)
            logits = z[:, :4]
            return z, logits

    cfg = get_s6_config("BNCI2014001", scenario="LOSO")
    net = patch_dbconformer_heads(_DummyDB(), cfg, _DummyBlock)
    assert len(net.temporal_transformer) == 2
    assert all(b.num_heads == 2 for b in net.temporal_transformer)
    assert len(net.spatial_transformer) == 2
    assert all(b.num_heads == 2 for b in net.spatial_transformer)

    adapter = build_s6_adapter(
        net, "DBConformer_S6", samples=1001, kind="tuple", feature_dim=80, s6_config=cfg
    )
    assert adapter.effective_samples == 1000
    z, logits = adapter(torch.zeros((2, 22, 1001)))
    assert tuple(z.shape) == (2, 80)
    assert tuple(logits.shape) == (2, 4)


def test_metrics_bootstrap_and_tail_audit() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])
    m = classification_summary(y, p)
    assert np.isclose(m["ba"], 100.0)
    assert np.isclose(m["acc"], 100.0)
    assert np.isclose(m["macro_f1"], 100.0)
    assert m["ce"] > 0.0
    assert m["brier"] > 0.0

    diffs = np.array([2.0, 2.0, 2.0, 2.0])
    lo, hi = paired_bootstrap_ci(diffs, n_boot=200)
    assert lo == hi == 2.0

    tail = worst_k_tail(["s1", "s2", "s3", "s4"], np.array([5.0, -8.1, -4.7, -5.1]), k=3)
    assert [t["subject"] for t in tail] == ["s2", "s4", "s3"]
