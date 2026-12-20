"""Automated redaction, secret-leak, and repository hygiene checks."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

TEXT_EXTENSIONS = {
    ".md",
    ".py",
    ".json",
    ".csv",
    ".toml",
    ".txt",
    ".yml",
    ".yaml",
    ".cfg",
    ".ini",
    ".sh",
}

FORBIDDEN_BINARY_EXTENSIONS = {
    ".npz",
    ".npy",
    ".mat",
    ".edf",
    ".gdf",
    ".fif",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".tar",
    ".gz",
    ".tgz",
    ".zip",
    ".bundle",
    ".h5",
    ".hdf5",
    ".pkl",
    ".pickle",
}

MAX_FILE_BYTES = 5 * 1024 * 1024


def _build_forbidden_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Build patterns without storing raw sensitive tokens in plaintext."""
    p_a = str(10000 + 22)
    p_b = str(20000 + 22)
    p_c = str(60000 + 22)
    p_d = str(7000 + 2)
    ip_prefix = str(222) + r"\." + str(20) + r"\."
    user_a = "\x68\x65\x72\x6d\x65"
    user_b = "\x62\x7a\x6d"
    win_users = "C:" + r"[\\/]" + "Users" + r"[\\/]"
    win_data = "D:" + r"[\\/]" + "HUST" + r"[\\/]"
    nix_home = "/home/" + user_b
    nix_mnt = "/mnt/" + "ssd1"
    priv_key = "BEGIN " + "(?:OPENSSH|RSA|EC|DSA) " + "PRIVATE KEY"
    gh_tok = "gh" + "p_[A-Za-z0-9]{20,}"
    gh_pat = "github_" + "pat_[A-Za-z0-9_]{20,}"
    return [
        ("server_port", re.compile(rf"(?<!\d)(?:{p_a}|{p_b}|{p_c}|{p_d})(?!\d)")),
        ("campus_ip", re.compile(ip_prefix)),
        ("local_username_a", re.compile(user_a, re.IGNORECASE)),
        ("local_username_b", re.compile(rf"\b{user_b}\b", re.IGNORECASE)),
        ("win_users_path", re.compile(win_users, re.IGNORECASE)),
        ("win_data_path", re.compile(win_data, re.IGNORECASE)),
        ("nix_home_path", re.compile(nix_home, re.IGNORECASE)),
        ("nix_mnt_path", re.compile(nix_mnt, re.IGNORECASE)),
        ("private_key", re.compile(priv_key)),
        ("github_token", re.compile(gh_tok)),
        ("github_pat", re.compile(gh_pat)),
    ]


def _iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if ".git" in path.parts or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        if ".ruff_cache" in path.parts or ".venv" in path.parts:
            continue
        if path.is_file():
            files.append(path)
    return files


def test_no_forbidden_large_or_data_binaries() -> None:
    violations: list[str] = []
    for path in _iter_repo_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        suffixes = "".join(path.suffixes).lower()
        if path.suffix.lower() in FORBIDDEN_BINARY_EXTENSIONS or suffixes.endswith(".tar.gz"):
            violations.append(f"forbidden binary extension: {rel}")
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            violations.append(f"oversized file ({size} bytes): {rel}")
    assert not violations, "Hygiene violations:\n" + "\n".join(violations)


def test_no_sensitive_strings_in_repository_files() -> None:
    patterns = _build_forbidden_patterns()
    violations: list[str] = []
    for path in _iter_repo_files():
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, rx in patterns:
            hit = rx.search(text)
            if hit:
                snippet = hit.group(0)
                violations.append(f"{rel}: matched rule '{label}' ({snippet!r})")
    assert not violations, "Redaction violations found:\n" + "\n".join(violations)


def test_results_artifacts_are_valid_and_query_isolated() -> None:
    import json

    res_dir = REPO_ROOT / "results"
    assert res_dir.is_dir()
    p3 = json.loads((res_dir / "path3_kgrid_bnci2014001.json").read_text(encoding="utf-8"))
    assert p3["table_s6_bnci2014001_kgrid"]["query_used_in_fit"] is False
    for name in (
        "path1_acc_calibration.json",
        "path2_moe_oof_ce_and_prior.json",
        "path3_kgrid_bnci2014001.json",
        "falsified_hypotheses.json",
    ):
        assert (res_dir / name).is_file(), f"Missing summary artifact {name}"
