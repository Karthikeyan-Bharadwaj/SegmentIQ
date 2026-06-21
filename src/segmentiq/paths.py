"""Canonical filesystem paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
DEFAULT_CONFIG = ROOT / "config.yaml"


def ensure_dirs() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
