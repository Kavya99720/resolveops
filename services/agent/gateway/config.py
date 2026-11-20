"""Load the Gateway's limits from YAML. This is the only file here that does I/O."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import yaml

from .models import PolicyConfig

# services/agent/gateway/config.py -> repo root is three folders up.
DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[3] / "policies" / "policy_config.yaml"


def load_policy_config(path: str | Path = DEFAULT_POLICY_PATH) -> PolicyConfig:
    """Read the YAML file and return a validated PolicyConfig.

    Raises ValueError if a key is missing, unknown, or not a non-negative integer.
    """
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("policy config must be a mapping of names to numbers")

    expected = {field.name for field in fields(PolicyConfig)}
    missing = expected - data.keys()
    unknown = data.keys() - expected
    if missing or unknown:
        raise ValueError(f"policy config keys wrong: missing={sorted(missing)} unknown={sorted(unknown)}")

    for name, value in data.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"policy config '{name}' must be a non-negative integer")
    return PolicyConfig(**data)
