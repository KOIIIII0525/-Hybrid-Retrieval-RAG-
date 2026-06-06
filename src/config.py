from __future__ import annotations

import os
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    apply_runtime_env(config)
    return config


def apply_runtime_env(config: dict) -> None:
    runtime = config.get("runtime", {})
    hf_home = runtime.get("hf_home")
    if hf_home and "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = str(Path(hf_home))

