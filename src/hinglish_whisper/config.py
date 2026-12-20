"""Load YAML configs.

A config file may start with `extends: other.yaml`; it is then merged on top of
that file, so configs/smoke.yaml only lists what differs from configs/default.yaml.
Values can also be overridden from the command line with `--set a.b=value`.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Return a copy of `base` with `override` merged in (nested dicts are merged, not replaced)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = deep_merge(load_config(path.parent / parent), cfg)
    for item in overrides or []:
        apply_override(cfg, item)
    return cfg


def apply_override(cfg: dict, item: str) -> None:
    """Apply one `a.b.c=value` override. The value is parsed as YAML, so 3 -> int, null -> None."""
    if "=" not in item:
        raise ValueError(f"override must look like key=value, got {item!r}")
    dotted, raw = item.split("=", 1)
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = yaml.safe_load(raw)


def config_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override a config value, e.g. train.max_steps=100")
    return parser
