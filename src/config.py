"""Configuration loading.

Every script in this project takes a ``--config`` argument pointing at a YAML
file. This module is the single place that reads those files, so no other
module ever needs to know where settings live or how paths are resolved.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

# The repository root is the parent of src/. Relative paths inside the config
# are resolved against it so scripts behave the same regardless of the
# directory they are launched from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class Config:
    """Read-only view over a parsed YAML config file."""

    def __init__(self, data: dict[str, Any], source: Path | None = None) -> None:
        if not isinstance(data, dict):
            raise TypeError(f"Config expects a mapping, got {type(data).__name__}")
        self._data = data
        self.source = source

    # -- access -------------------------------------------------------------

    def get(self, dotted_key: str, default: Any = "__raise__") -> Any:
        """Return a nested value using dotted notation, e.g. ``model.params``.

        Raises ``KeyError`` when the key is absent and no default is supplied,
        which surfaces typos in config files immediately instead of silently
        training with a wrong value.
        """
        node: Any = self._data
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                if default == "__raise__":
                    raise KeyError(f"Missing config key: '{dotted_key}'")
                return default
            node = node[part]
        return copy.deepcopy(node) if isinstance(node, (dict, list)) else node

    def path(self, dotted_key: str, default: Any = "__raise__") -> Path:
        """Return a config value as an absolute path under the project root."""
        value = self.get(dotted_key, default)
        candidate = Path(value)
        return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def flatten(self, prefix: str = "") -> dict[str, Any]:
        """Flatten to ``{"model.params.C": 1.0, ...}`` for MLflow logging."""
        return _flatten(self._data, prefix)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"Config(source={self.source}, keys={list(self._data)})"


def _flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            flat.update(_flatten(value, child))
    elif isinstance(node, list):
        flat[prefix] = ",".join(str(item) for item in node) if node else ""
    else:
        flat[prefix] = node
    return flat


def resolve_tracking_uri(uri: str) -> str:
    """Make a relative MLflow tracking URI absolute against the project root.

    Without this, ``file:./mlruns`` would resolve against the current working
    directory, so a script launched from a subdirectory would start a fresh
    store and the runs would scatter instead of accumulating in one place.

    Both ``file:`` and ``sqlite:///`` are handled, so switching the backend in
    the config needs no code change.
    """
    for scheme in ("sqlite:///", "file:"):
        if uri.startswith(scheme):
            remainder = uri[len(scheme) :].lstrip("/")
            if remainder and not Path(remainder).is_absolute():
                absolute = (PROJECT_ROOT / remainder).resolve()
                separator = "///" if scheme == "sqlite:///" else "//"
                return f"{scheme.rstrip(':/')}:{separator}{absolute}"
    return uri


def load_config(config_path: str | Path | None = None) -> Config:
    """Load a YAML config file into a :class:`Config`."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        raise ValueError(f"Config file is empty: {path}")
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping at the top level: {path}")

    # An experiment file may declare `extends: ../config.yaml` and then override
    # only the handful of keys it changes, instead of duplicating the baseline.
    parent_ref = data.pop("extends", None)
    if parent_ref is not None:
        parent_path = (path.parent / parent_ref).resolve()
        if parent_path == path.resolve():
            raise ValueError(f"Config cannot extend itself: {path}")
        parent = load_config(parent_path)
        data = _deep_merge(parent.as_dict(), data)

    return Config(data, source=path)


# Hyperparameters are specific to one estimator class, so merging a random
# forest's params on top of a logistic regression's would hand `C=1.0` to
# RandomForestClassifier. These paths are replaced wholesale instead.
REPLACE_PATHS = frozenset({"model.params"})


def _deep_merge(
    base: dict[str, Any], override: dict[str, Any], prefix: str = ""
) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base``, returning a new dict.

    Nested mappings merge key by key, except for the paths in
    :data:`REPLACE_PATHS`. Every other type (including lists) is replaced
    outright, so an experiment can shorten a feature list.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if (
            path not in REPLACE_PATHS
            and key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value, path)
        else:
            merged[key] = copy.deepcopy(value)
    return merged
