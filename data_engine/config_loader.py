"""Load and expose the project configuration from the config/ folder.

The configuration lives in four YAML files:

- config/settings.yaml   – project-wide application settings
- config/sources.yaml    – data source definitions
- config/quality.yaml    – document quality filters
- config/processing.yaml – pipeline processing settings

All four are loaded at once and exposed as a single Config object.
Other modules access the config through load_config() or the module-level
CONFIG singleton.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"

CONFIG: dict[str, Any] | None = None


class Config:
    """Read-only view over the four YAML configuration files.

    Use dot-notation access: config.settings, config.sources, config.quality,
    config.processing. Each returns the parsed YAML content as a dict.
    """

    def __init__(self, settings: dict[str, Any], sources: dict[str, Any],
                 quality: dict[str, Any], processing: dict[str, Any]) -> None:
        self._settings = settings
        self._sources = sources
        self._quality = quality
        self._processing = processing

    @property
    def settings(self) -> dict[str, Any]:
        return self._settings

    @property
    def sources(self) -> dict[str, Any]:
        return self._sources

    @property
    def quality(self) -> dict[str, Any]:
        return self._quality

    @property
    def processing(self) -> dict[str, Any]:
        return self._processing

    def get(self, key: str, default: Any = None) -> Any:
        """Dot-separated key lookup across all config sections.

        Example: config.get("processing.schema.version") returns "1.0.0".
        """
        parts = key.split(".")
        data: dict[str, Any] = {
            "settings": self._settings,
            "sources": self._sources,
            "quality": self._quality,
            "processing": self._processing,
        }
        for part in parts:
            if not isinstance(data, dict) or part not in data:
                return default
            data = data[part]
        return data

    def __repr__(self) -> str:
        return (
            f"Config(settings={len(self._settings)} keys, "
            f"sources={len(self._sources)} keys, "
            f"quality={len(self._quality)} keys, "
            f"processing={len(self._processing)} keys)"
        )


def _load_yaml(path: Path, unwrap: bool = False) -> dict[str, Any]:
    """Load a YAML file and return its content as a dict.

    If unwrap=True and the file has a single top-level key, the value under
    that key is returned instead. This handles YAML files that wrap their
    content in one top-level key (e.g. processing.yaml uses 'processing:').

    Returns an empty dict if the file does not exist.
    """
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if unwrap and isinstance(data, dict) and len(data) == 1:
        key = next(iter(data))
        inner = data[key]
        if isinstance(inner, dict):
            return inner
    return data


def load_config(config_dir: Path | None = None) -> Config:
    """Load all four config files from the given directory (or the default).

    The default directory is the project's config/ folder.

    Files that wrap their content in a single top-level key (sources.yaml,
    quality.yaml, processing.yaml) are unwrapped so the inner dict is exposed
    directly.
    """
    base = config_dir or CONFIG_DIR
    settings = _load_yaml(base / "settings.yaml")
    sources = _load_yaml(base / "sources.yaml", unwrap=True)
    quality = _load_yaml(base / "quality.yaml", unwrap=True)
    processing = _load_yaml(base / "processing.yaml", unwrap=True)
    return Config(settings, sources, quality, processing)


def reload_config(config_dir: Path | None = None) -> Config:
    """Reload configuration from disk (useful after external edits)."""
    global CONFIG
    CONFIG = load_config(config_dir)
    return CONFIG


def get_config() -> Config:
    """Return the loaded config, loading it first if needed."""
    global CONFIG
    if CONFIG is None:
        CONFIG = load_config()
    return CONFIG


# Load automatically on first import so other modules can use the singleton.
CONFIG = load_config()
