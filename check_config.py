#!/usr/bin/env python3
"""Configuration and dependency readiness check before the workflow starts.

This checker runs before the main pipeline. It verifies:
- Python version
- required external libraries
- optional external libraries
- the four config YAML files: settings.yaml, sources.yaml, quality.yaml, processing.yaml
- key project paths and simple configuration expectations

Results are reported on the terminal through Python's logging library.
- INFO means the item is good.
- ERROR means the item failed or is missing.
"""
from __future__ import annotations

import importlib
import logging
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# Use the standard logging library for terminal output.
# INFO means the check passed.
# ERROR means the check failed.
# WARNING is used for non-blocking optional issues.
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
    stream=sys.stdout,
)
LOG = logging.getLogger("gpt.config")


def check_python() -> bool:
    """Check the minimum Python version for this project."""
    ok = sys.version_info >= (3, 9)
    if ok:
        LOG.info("PYTHON OK | %s", sys.version.split()[0])
    else:
        LOG.error("PYTHON FAIL | Python 3.9 or newer is expected. Found: %s", sys.version.split()[0])
    return ok


def _package_version(name: str) -> str:
    """Get a package version string without importing heavy libs."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown version"


def check_package(name: str, *, optional: bool = False) -> bool:
    """Check one package by import and report its version if possible.

    Each package is checked independently. A slow or heavy package does
    not stop the other checks.
    """
    try:
        importlib.import_module(name)
    except Exception as exc:
        if optional:
            LOG.warning("PKG-OPT FAIL | %s: %s", name, exc)
            return True
        LOG.error("PKG FAIL | %s: %s", name, exc)
        return False
    label = name if not optional else f"optional:{name}"
    LOG.info("%s OK | %s (%s)", "PKG" if not optional else "PKG-OPT", label, _package_version(name))
    return True


def check_path(path: Path, label: str, *, exists: bool = True) -> bool:
    """Check a local path expectation and report the result."""
    actual = path.exists() if exists else not path.exists()
    if actual:
        extra = ""
        if path.is_file():
            extra = f", file={path.name}"
        elif path.is_dir():
            extra = f", dir={path.name}"
        LOG.info("PATH OK | %s%s", label, extra)
        return True
    LOG.error("PATH FAIL | %s: expected path not found at %s", label, path)
    return False


def check_environment(key: str, *, optional: bool = False) -> bool:
    """Check one environment variable."""
    value = os.environ.get(key)
    if value:
        LOG.info("ENV OK | %s is set", key)
        return True
    if optional:
        LOG.info("ENV-OPT OK | %s is not set (optional)", key)
        return True
    LOG.error("ENV FAIL | %s is not set", key)
    return False


def check_config_file(path: Path, label: str) -> bool:
    """Check that a config YAML file exists and has content."""
    if not path.is_file():
        LOG.error("CONFIG FAIL | %s not found at %s", label, path)
        return False
    try:
        import yaml
        with path.open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        if not isinstance(data, dict) or not data:
            LOG.error("CONFIG FAIL | %s exists but is empty or invalid", label)
            return False
        LOG.info("CONFIG OK | %s loaded (%d keys)", label, len(data))
        return True
    except Exception as exc:
        LOG.error("CONFIG FAIL | %s could not be parsed: %s", label, exc)
        return False


def main() -> int:
    """Run configuration checks and report the readiness state."""
    LOG.info("=== Configuration checks ===")

    python_ok = check_python()

    # These are the libraries this workflow expects before it starts.
    # Each one is checked independently.
    required_packages = [
        "datasets",
        "pyarrow",
        "pypdf",
    ]
    optional_packages = [
        "torch",
        "numpy",
    ]

    pkg_ok = True
    for pkg in required_packages:
        if not check_package(pkg, optional=False):
            pkg_ok = False
    for pkg in optional_packages:
        check_package(pkg, optional=True)

    project_root = Path(__file__).resolve().parent
    data_root = project_root.parent / "data"
    config_dir = project_root / "config"

    path_ok = True
    path_ok &= check_path(project_root, "project_root")
    path_ok &= check_path(project_root / "data_engine", "data_engine package")

    # The config folder and its four YAML files are required.
    path_ok &= check_path(config_dir, "config folder")
    path_ok &= check_config_file(config_dir / "settings.yaml", "settings.yaml")
    path_ok &= check_config_file(config_dir / "sources.yaml", "sources.yaml")
    path_ok &= check_config_file(config_dir / "quality.yaml", "quality.yaml")
    path_ok &= check_config_file(config_dir / "processing.yaml", "processing.yaml")

    # The data folders are useful, but the workflow can still run without them.
    check_path(data_root, "data folder", exists=True)
    check_path(data_root / "processed", "data/processed folder", exists=False)

    env_ok = True
    env_ok &= check_environment("GUARDIAN_API_KEY", optional=True)

    # Verify the config loader can read the config.
    try:
        sys.path.insert(0, str(project_root))
        from data_engine.config_loader import get_config
        cfg = get_config()
        LOG.info("CONFIG OK | config_loader reads config (%s)", cfg)
    except Exception as exc:
        LOG.error("CONFIG FAIL | config_loader could not load config: %s", exc)
        return 4

    LOG.info("=== Configuration checks done ===")
    if not python_ok or not pkg_ok or not path_ok or not env_ok:
        LOG.error("CONFIG FAIL | Some configuration checks failed. Fix them before the workflow starts.")
        return 4
    LOG.info("CONFIG OK | Project configuration looks ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
