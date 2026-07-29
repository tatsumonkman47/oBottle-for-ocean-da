# SPDX-License-Identifier: Apache-2.0
"""Site-independent resolution of data and asset paths.

Every filesystem location this project needs is resolved through one of the
``resolve_*`` functions below, which share a single precedence order:

1. **Explicit argument** — a path passed by the caller (usually straight from
   a config field such as ``cfg.data_dir``). Always wins.
2. **Environment variable** — e.g. ``OBOTTLE_DATA_DIR``. Lets a user point a
   whole checkout at their own filesystem without editing tracked files.
3. **Packaged default** — only where the repo ships the asset itself (the SST
   climatology). Makes the common case work with zero configuration.

If none resolve, the functions raise :class:`PathResolutionError` with a
message naming the config field *and* the environment variable to set, rather
than a bare ``NameError`` or ``FileNotFoundError`` from deep inside a loader.

This module lives at the bottom of the import graph — ``ocean_diffusion`` and
``ocean_inference`` both depend on ``cbottle``, so putting it here keeps the
dependency direction one-way.
"""

from __future__ import annotations

import os
from typing import Iterable, Optional

__all__ = [
    "PathResolutionError",
    "CLIMATOLOGY_ENV_VAR",
    "DATA_DIR_ENV_VAR",
    "PATCH_COORDS_ENV_VAR",
    "BUNDLE_DIR_ENV_VAR",
    "packaged_climatology_path",
    "resolve_climatology_path",
    "resolve_data_dir",
    "resolve_patch_coords_path",
    "resolve_bundle_dir",
]


CLIMATOLOGY_ENV_VAR = "OBOTTLE_CLIMATOLOGY"
DATA_DIR_ENV_VAR = "OBOTTLE_DATA_DIR"
PATCH_COORDS_ENV_VAR = "OBOTTLE_PATCH_COORDS"
BUNDLE_DIR_ENV_VAR = "OBOTTLE_BUNDLE_DIR"

_CLIMATOLOGY_FILENAME = "SST_NP_daily_climatology.nc"


class PathResolutionError(FileNotFoundError):
    """Raised when a required data path cannot be resolved.

    Subclasses ``FileNotFoundError`` so existing ``except FileNotFoundError``
    handlers keep working.
    """


def _describe_sources(env_var: str, config_field: Optional[str]) -> str:
    """Build the 'here is how to fix it' half of an error message."""
    lines = []
    if config_field is not None:
        lines.append(f"  - set `{config_field}` in your config YAML or on the CLI")
    lines.append(f"  - or export {env_var}=/path/to/target")
    return "\n".join(lines)


def _first_existing(candidates: Iterable[Optional[str]]) -> Optional[str]:
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    return None


def packaged_climatology_path() -> Optional[str]:
    """Return the climatology shipped inside the ``cbottle`` package, if present.

    Declared in ``pyproject.toml`` under ``[tool.setuptools.package-data]``, so
    it survives both editable and regular installs. Returns ``None`` rather
    than raising, so callers can fall through to their own error message.
    """
    try:
        from importlib.resources import files

        ref = files("cbottle.ocean_datasets") / "data" / _CLIMATOLOGY_FILENAME
        if ref.is_file():
            return str(ref)
    except (ImportError, ModuleNotFoundError, TypeError):
        pass

    # Fallback for layouts where importlib.resources can't introspect the
    # package (e.g. a bare source tree on sys.path, no install).
    local = os.path.join(os.path.dirname(__file__), "data", _CLIMATOLOGY_FILENAME)
    return local if os.path.isfile(local) else None


def resolve_climatology_path(path: Optional[str] = None) -> str:
    """Resolve the daily SST climatology used for seasonal de-meaning.

    The repo ships this file (~15 KB), so the packaged copy is the default and
    no configuration is needed unless you want a different climatology.

    Args:
        path: Explicit override. If given it must exist.

    Returns:
        Absolute or package-relative path to a readable NetCDF file.

    Raises:
        PathResolutionError: If ``path`` was given but missing, or if nothing
            resolved at all (which means the package data went missing).
    """
    if path is not None:
        if not os.path.exists(path):
            raise PathResolutionError(
                f"Climatology path does not exist: {path!r}"
            )
        return path

    env = os.environ.get(CLIMATOLOGY_ENV_VAR)
    if env:
        if not os.path.exists(env):
            raise PathResolutionError(
                f"{CLIMATOLOGY_ENV_VAR} points at a missing file: {env!r}"
            )
        return env

    packaged = packaged_climatology_path()
    if packaged is not None:
        return packaged

    raise PathResolutionError(
        "Could not locate the SST daily climatology.\n"
        f"Expected the packaged copy at cbottle/ocean_datasets/data/{_CLIMATOLOGY_FILENAME}.\n"
        "Reinstall the package (pip install -e .), or point at your own copy:\n"
        + _describe_sources(CLIMATOLOGY_ENV_VAR, "climatology_path")
    )


def resolve_data_dir(path: Optional[str] = None) -> str:
    """Resolve the root directory holding the tiled zarr training stores.

    There is no default: this is site- and dataset-specific by nature.

    Args:
        path: Explicit override, usually ``cfg.data_dir``. Ignored if falsy so
            an empty config field falls through to the environment variable.

    Raises:
        PathResolutionError: If nothing resolved, or the resolved path is
            missing — with the config field and env var named in the message.
    """
    resolved = path or os.environ.get(DATA_DIR_ENV_VAR)
    if not resolved:
        raise PathResolutionError(
            "No training data directory configured. This is the root holding "
            "your per-field zarr stores.\n"
            + _describe_sources(DATA_DIR_ENV_VAR, "data_dir")
            + "\n\nNo data yet? Train on the built-in dummy dataset instead:\n"
            "  python examples/train/train_ocean_diffusion.py dataset=dummy"
        )
    if not os.path.isdir(resolved):
        raise PathResolutionError(
            f"Training data directory does not exist: {resolved!r}\n"
            + _describe_sources(DATA_DIR_ENV_VAR, "data_dir")
        )
    return resolved


def resolve_patch_coords_path(path: Optional[str] = None) -> str:
    """Resolve the ``.npy`` of tile centre coordinates that indexes the dataset.

    Args:
        path: Explicit override, usually ``cfg.patch_coords_path``.

    Raises:
        PathResolutionError: If nothing resolved or the file is missing.
    """
    resolved = path or os.environ.get(PATCH_COORDS_ENV_VAR)
    if not resolved:
        raise PathResolutionError(
            "No patch-coordinates file configured. This is the .npy array of "
            "tile centres that defines the sample index.\n"
            + _describe_sources(PATCH_COORDS_ENV_VAR, "patch_coords_path")
        )
    if not os.path.isfile(resolved):
        raise PathResolutionError(
            f"Patch-coordinates file does not exist: {resolved!r}\n"
            + _describe_sources(PATCH_COORDS_ENV_VAR, "patch_coords_path")
        )
    return resolved


def resolve_bundle_dir(path: Optional[str] = None) -> str:
    """Resolve the SDA starter bundle (weights, example patches, OSSE masks).

    The bundle payload is git-ignored and distributed separately, so a fresh
    clone will not have it until the user downloads it. Falls back to
    ``<repo>/sda_starter_bundle`` when that exists.

    Args:
        path: Explicit override, usually set at the top of a notebook.

    Raises:
        PathResolutionError: If nothing resolved, with download guidance.
    """
    repo_default = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "sda_starter_bundle")
    )
    resolved = _first_existing(
        [path, os.environ.get(BUNDLE_DIR_ENV_VAR), repo_default]
    )
    if resolved is None:
        raise PathResolutionError(
            "Could not locate the SDA starter bundle (model weights, example "
            "patches, OSSE masks).\n"
            "It is ~320 MB and distributed separately from the git repo — see "
            "sda_starter_bundle/README.md for the download link, then:\n"
            + _describe_sources(BUNDLE_DIR_ENV_VAR, "BUNDLE (in the notebook)")
        )
    return resolved
