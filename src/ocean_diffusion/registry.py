# SPDX-License-Identifier: Apache-2.0
"""Pluggable dataset selection, so your data does not require a code edit.

``cfg.dataset`` picks which dataset the training scripts build. It accepts
either a registered short name or a dotted import path:

**Registered names** — the built-ins (see ``ocean_diffusion.datasets``)::

    python examples/train/train_ocean_diffusion.py dataset=dummy
    python examples/train/train_ocean_diffusion.py dataset=llc4320

**Your own dataset**, with no changes to this repo, via ``module:callable``::

    python examples/train/train_ocean_diffusion.py dataset=my_project.data:build

where ``my_project/data.py`` defines::

    def build(cfg, split):
        return MyTorchDataset(root=cfg.data_dir, split=split)

Or register it under a short name from your own code::

    from ocean_diffusion.registry import register_dataset

    @register_dataset("my_tiles")
    def build_my_tiles(cfg, split):
        return MyTorchDataset(root=cfg.data_dir, split=split)

Builders take ``(cfg, split)`` and return a ``torch.utils.data.Dataset`` whose
``__getitem__`` returns the sample dict the training loop expects: a ``target``
of shape ``(C, T, H*W)`` plus optional ``condition``, ``class_labels``,
``second_of_day``, ``day_of_year``, and ``time_offsets_hours`` entries. See
``examples/train/zarr_dataset_example.py`` for a complete worked example.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, List, Optional

__all__ = [
    "DatasetBuilder",
    "register_dataset",
    "available_datasets",
    "resolve_dataset_builder",
    "build_dataset",
    "UnknownDatasetError",
]

#: A dataset factory: ``(cfg, split) -> torch.utils.data.Dataset``.
DatasetBuilder = Callable[[Any, str], Any]

_REGISTRY: Dict[str, DatasetBuilder] = {}


class UnknownDatasetError(KeyError):
    """Raised when ``cfg.dataset`` names something we cannot resolve."""

    def __str__(self) -> str:  # KeyError repr adds quotes; we want the raw text
        return self.args[0] if self.args else ""


def register_dataset(
    name: str, builder: Optional[DatasetBuilder] = None
) -> Any:
    """Register a dataset builder under ``name``.

    Usable as a decorator (``@register_dataset("foo")``) or called directly
    (``register_dataset("foo", build_foo)``).

    Args:
        name: Short name to expose via ``cfg.dataset``.
        builder: The factory. Omit when using decorator form.

    Returns:
        The builder (decorator form) or ``None``.

    Raises:
        ValueError: If ``name`` is already registered to a different builder.
    """

    def _register(fn: DatasetBuilder) -> DatasetBuilder:
        existing = _REGISTRY.get(name)
        if existing is not None and existing is not fn:
            raise ValueError(
                f"Dataset name {name!r} is already registered to "
                f"{existing!r}. Pick a different name, or import the module "
                "that registers it only once."
            )
        _REGISTRY[name] = fn
        return fn

    if builder is not None:
        _register(builder)
        return None
    return _register


def available_datasets() -> List[str]:
    """Return the sorted list of registered dataset names."""
    _ensure_builtins_registered()
    return sorted(_REGISTRY)


def _ensure_builtins_registered() -> None:
    """Import the module that registers the built-in datasets.

    Kept lazy so ``registry`` itself stays import-cheap and free of a circular
    dependency on ``datasets`` (which imports torch).
    """
    if not _REGISTRY:
        importlib.import_module("ocean_diffusion.datasets")


def _load_dotted(spec: str) -> DatasetBuilder:
    """Import a ``module.path:callable`` spec and return the callable."""
    module_name, _, attr = spec.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise UnknownDatasetError(
            f"Could not import module {module_name!r} from dataset spec "
            f"{spec!r}: {e}\nIs it installed, or on PYTHONPATH?"
        ) from e
    try:
        builder = getattr(module, attr)
    except AttributeError as e:
        raise UnknownDatasetError(
            f"Module {module_name!r} has no attribute {attr!r} "
            f"(from dataset spec {spec!r})."
        ) from e
    if not callable(builder):
        raise UnknownDatasetError(
            f"{spec!r} resolved to {type(builder).__name__}, which is not "
            "callable. A dataset builder must be a function taking (cfg, split)."
        )
    return builder


def resolve_dataset_builder(spec: str) -> DatasetBuilder:
    """Resolve a ``cfg.dataset`` string to a builder callable.

    Args:
        spec: A registered short name, or a ``module.path:callable`` string.

    Raises:
        UnknownDatasetError: If the name is not registered and does not look
            like an importable dotted path.
    """
    _ensure_builtins_registered()

    if spec in _REGISTRY:
        return _REGISTRY[spec]

    if ":" in spec:
        return _load_dotted(spec)

    raise UnknownDatasetError(
        f"Unknown dataset {spec!r}.\n"
        f"Registered names: {', '.join(sorted(_REGISTRY)) or '(none)'}\n"
        "To use your own dataset, either pass a dotted path "
        "(dataset=my_project.data:build) or call "
        "ocean_diffusion.registry.register_dataset() from your code. "
        "See the ocean_diffusion.registry docstring."
    )


def build_dataset(cfg, split: str = "train"):
    """Build the dataset named by ``cfg.dataset``.

    Falls back to the legacy ``cfg.use_real_data`` boolean when ``cfg.dataset``
    is unset, so existing configs and checkpoints keep working.

    Args:
        cfg: Training config (OmegaConf or ``Config``).
        split: Passed through to the builder; built-ins use it only to vary
            the dummy dataset's RNG.
    """
    spec = str(getattr(cfg, "dataset", "") or "").strip()
    if not spec:
        # Legacy path: pre-`dataset` configs only had the boolean.
        spec = "llc4320" if getattr(cfg, "use_real_data", True) else "dummy"
    return resolve_dataset_builder(spec)(cfg, split)
