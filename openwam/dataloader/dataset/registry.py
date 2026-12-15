"""Dataset registry for config-driven dataset construction.

Replaces the if-else dispatch chains in ``training/runtime.py`` with a
decorator-based registry pattern (consistent with the architecture registry).

Registry keys ARE the class names: a dataset config reads ``type:
MultiTaskRoboTwinDataset`` in YAML, so config <-> class lookups need no
translation table and a key can never drift away from the class it builds.

Usage:
    # Register a dataset class (built-ins register under their own class name)
    @register_dataset("MyCustomDataset")
    class MyCustomDataset(LeRobotBaseDataset):
        ...

    # Build from config
    dataset = build_dataset(config, split="train")
"""

from typing import Dict, Type

from openwam.dataloader.dataset.base_dataset import BaseDataset
from openwam.dataloader.utils import get_cfg

DATASET_REGISTRY: Dict[str, Type[BaseDataset]] = {}


def register_dataset(name: str):
    """Decorator to register a dataset class by name.

    Built-ins register under their own class name (see ``_register_builtins``);
    the explicit key stays available for out-of-tree datasets.

    Args:
        name: Config-level ``type`` value, e.g. "MultiTaskRoboTwinDataset".
    """

    def wrapper(cls):
        DATASET_REGISTRY[name] = cls
        return cls

    return wrapper


def build_dataset(config, split: str = "train") -> BaseDataset:
    """Build a dataset from a config dict or DictConfig.

    Looks up the dataset class from ``DATASET_REGISTRY`` using ``config.type``
    (a class name) and dispatches to ``cls.from_config(config, split)``. Every
    registered class is required to implement ``from_config`` — there is no
    fallback generic-kwargs path.

    Args:
        config: Dict-like config with at least a ``type`` field.
        split: "train" or "val".

    Returns:
        Instantiated dataset.
    """
    dtype = get_cfg(config, "type")
    if dtype not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset type '{dtype}'. Registry keys are class names. "
            f"Available: {list(DATASET_REGISTRY.keys())}"
        )

    cls = DATASET_REGISTRY[dtype]
    if not hasattr(cls, "from_config"):
        raise TypeError(
            f"Registered dataset class {cls.__name__} (type={dtype!r}) lacks a "
            f"from_config classmethod. All registered datasets must implement it."
        )
    return cls.from_config(config, split=split)


def list_registered_datasets():
    """Return list of registered dataset class names."""
    return sorted(DATASET_REGISTRY.keys())


# ---- Auto-registration of built-in datasets ----
# This runs when the module is first imported.


def _register_builtins():
    """Register all built-in dataset classes."""
    from openwam.dataloader.dataset.mixture_dataset import MixtureDataset
    from openwam.dataloader.dataset.iter_mixture_dataset import IterMixtureDataset

    from openwam.dataloader.dataset.robot.agibotworld_dataset import MultiAgiBotWorldDataset
    from openwam.dataloader.dataset.robot.ebench_dataset import EBenchDataset
    from openwam.dataloader.dataset.robot.interndata_a1_dataset import InternDataA1Dataset
    from openwam.dataloader.dataset.robot.libero_dataset import LiberoDataset
    from openwam.dataloader.dataset.robot.oxe_droid_dataset import OxeDroidDataset
    from openwam.dataloader.dataset.robot.robocasa365_dataset import MultiTaskRoboCasa365Dataset
    from openwam.dataloader.dataset.robot.robocasa_gr1_dataset import MultiRoboCasaGR1Dataset
    from openwam.dataloader.dataset.robot.robocoin_dataset import MultiRobotCOINDataset
    from openwam.dataloader.dataset.robot.robodojo_dataset import MultiTaskRoboDojoDataset
    from openwam.dataloader.dataset.robot.robotwin_dataset import MultiTaskRoboTwinDataset
    from openwam.dataloader.dataset.robot.vlabench_dataset import VLABenchDataset

    from openwam.dataloader.dataset.driving.autodriving_dataset import AutoDrivingDataset
    from openwam.dataloader.dataset.driving.dummy_dataset import DummyDrivingDataset

    # Keyed by class name, so the registry and the ``type:`` fields read the same.
    # ``InternDataA1Dataset`` is the SINGLE-bucket class on purpose: its
    # from_config returns either one bucket or a MultiInternDataA1Dataset
    # depending on whether dataset_dir points at a bucket or at the dataset root.
    # Track B (driving) modules import lance lazily inside the module, so
    # registering them stays safe on robot-only hosts.
    for cls in (
        MixtureDataset,
        IterMixtureDataset,
        MultiAgiBotWorldDataset,
        EBenchDataset,
        InternDataA1Dataset,
        LiberoDataset,
        OxeDroidDataset,
        MultiTaskRoboCasa365Dataset,
        MultiRoboCasaGR1Dataset,
        MultiRobotCOINDataset,
        MultiTaskRoboDojoDataset,
        MultiTaskRoboTwinDataset,
        VLABenchDataset,
        AutoDrivingDataset,
        DummyDrivingDataset,
    ):
        register_dataset(cls.__name__)(cls)


_register_builtins()
