"""Dataset registry for config-driven dataset construction.

Replaces the if-else dispatch chains in ``training/runtime.py`` with a
decorator-based registry pattern (consistent with the architecture registry).

Usage:
    # Register a dataset class
    @register_dataset("droid")
    class DROIDDataset(LeRobotBaseDataset):
        ...

    # Build from config
    dataset = build_dataset(config, split="train")
"""

from typing import Dict, Type

from openwam.dataloader.dataset import BaseDataset
from openwam.dataloader.utils import get_cfg

DATASET_REGISTRY: Dict[str, Type[BaseDataset]] = {}


def register_dataset(name: str):
    """Decorator to register a dataset class by name.

    Args:
        name: Config-level type name (e.g., "oxe_droid", "robocoin").
    """

    def wrapper(cls):
        DATASET_REGISTRY[name] = cls
        return cls

    return wrapper


def build_dataset(config, split: str = "train") -> BaseDataset:
    """Build a dataset from a config dict or DictConfig.

    Looks up the dataset class from ``DATASET_REGISTRY`` using ``config.type``
    and dispatches to ``cls.from_config(config, split)``. Every registered
    class is required to implement ``from_config`` — there is no fallback
    generic-kwargs path.

    Args:
        config: Dict-like config with at least a ``type`` field.
        split: "train" or "val".

    Returns:
        Instantiated dataset.
    """
    dtype = get_cfg(config, "type")
    if dtype not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset type '{dtype}'. Available: {list(DATASET_REGISTRY.keys())}")

    cls = DATASET_REGISTRY[dtype]
    if not hasattr(cls, "from_config"):
        raise TypeError(
            f"Registered dataset class {cls.__name__} (type={dtype!r}) lacks a "
            f"from_config classmethod. All registered datasets must implement it."
        )
    return cls.from_config(config, split=split)


def list_registered_datasets():
    """Return list of registered dataset type names."""
    return sorted(DATASET_REGISTRY.keys())


# ---- Auto-registration of built-in datasets ----
# This runs when the module is first imported.


def _register_builtins():
    """Register all built-in dataset classes."""
    from openwam.dataloader.dataset.mixture_dataset import MixtureDataset
    from openwam.dataloader.dataset.iter_mixture_dataset import IterMixtureDataset
    register_dataset("mixture")(MixtureDataset)
    register_dataset("iter_mixture")(IterMixtureDataset)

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

    register_dataset("robotwin")(MultiTaskRoboTwinDataset)
    register_dataset("robodojo")(MultiTaskRoboDojoDataset)
    register_dataset("agibotworld")(MultiAgiBotWorldDataset)
    register_dataset("robocasa_gr1")(MultiRoboCasaGR1Dataset)
    register_dataset("robocoin")(MultiRobotCOINDataset)
    register_dataset("ebench")(EBenchDataset)
    register_dataset("libero")(LiberoDataset)
    register_dataset("oxe_droid")(OxeDroidDataset)
    register_dataset("robocasa365")(MultiTaskRoboCasa365Dataset)
    # Registered on the SINGLE-bucket class: its from_config returns either one
    # bucket or a MultiInternDataA1Dataset depending on whether dataset_dir
    # points at a bucket or at the dataset root.
    register_dataset("interndata_a1")(InternDataA1Dataset)
    register_dataset("vlabench")(VLABenchDataset)

    from openwam.dataloader.dataset.driving.autodriving_dataset import AutoDrivingDataset
    from openwam.dataloader.dataset.driving.dummy_dataset import DummyDrivingDataset
    # Track B (driving): lazy lance import inside the module keeps this
    # registration safe on robot-only hosts.
    register_dataset("lance_clip")(AutoDrivingDataset)
    # Track B debug twin: synthetic storage, in-memory index (no lance).
    register_dataset("dummy_clip")(DummyDrivingDataset)


_register_builtins()
