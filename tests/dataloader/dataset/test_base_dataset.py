"""Tests for dataset interface consistency across RoboTwin dataset adapters."""


def test_dataset_base_class_interface():
    """Verify BaseDataset's minimal abstract contract.

    Per Plan A, BaseDataset only requires __getitem__ and __len__.
    Per-source metadata like action_dim or normalization_stats is
    discovered by consumers (MixtureDataset, trainer) via duck-typed
    getattr, not enforced on the base.
    """
    import inspect

    from openwam.dataloader.dataset import BaseDataset

    abstracts = {
        name for name, method in inspect.getmembers(BaseDataset) if getattr(method, "__isabstractmethod__", False)
    }
    assert abstracts == {"__getitem__", "__len__"}


def test_all_datasets_inherit_base():
    """All concrete datasets must inherit from BaseDataset."""
    from openwam.dataloader.dataset import BaseDataset
    from openwam.dataloader.dataset.robot.robotwin_dataset import (
        MultiTaskRoboTwinDataset,
        RoboTwinDataset,
    )

    for cls in [RoboTwinDataset, MultiTaskRoboTwinDataset]:
        assert issubclass(cls, BaseDataset), f"{cls.__name__} missing BaseDataset"
