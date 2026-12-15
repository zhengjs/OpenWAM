"""Concrete dataset implementations (``xxx_dataset.py`` — one file per data
source) plus the shared ``BaseDataset`` root.

The registry (``registry.py`` in this package) lazily imports from this
package; cross-file references go through
``from openwam.dataloader.dataset.base_dataset import BaseDataset``.
Shared reader scaffolding (LeRobot v3) lives in ``dataloader/utils/``.
"""

from openwam.dataloader.dataset.base_dataset import BaseDataset
from openwam.dataloader.dataset.registry import build_dataset

__all__ = [
    "BaseDataset",
    "build_dataset",
]
