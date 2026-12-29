"""Shared enum definitions used across configuration, model, and training layers."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional, Type, TypeVar

_E = TypeVar("_E", bound="ConfigEnum")


class ConfigEnum(str, Enum):
    """Base class for string-backed config/state enums.

    Centralizes boundary parsing (config string / None / enum instance -> enum
    member) and error reporting so callers never scatter string matching.
    """

    @classmethod
    def default_value(cls: Type[_E]) -> Optional[_E]:
        """Optional fallback member when config value is ``None``."""
        return None

    @classmethod
    def from_value(cls: Type[_E], value: Any) -> _E:
        """Convert a raw config/API value into a member of ``cls``."""
        if isinstance(value, cls):
            return value
        if value is None:
            default = cls.default_value()
            if default is not None:
                return default
        try:
            return cls(value)
        except ValueError as exc:
            valid = ", ".join(m.value for m in cls)
            raise ValueError(f"Invalid {cls.__name__} {value!r}; expected one of: {valid}") from exc


class GradientCheckpointingMode(ConfigEnum):
    """Activation gradient-checkpointing mode for transformer and DiT blocks.

    Controls the memory-vs-compute tradeoff during forward and backward passes:

    - ``NONE`` (``"none"``):
      关闭梯度检查点。前向保留全部层内中间激活在 GPU 显存中，反向无需重算，速度最快但峰值显存最高。
    - ``RECOMPUTE`` (``"recompute"``):
      GPU 内重计算（``use_reentrant=False``）。前向丢弃层内中间激活、反向时重算，分段边界输入张量仍保留在 GPU 显存中；显著降低显存且无 CPU 拷贝开销。
    - ``OFFLOAD`` (``"offload"``):
      重计算 + CPU 卸载（``save_on_cpu``）。在 ``RECOMPUTE`` 基础上，将分段边界保留的输入激活也卸载到主机 CPU 内存，反向时再拷回 GPU 重算；显存最省，但有 CPU↔GPU 搬运开销。
    """

    NONE = "none"
    RECOMPUTE = "recompute"
    OFFLOAD = "offload"

    @classmethod
    def default_value(cls) -> "GradientCheckpointingMode":
        return cls.NONE

    @property
    def is_enabled(self) -> bool:
        """Whether activation recomputation is active (``RECOMPUTE`` or ``OFFLOAD``)."""
        return self is not GradientCheckpointingMode.NONE

    @property
    def is_offload(self) -> bool:
        """Whether segment boundary activations are offloaded to CPU."""
        return self is GradientCheckpointingMode.OFFLOAD


__all__ = ["ConfigEnum", "GradientCheckpointingMode"]
