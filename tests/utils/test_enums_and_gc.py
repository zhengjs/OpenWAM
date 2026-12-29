"""Tests for ConfigEnum, GradientCheckpointingMode, and unified _FORWARD_BY_MODE."""

import pytest
import torch
import torch.nn as nn

from openwam.model.utils.gradient_checkpoint import _FORWARD_BY_MODE, gradient_checkpoint_forward
from openwam.utils.enums import ConfigEnum, GradientCheckpointingMode


def test_config_enum_from_value_and_error():
    class _SampleEnum(ConfigEnum):
        A = "a"
        B = "b"

    assert _SampleEnum.from_value("a") is _SampleEnum.A
    assert _SampleEnum.from_value(_SampleEnum.B) is _SampleEnum.B
    with pytest.raises(ValueError, match="Invalid _SampleEnum"):
        _SampleEnum.from_value("bad")


def test_gradient_checkpointing_mode_parsing_and_flags():
    assert GradientCheckpointingMode.from_value(None) is GradientCheckpointingMode.NONE
    assert GradientCheckpointingMode.from_value("recompute") is GradientCheckpointingMode.RECOMPUTE
    assert GradientCheckpointingMode.from_value("offload") is GradientCheckpointingMode.OFFLOAD
    assert GradientCheckpointingMode.NONE.is_enabled is False
    assert GradientCheckpointingMode.RECOMPUTE.is_enabled is True
    assert GradientCheckpointingMode.RECOMPUTE.is_offload is False
    assert GradientCheckpointingMode.OFFLOAD.is_enabled is True
    assert GradientCheckpointingMode.OFFLOAD.is_offload is True


@pytest.mark.parametrize("mode", list(GradientCheckpointingMode))
def test_forward_by_mode_runs_backward(mode):
    layer = nn.Linear(4, 4)
    x = torch.randn(2, 4, requires_grad=True)
    assert set(_FORWARD_BY_MODE.keys()) == set(GradientCheckpointingMode)

    out = gradient_checkpoint_forward(layer, mode, x)
    out.sum().backward()
    assert x.grad is not None and layer.weight.grad is not None
