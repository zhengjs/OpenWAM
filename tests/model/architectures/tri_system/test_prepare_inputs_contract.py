"""``TriSystemJointSelfAttnArchitecture.prepare_inputs`` contract-batch branch.

The trainer feeds ``ModelInputBatch`` (contract collation); the override must
produce ``vlm_inputs`` from the batch's raw prompts + first canvas frame — the
same source the wan tensor bridge slices ref_images from. The WAM tensor
bridge (``_prepare_model_batch``) is stubbed at the video backbone's tensor
entry; only the vlm-conditioning wiring is under test here.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openwam.contracts.data_contract import ModelInputBatch
from openwam.model.architectures.tri_system.joint_self_attn import (
    TriSystemJointSelfAttnArchitecture,
)

H, W = 8, 8


class _StubVideoBackbone:
    def preprocess_input_for_train_from_batch(self, **kwargs):
        assert kwargs["has_first_frame"] is True
        return {"input_latents": torch.zeros(1)}


class _StubVLM:
    def __init__(self):
        self.calls = []

    def prepare_vlm_inputs(self, prompts, images):
        self.calls.append((list(prompts), [list(imgs) for imgs in images]))
        return {"prompts": list(prompts)}


class _StubTriArch(TriSystemJointSelfAttnArchitecture):
    def __init__(self):
        super().__init__(None)
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        self._use_gradient_checkpointing = False
        self._use_gradient_checkpointing_offload = False
        self._max_timestep_boundary = 1.0
        self._min_timestep_boundary = 0.0
        self.video_backbone = _StubVideoBackbone()
        self.vlm_backbone = _StubVLM()


def _batch(b: int = 2, t: int = 2) -> ModelInputBatch:
    return ModelInputBatch(
        pixel_values=torch.rand(b, t, 3, H, W),
        prompt=[f"instruction {i}" for i in range(b)],
        gt_trajectory_norm=torch.zeros(b, 2, 4),
    )


def test_contract_batch_builds_vlm_inputs_from_prompt_and_first_frame():
    arch = _StubTriArch()
    batch = _batch()
    inputs = arch.prepare_inputs(batch)

    prompts, images = arch.vlm_backbone.calls[0]
    assert prompts == ["instruction 0", "instruction 1"]
    # First canvas frame, one PIL image per sample, at the canvas resolution.
    assert len(images) == 2 and len(images[0]) == 1
    assert images[0][0].size == (W, H)  # PIL size is (W, H)
    # Byte-exact: the bridged image is the u8 recovery of the first frame.
    expected = (batch.pixel_values[0, 0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    assert np.array_equal(np.asarray(images[0][0]), expected)
    assert inputs["vlm_inputs"]["prompts"] == prompts


def test_contract_batch_fails_fast_on_tokenized_or_packed():
    arch = _StubTriArch()
    tokenized = ModelInputBatch(
        pixel_values=torch.rand(1, 1, 3, H, W),
        input_ids=torch.zeros(1, 4, dtype=torch.long),
    )
    with pytest.raises(NotImplementedError, match="raw prompts"):
        arch.prepare_inputs(tokenized)

    packed = ModelInputBatch(
        pixel_values=torch.zeros(4, 12),
        image_grid_thw=torch.zeros(1, 3),
        prompt=["a"],
    )
    with pytest.raises(NotImplementedError, match="raw prompts"):
        arch.prepare_inputs(packed)
