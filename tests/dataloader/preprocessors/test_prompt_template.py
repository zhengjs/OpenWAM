"""P9 prompt template processor: placeholder skeleton, shuffle, per-segment drop."""

import numpy as np

from openwam.dataloader.preprocessors import prompt_template_processor as pt
from openwam.utils.constant import DatasetKey
from openwam.dataloader.preprocessors.prompt_template_processor import (
    SUGGESTION_TEXT,
    SYSTEM_TEXT,
    PromptTemplateProcessor,
)


def _proc(**kwargs):
    kwargs.setdefault("num_past_frames", 4)
    kwargs.setdefault("suggestion_drop_rate", 1.0)
    return PromptTemplateProcessor(**kwargs)


def _data(**extra):
    data = {DatasetKey.IMAGE_TOKEN_LEN_BY_CAM: {"cam_front": 16, "cam_rear": 8}}
    data.update(extra)
    return data


def test_skeleton_contains_fixed_head_and_assistant():
    template = _proc(enable_random_shuffle=False).process(_data())[DatasetKey.PROMPT_TEMPLATE]
    assert template.startswith(SYSTEM_TEXT)
    assert "Please predict the future 6 seconds accelerations with intervals of 0.25 seconds." in template
    assert template.rstrip().endswith("<|im_start|>assistant\n<traj_start><traj_end>")


def test_camera_segment_uses_camera_placeholders():
    template = _proc(enable_random_shuffle=False).process(_data())[DatasetKey.PROMPT_TEMPLATE]
    assert "Your past 4 frame multi-view images" in template
    assert "<cam_front_start><|vision_start|><cam_front><|vision_end|><cam_front_end>" in template
    assert "<cam_rear_start><|vision_start|><cam_rear><|vision_end|><cam_rear_end>" in template
    assert template.index("<cam_front>") < template.index("<cam_rear>")
    assert "<cam_cam_front_start>" not in template  # no doubled prefix


def test_navigation_segment_placeholders_present():
    template = _proc(enable_random_shuffle=False).process(_data())[DatasetKey.PROMPT_TEMPLATE]
    for placeholder in ("<v2_navigation>", "<v2_stubs>", "<clean_v2_path>", "<navi_img_str>"):
        assert placeholder in template


def test_mask_navigation_drops_navigation_text_and_image():
    data = _data(**{DatasetKey.MASK_NAVIGATION: np.array([True])})
    template = _proc(enable_random_shuffle=False).process(data)[DatasetKey.PROMPT_TEMPLATE]
    assert "<clean_v2_path>" not in template
    assert "<navi_img_str>" not in template
    assert "<v_x>" in template  # ego status survives


def test_shuffle_only_in_training(monkeypatch):
    calls = []
    monkeypatch.setattr(pt.random, "shuffle", lambda seq: calls.append(list(seq)))

    proc = _proc(enable_random_shuffle=True)
    proc.training = True
    proc.process(_data())
    assert len(calls) == 1

    proc.training = False
    proc.process(_data())
    assert len(calls) == 1  # no shuffle outside training


def test_drop_rate_removes_segments_in_training_only():
    proc = _proc(enable_random_shuffle=False, drop_rate=1.0)

    proc.training = True
    dropped = proc.process(_data())[DatasetKey.PROMPT_TEMPLATE]
    assert "Your past 4 frame" not in dropped
    assert "<clean_v2_path>" not in dropped
    assert dropped.startswith(SYSTEM_TEXT)  # fixed head survives

    proc.training = False
    kept = proc.process(_data())[DatasetKey.PROMPT_TEMPLATE]
    assert "Your past 4 frame" in kept
    assert "<clean_v2_path>" in kept


def test_per_segment_drop_rate():
    proc = _proc(enable_random_shuffle=False, drop_rate=0.0, segment_drop_rates={"camera": 1.0})
    proc.training = True
    template = proc.process(_data())[DatasetKey.PROMPT_TEMPLATE]
    assert "Your past 4 frame" not in template
    assert "<clean_v2_path>" in template


def test_suggestion_segment():
    with_suggestion = _proc(enable_random_shuffle=False, suggestion_drop_rate=0.0)
    with_suggestion.training = True
    assert SUGGESTION_TEXT in with_suggestion.process(_data())[DatasetKey.PROMPT_TEMPLATE]

    without = _proc(enable_random_shuffle=False, suggestion_drop_rate=1.0)
    without.training = True
    assert SUGGESTION_TEXT not in without.process(_data())[DatasetKey.PROMPT_TEMPLATE]


def test_v2_stub_source_switch():
    exngp = _proc(enable_random_shuffle=False, clean_v2_source="EXNGP")
    assert "<v2_stubs>" not in exngp.process(_data())[DatasetKey.PROMPT_TEMPLATE]

    no_stub = _proc(enable_random_shuffle=False, use_v2_stub=False)
    assert "<v2_stubs>" not in no_stub.process(_data())[DatasetKey.PROMPT_TEMPLATE]

    no_path = _proc(enable_random_shuffle=False, use_v2_path=False)
    assert "<v2_navigation>" not in no_path.process(_data())[DatasetKey.PROMPT_TEMPLATE]


def test_current_acceleration_sentence():
    proc = _proc(enable_random_shuffle=False, use_current_acc=True)
    assert "<local_trajectory_axxys>" in proc.process(_data())[DatasetKey.PROMPT_TEMPLATE]


def test_no_image_representation_yields_empty_camera_segment():
    template = _proc(enable_random_shuffle=False).process({})[DatasetKey.PROMPT_TEMPLATE]
    assert "camera infos" not in template
    assert template.startswith(SYSTEM_TEXT)


def test_conditional_instructions_are_configurable():
    proc = _proc(enable_random_shuffle=False, conditional_instructions=["<lane_change>"])
    template = proc.process(_data())[DatasetKey.PROMPT_TEMPLATE]
    assert "<lane_change>" in template
    assert "<hard_brake>" not in template
