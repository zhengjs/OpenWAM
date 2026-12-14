"""P4 navigation text processor: runtime instruction fold + constant navi image."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.preprocessors.navigation_text_processor import (
    EMPTY_IMAGE_STR,
    FALLBACK_NAV_TEXT,
    NavigationTextProcessor,
)

T0 = 1_000_000_000


def _clip(tmp_path, rows):
    """Topics-only clip dir with a ``navigation.parquet`` (no video needed)."""
    clip = tmp_path / "clipA"
    (clip / "topics").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        "timestamp_ns": [r[0] for r in rows],
        "instruction": [r[1] for r in rows],
        "cot_text": [r[2] for r in rows],
    }), clip / "topics" / "navigation.parquet")
    return str(clip)


def _data(clip, anchor_ns, instruction="", cot=None):
    return {
        DatasetKey.SAMPLE_ID: "s0",
        DatasetKey.CLIP_URI: clip,
        DatasetKey.ANCHOR_TIMESTAMP_US: int(anchor_ns) // 1000,
        DatasetKey.NAV_INSTRUCTION: instruction,
        DatasetKey.COT_TEXT: cot,
    }


def test_runtime_fold_overrides_index_column(tmp_path):
    clip = _clip(tmp_path, [(T0, "go straight", ""), (T0 + 5_000_000_000, "merge onto the highway", "check mirrors")])
    proc = NavigationTextProcessor()
    out = proc.process(_data(clip, T0 + 6_000_000_000, instruction="stale index text"))

    assert out[DatasetKey.NAV_INSTRUCTION] == "merge onto the highway"
    assert out[DatasetKey.COT_TEXT] == "check mirrors"
    assert out[DatasetKey.NAV_TEXT_STR] == "Navigation instructions: merge onto the highway."


def test_fallback_when_no_instruction_in_force(tmp_path):
    clip = _clip(tmp_path, [(T0 + 5_000_000_000, "go straight", "")])
    out = NavigationTextProcessor().process(_data(clip, T0))
    assert out[DatasetKey.NAV_TEXT_STR] == FALLBACK_NAV_TEXT


def test_instruction_already_a_navigation_sentence_passes_through(tmp_path):
    clip = _clip(tmp_path, [(T0, "Navigation instructions: keep left.", "")])
    out = NavigationTextProcessor().process(_data(clip, T0))
    assert out[DatasetKey.NAV_TEXT_STR] == "Navigation instructions: keep left."


def test_missing_topic_falls_back_to_index_column(tmp_path):
    clip = tmp_path / "clipA"
    (clip / "topics").mkdir(parents=True)
    out = NavigationTextProcessor().process(_data(str(clip), T0, instruction="turn right"))
    assert out[DatasetKey.NAV_TEXT_STR] == "Navigation instructions: turn right."


def test_prefer_runtime_topic_false_keeps_index_column(tmp_path):
    clip = _clip(tmp_path, [(T0, "runtime text", "")])
    proc = NavigationTextProcessor(prefer_runtime_topic=False)
    out = proc.process(_data(clip, T0, instruction="index text"))
    assert out[DatasetKey.NAV_TEXT_STR] == "Navigation instructions: index text."


def test_navi_image_is_shape_constant_placeholder(tmp_path):
    clip = _clip(tmp_path, [(T0, "go straight", "")])
    proc = NavigationTextProcessor(navi_image_size=[32, 64])
    out = proc.process(_data(clip, T0))
    image = out[DatasetKey.NAVI_IMAGE]
    assert image.shape == (1, 32, 64, 3) and image.dtype == np.uint8
    assert out[DatasetKey.NAVI_IMG_STR] == EMPTY_IMAGE_STR


def test_navi_image_dropout_only_in_training(tmp_path):
    clip = _clip(tmp_path, [(T0, "go straight", "")])
    proc = NavigationTextProcessor(navi_image_dropout_ratio=1.0)

    proc.training = True
    assert proc.process(_data(clip, T0))[DatasetKey.NAVI_IMG_STR] == ""
    # the placeholder tensor stays so batches remain stackable
    assert proc.process(_data(clip, T0))[DatasetKey.NAVI_IMAGE].shape == (1, 128, 256, 3)

    proc.training = False
    assert proc.process(_data(clip, T0))[DatasetKey.NAVI_IMG_STR] == EMPTY_IMAGE_STR


def test_use_navi_image_false(tmp_path):
    clip = _clip(tmp_path, [(T0, "go straight", "")])
    out = NavigationTextProcessor(use_navi_image=False).process(_data(clip, T0))
    assert out[DatasetKey.NAVI_IMAGE] is None
    assert out[DatasetKey.NAVI_IMG_STR] == ""


def test_requires_clip_and_anchor():
    with pytest.raises(ValueError, match="requires clip_uri"):
        NavigationTextProcessor().process({DatasetKey.CLIP_URI: "", DatasetKey.ANCHOR_TIMESTAMP_US: None})


def test_invalid_image_size():
    with pytest.raises(ValueError, match="navi_image_size"):
        NavigationTextProcessor(navi_image_size=[1, 2, 3])
