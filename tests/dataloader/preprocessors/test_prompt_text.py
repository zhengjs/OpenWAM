"""P10 prompt text processor: placeholder back-fill + optional tokenization."""

import numpy as np
import torch

from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.preprocessors.prompt_text_processor import PromptTextProcessor

TEMPLATE = (
    "<lane_change> <navi_img_str> V_x = <v_x> V_y = <v_y> <v2_navigation_speed_limit> "
    "acc <local_trajectory_axxys> points <v2_navigation> stubs <v2_stubs> <clean_v2_path> "
    "<red_traffic_light> <traj_start><traj_end>"
)


def _data(**extra):
    data = {
        DatasetKey.PROMPT_TEMPLATE: TEMPLATE,
        DatasetKey.LANE_CHANGE_STR: "Lane change instructions: move left.\n",
        DatasetKey.NAVI_IMG_STR: "<EMPTY_IMAGE_START><NAVI_IMG><EMPTY_IMAGE_END>",
        DatasetKey.LOCAL_TRAJECTORY_WJD: np.array([[2.0]], dtype=np.float32),
        DatasetKey.LOCAL_TRAJECTORY_YAW: np.array([[0.0]], dtype=np.float32),
        DatasetKey.LOCAL_TRAJECTORY_ALON: np.array([[1.0]], dtype=np.float32),
        DatasetKey.SPEED_LIMIT_STR: "The speed limit on this road is currently 10.00 m/s.",
        DatasetKey.V2_NAVIGATION: np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        DatasetKey.V2_NAVIGATION_MASK: np.array([False, False]),
        DatasetKey.V2_STUBS: np.array([[10.0, 0.0, 1.0, 20.0, 30.0]], dtype=np.float32),
        DatasetKey.V2_STUBS_MASK: np.array([False]),
        DatasetKey.NAV_TEXT_STR: "Navigation instructions: go straight.",
    }
    data.update(extra)
    return data


class _StubTokenizer:
    """Minimal HF-style tokenizer: whitespace tokens -> ids."""

    def __call__(self, text):
        tokens = text.split()
        return {DatasetKey.INPUT_IDS: [len(t) for t in tokens]}


def test_back_fill_replaces_every_placeholder():
    prompt = PromptTextProcessor().process(_data())[DatasetKey.PROMPT]
    assert "Lane change instructions: move left." in prompt
    assert "<EMPTY_IMAGE_START>" in prompt
    assert "V_x = 2.00" in prompt and "V_y = 0.00" in prompt
    assert "The speed limit on this road is currently 10.00 m/s." in prompt
    assert "acc [1.00, 0.00]" in prompt
    assert "points [[1.00, 2.00], [3.00, 4.00]]" in prompt
    # stubs render as [offset, cos(turn), sin(turn), x, y]
    assert "stubs [[10.00, 1.00, 0.00, 20.00, 30.00]]" in prompt
    assert "Navigation instructions: go straight." in prompt
    assert "<red_traffic_light>" not in prompt  # unconfigured conditional slot is emptied
    assert "<traj_start><traj_end>" in prompt  # model-side markers stay
    assert "<v_x>" not in prompt and "<clean_v2_path>" not in prompt


def test_masked_slots_render_empty_lists():
    data = _data(**{
        DatasetKey.V2_NAVIGATION_MASK: np.array([True, True]),
        DatasetKey.V2_STUBS_MASK: np.array([True]),
    })
    prompt = PromptTextProcessor().process(data)[DatasetKey.PROMPT]
    assert "points []" in prompt and "stubs []" in prompt


def test_mask_navigation_empties_navigation_placeholders():
    data = _data(**{DatasetKey.MASK_NAVIGATION: np.array([True])})
    prompt = PromptTextProcessor().process(data)[DatasetKey.PROMPT]
    assert "Navigation instructions: go straight." not in prompt
    assert "<EMPTY_IMAGE_START>" not in prompt
    assert "points []" in prompt
    assert "V_x = 2.00" in prompt  # ego status is not navigation


def test_conditional_texts_override():
    proc = PromptTextProcessor(conditional_texts={"<red_traffic_light>": "Red light ahead."})
    assert "Red light ahead." in proc.process(_data())[DatasetKey.PROMPT]


def test_speed_yaw_projection_uses_ego_axes():
    data = _data(**{
        DatasetKey.LOCAL_TRAJECTORY_WJD: np.array([[2.0]], dtype=np.float32),
        DatasetKey.LOCAL_TRAJECTORY_YAW: np.array([[np.pi / 2]], dtype=np.float32),
    })
    prompt = PromptTextProcessor().process(data)[DatasetKey.PROMPT]
    assert "V_x = 0.00" in prompt and "V_y = 2.00" in prompt


def test_falls_back_to_ego_current_state():
    data = _data()
    data.pop(DatasetKey.LOCAL_TRAJECTORY_WJD)
    data.pop(DatasetKey.LOCAL_TRAJECTORY_YAW)
    data[DatasetKey.EGO_CURRENT_STATE] = np.array([0.0, 0.0, 0.0, 5.0, 0.0, 0.0], dtype=np.float32)
    assert "V_x = 5.00" in PromptTextProcessor().process(data)[DatasetKey.PROMPT]


def test_fill_trajectory_replaces_markers():
    data = _data(**{DatasetKey.FUTURE_TRAJECTORY: np.array([[1.0, 2.0]], dtype=np.float32)})
    prompt = PromptTextProcessor(fill_trajectory=True).process(data)[DatasetKey.PROMPT]
    assert "[[1.00, 2.00]]" in prompt
    assert "<traj_start>" not in prompt


def test_token_path_supervises_cot_only():
    data = _data(**{DatasetKey.COT_TEXT: "check mirrors"})
    out = PromptTextProcessor(tokenizer=_StubTokenizer()).process(data)

    assert out[DatasetKey.PROMPT] is None
    ids = out[DatasetKey.INPUT_IDS]
    assert ids.dtype == torch.long
    assert torch.equal(out[DatasetKey.ATTENTION_MASK], torch.ones_like(ids))
    labels = out[DatasetKey.VLM_LABELS]
    # the supervised span is exactly the appended CoT: count the filled prompt tokens
    filled = PromptTextProcessor().process(_data())[DatasetKey.PROMPT]
    prompt_len = len(_StubTokenizer()(filled)[DatasetKey.INPUT_IDS])
    assert (labels[:prompt_len] == -100).all()
    assert (labels[prompt_len:] != -100).all()
    assert len(ids) == prompt_len + 2  # " check" + " mirrors"


def test_token_path_without_cot_supervises_everything():
    out = PromptTextProcessor(tokenizer=_StubTokenizer()).process(_data())
    assert torch.equal(out[DatasetKey.VLM_LABELS], out[DatasetKey.INPUT_IDS])


def test_max_length_truncates_ids_and_labels():
    data = _data(**{DatasetKey.COT_TEXT: "check mirrors"})
    out = PromptTextProcessor(tokenizer=_StubTokenizer(), max_length=5).process(data)
    assert out[DatasetKey.INPUT_IDS].shape == (5,)
    assert out[DatasetKey.VLM_LABELS].shape == (5,)
