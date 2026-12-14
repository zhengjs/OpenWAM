"""VLAPromptTokenizeProcessor (spec_data_zh.md §5): token path + CoT masking."""

import pytest

from openwam.contracts.config_schema import PreprocessorChainConfig, ProcessorSpec
from openwam.dataloader.preprocessors import PreProcessorPipeline
from openwam.dataloader.preprocessors.constant import DatasetKey


class StubTokenizer:
    """Whitespace tokenizer: stable ids per word."""

    def __call__(self, text):
        return {DatasetKey.INPUT_IDS: [abs(hash(w)) % 1000 for w in text.split()]}


def make_data(nav="turn left", cot=None, ego=None):
    data = {DatasetKey.SOURCE_NAME: "d", "nav_instruction": nav}
    if cot is not None:
        data[DatasetKey.COT_TEXT] = cot
    if ego is not None:
        data[DatasetKey.EGO_STATE_TENSOR] = ego
    return data


def build(**kwargs):
    return PreProcessorPipeline.from_config(PreprocessorChainConfig(
        chain=[ProcessorSpec(name="VLAPromptTokenizeProcessor", kwargs={"tokenizer": StubTokenizer(), **kwargs})]))


def test_prompt_tokens_masked_when_cot_present():
    out = build(camera_tokens="<CAM><CAM>").process(make_data(nav="turn left", cot="slow then turn"))
    n_prompt = len(StubTokenizer()("<CAM><CAM> turn left")[DatasetKey.INPUT_IDS])
    assert (out[DatasetKey.VLM_LABELS][:n_prompt] == -100).all()   # prompt suppressed
    assert (out[DatasetKey.VLM_LABELS][n_prompt:] != -100).all()   # CoT supervised
    assert out[DatasetKey.PROMPT] is None and out[DatasetKey.INPUT_IDS] is not None
    assert (out[DatasetKey.ATTENTION_MASK] == 1).all()


def test_full_supervision_without_cot():
    out = build().process(make_data(nav="go straight"))
    assert (out[DatasetKey.VLM_LABELS] != -100).all()


def test_camera_tokens_alone_still_emit_stream():
    out = build(camera_tokens="<CAM>").process(make_data(nav=""))
    assert out[DatasetKey.INPUT_IDS] is not None


def test_no_language_passthrough():
    out = build().process(make_data(nav=""))
    assert "input_ids" not in out and "vlm_labels" not in out


def test_state2str_requires_callable():
    with pytest.raises(ValueError, match="state2str_fn"):
        build(use_state2str=True).process(make_data(nav="go", ego=None))


def test_tokenizer_none_builds_raw_prompt():
    """tokenizer=None (WAM path): the assembled prompt string lands in the
    dict for model-side text encode instead of crashing."""
    out = PreProcessorPipeline.from_config(PreprocessorChainConfig(
        chain=[ProcessorSpec(name="VLAPromptTokenizeProcessor", kwargs={"tokenizer": None})])
    ).process(make_data(nav="go straight"))
    assert out[DatasetKey.PROMPT] == "go straight"
    assert "input_ids" not in out
