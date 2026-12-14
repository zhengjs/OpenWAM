"""Preprocessor pipeline + registry (spec_data_zh.md §5 infrastructure).

Chain contract: processors run on a plain dict; REQUIRED/PRODUCED key
declarations are validated at construction (a broken chain fails there, not
as a silent None three stages later); consumed keys are popped.
"""

import pytest

from openwam.contracts.config_schema import PreprocessorChainConfig, ProcessorSpec
from openwam.dataloader.preprocessors import (
    PREPROCESSOR_REGISTRY,
    BasePreprocessor,
    PreProcessorPipeline,
    build_preprocessor_chain,
    list_registered_preprocessors,
)
from openwam.dataloader.preprocessors.constant import DatasetKey


def test_registry_has_all_builtins():
    assert set(list_registered_preprocessors()) == {
        "EgoStateProcessor", "ImagePreprocessProcessor", "LaneChangeProcessor",
        "VideoDecodeProcessor", "MultiViewImageProcessor", "NavigationGeometryProcessor",
        "NavigationTextProcessor", "PromptTemplateProcessor", "PromptTextProcessor",
        "StaticElemProcessor", "TopicSyncProcessor", "TrajectoryProcessor",
        "VLAPromptTokenizeProcessor", "VisionGridProcessor",
    }


def test_chain_executes_in_config_order(stats_path):
    """Ordering IS the contract — processors run in PreprocessorChainConfig order."""
    p = PreProcessorPipeline.from_config(PreprocessorChainConfig(chain=[
        ProcessorSpec(name="EgoStateProcessor", kwargs={"stats_path": stats_path()}),
        ProcessorSpec(name="MultiViewImageProcessor", kwargs={"mode": "standard_tensor"}),
    ]))
    assert [type(x).__name__ for x in p.preprocessors] == ["EgoStateProcessor", "MultiViewImageProcessor"]
    assert len(p) == 2


def test_training_filter_drops_training_only(stats_path):
    chain = PreprocessorChainConfig(chain=[
        ProcessorSpec(name="VideoDecodeProcessor"),
        ProcessorSpec(name="TopicSyncProcessor", kwargs={"t_hist": 1}),
        ProcessorSpec(name="EgoStateProcessor", kwargs={"stats_path": stats_path()}),
    ])
    train_chain = build_preprocessor_chain(chain, training=True)
    infer_chain = build_preprocessor_chain(chain, training=False)
    assert len(train_chain) == 3
    assert [type(x).__name__ for x in infer_chain] == ["EgoStateProcessor"]
    # registry classes carry the flag
    assert all(proc.is_training_only for proc in train_chain if type(proc).__name__ != "EgoStateProcessor")


def test_unknown_processor_fails_fast():
    with pytest.raises(ValueError, match="Unknown preprocessor 'nope'"):
        build_preprocessor_chain(PreprocessorChainConfig(chain=[ProcessorSpec(name="nope")]))


def test_direct_call_delegates_to_process(stats_path):
    proc = PREPROCESSOR_REGISTRY["EgoStateProcessor"](stats_path=stats_path())
    data = {DatasetKey.RAW_EGO_HISTORY: [[0.0, 0.5, 1.0, 0.25], [1.0, 1.0, 1.0, 1.0]]}
    out = proc(data)  # __call__ path
    assert out[DatasetKey.EGO_STATE_TENSOR].shape == (2, 4)
    assert "raw_ego_history" not in out  # consumed keys are popped


def test_chain_validates_required_keys_at_construction():
    """A processor whose declared inputs no upstream stage produces must fail
    at pipeline construction — never as a silent None mid-chain."""
    class _NeedsGhost(BasePreprocessor):
        REQUIRED_KEYS = ("ghost_key",)

        def process(self, data):
            return data

    with pytest.raises(ValueError, match=r"requires key\(s\) \['ghost_key'\]"):
        PreProcessorPipeline([_NeedsGhost()])


def test_chain_validates_required_any_keys_at_construction():
    """Any-of groups (P2 ``multiview_image`` reads processed OR raw images) are
    validated the same way: at least one member of every group must exist."""
    class _NeedsEither(BasePreprocessor):
        REQUIRED_ANY_KEYS = (("processed_images", "raw_images"),)

        def process(self, data):
            return data

    class _Produce(BasePreprocessor):
        PRODUCED_KEYS = ("processed_images",)

        def process(self, data):
            return data

    PreProcessorPipeline([_Produce(), _NeedsEither()])  # one member available → ok
    PreProcessorPipeline([_NeedsEither()])  # raw_images is dataset-seeded → ok

    class _NeedsUnavailable(BasePreprocessor):
        REQUIRED_ANY_KEYS = (("ghost_a", "ghost_b"),)

        def process(self, data):
            return data

    with pytest.raises(ValueError, match=r"at least one of key\(s\) \['ghost_a', 'ghost_b'\]"):
        PreProcessorPipeline([_NeedsUnavailable()])


def test_chain_accepts_dataset_seeded_and_upstream_keys(stats_path):
    """Dataset-seeded keys (known_dataset_keys) and upstream PRODUCED_KEYS
    both satisfy downstream declarations."""
    class _Produce(BasePreprocessor):
        REQUIRED_KEYS = ("clip_uri",)          # dataset-seeded
        PRODUCED_KEYS = ("raw_ego_history",)

        def process(self, data):
            data[DatasetKey.RAW_EGO_HISTORY] = [[0.0] * 4]
            return data

    proc = PREPROCESSOR_REGISTRY["EgoStateProcessor"](stats_path=stats_path())
    p = PreProcessorPipeline([_Produce(), proc])  # ego_state needs raw_ego_history
    out = p({DatasetKey.CLIP_URI: "c"})
    assert out[DatasetKey.EGO_STATE_TENSOR].shape == (1, 4)
