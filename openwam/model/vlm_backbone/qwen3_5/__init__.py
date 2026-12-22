"""Self-contained Qwen3.5 configuration and modeling modules."""

from openwam.model.vlm_backbone.qwen3_5.config import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
    VLAConfig,
)
from openwam.model.vlm_backbone.qwen3_5.modeling import (
    Qwen3_5Attention,
    Qwen3_5DecoderLayer,
    Qwen3_5DynamicCache,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5GatedDeltaNet,
    Qwen3_5Model,
    Qwen3_5PreTrainedModel,
    Qwen3_5RMSNorm,
    Qwen3_5TextModel,
    Qwen3_5VisionBlock,
    Qwen3_5VisionMLP,
    Qwen3_5VisionModel,
    Qwen3_5VisionPatchEmbed,
    Qwen3_5VisionPatchMerger,
    Qwen3_5VisionRotaryEmbedding,
)

__all__ = [
    "VLAConfig",
    "Qwen3_5Config",
    "Qwen3_5TextConfig",
    "Qwen3_5VisionConfig",
    "Qwen3_5DynamicCache",
    "Qwen3_5GatedDeltaNet",
    "Qwen3_5Attention",
    "Qwen3_5DecoderLayer",
    "Qwen3_5PreTrainedModel",
    "Qwen3_5RMSNorm",
    "Qwen3_5VisionModel",
    "Qwen3_5VisionPatchEmbed",
    "Qwen3_5VisionMLP",
    "Qwen3_5VisionPatchMerger",
    "Qwen3_5VisionRotaryEmbedding",
    "Qwen3_5VisionBlock",
    "Qwen3_5TextModel",
    "Qwen3_5Model",
    "Qwen3_5ForCausalLM",
    "Qwen3_5ForConditionalGeneration",
]
