"""Qwen3.5 backbone adapter wrapping the native Qwen3_5ForConditionalGeneration."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoConfig

from openwam.model.vlm_backbone.qwen3_5.config import Qwen3_5Config
from openwam.model.vlm_backbone.qwen3_5.modeling import Qwen3_5ForConditionalGeneration
from openwam.model.vlm_backbone.qwen_vl_base_backbone import QwenBaseVLMBackbone


class Qwen3_5Backbone(QwenBaseVLMBackbone):
    """VlmBackbone adapter for the native Qwen3.5 hybrid attention implementation."""

    def _build_vlm_model(
        self,
        *,
        checkpoint_path: Optional[str],
        dtype: torch.dtype,
        load_pretrained: bool,
        attn_implementation: str,
        num_hidden_layers: Optional[int],
        use_selective_recompute: bool,
    ) -> nn.Module:
        if load_pretrained:
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                checkpoint_path,
                attn_implementation=attn_implementation,
                dtype=dtype,
                use_selective_recompute=use_selective_recompute,
            )
            if num_hidden_layers is not None:
                n = int(num_hidden_layers)
                layers = model.model.language_model.layers
                if len(layers) > n:
                    model.model.language_model.layers = nn.ModuleList(list(layers)[:n])
                model.config.text_config.num_hidden_layers = n
            return model

        raw_cfg = AutoConfig.from_pretrained(checkpoint_path)
        cfg = raw_cfg if isinstance(raw_cfg, Qwen3_5Config) else Qwen3_5Config(**raw_cfg.to_dict())
        cfg._attn_implementation = attn_implementation
        if hasattr(cfg, "text_config") and cfg.text_config is not None:
            cfg.text_config._attn_implementation = attn_implementation
        if hasattr(cfg, "vision_config") and cfg.vision_config is not None:
            cfg.vision_config._attn_implementation = attn_implementation
        if num_hidden_layers is not None:
            n = int(num_hidden_layers)
            cfg.text_config.num_hidden_layers = n
            if hasattr(cfg.text_config, "layer_types") and cfg.text_config.layer_types:
                cfg.text_config.layer_types = list(cfg.text_config.layer_types)[:n]
        return Qwen3_5ForConditionalGeneration(
            cfg, use_selective_recompute=use_selective_recompute
        ).to(dtype=dtype)
