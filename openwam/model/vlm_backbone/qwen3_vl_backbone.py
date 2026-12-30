"""Qwen3-VL backbone adapter parameterized for both understanding and VLA configs."""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
from transformers import AutoConfig, Qwen3VLForConditionalGeneration

from openwam.model.vlm_backbone.qwen3_vl.modeling import (
    Qwen3VLForConditionalGeneration as NativeQwen3VLForConditionalGeneration,
)
from openwam.model.vlm_backbone.qwen_vl_base_backbone import QwenBaseVLMBackbone
from openwam.utils.enums import GradientCheckpointingMode


def _apply_debug_layer_count(vlm_model, num_hidden_layers: Optional[int]) -> None:
    """Optionally truncate Qwen3-VL language layers for fast debugging."""
    if num_hidden_layers is None:
        return
    n = int(num_hidden_layers)
    if n < 1:
        raise ValueError(f"num_hidden_layers must be >= 1, got {num_hidden_layers}")
    layers = getattr(getattr(getattr(vlm_model, "model", None), "language_model", None), "layers", None)
    if layers is not None and len(layers) > n:
        vlm_model.model.language_model.layers = nn.ModuleList(list(layers)[:n])
    text_cfg = getattr(vlm_model.config, "text_config", vlm_model.config)
    text_cfg.num_hidden_layers = n
    v_cfg = getattr(vlm_model.config, "vision_config", None)
    if v_cfg is not None and hasattr(v_cfg, "deepstack_visual_indexes"):
        v_cfg.deepstack_visual_indexes = [i for i in v_cfg.deepstack_visual_indexes if i < n]


class Qwen3VLBackbone(QwenBaseVLMBackbone):
    """VlmBackbone adapter for Qwen3-VL with selectable ``native`` or ``hf`` backend."""

    def __init__(
        self,
        checkpoint_path: str,
        dtype: torch.dtype = torch.bfloat16,
        load_pretrained: bool = True,
        *,
        prompt_style: str = "chat_messages",
        add_generation_prompt: bool = True,
        max_length: Optional[int] = None,
        padding_side: Optional[str] = None,
        attn_implementation: str = "sdpa",
        num_hidden_layers: Optional[int] = None,
        model_backend: str = "native",
        use_selective_recompute: bool = False,
        gradient_checkpointing: Union[GradientCheckpointingMode, str, None] = GradientCheckpointingMode.NONE,
    ):
        if model_backend not in ("native", "hf"):
            raise ValueError(f"model_backend must be 'native' or 'hf', got {model_backend!r}")
        self._model_backend = model_backend
        super().__init__(
            checkpoint_path=checkpoint_path,
            dtype=dtype,
            load_pretrained=load_pretrained,
            prompt_style=prompt_style,
            add_generation_prompt=add_generation_prompt,
            max_length=max_length,
            padding_side=padding_side,
            attn_implementation=attn_implementation,
            num_hidden_layers=num_hidden_layers,
            use_selective_recompute=use_selective_recompute,
            gradient_checkpointing=gradient_checkpointing,
        )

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
            if self._model_backend == "native":
                model = NativeQwen3VLForConditionalGeneration.from_pretrained(
                    checkpoint_path,
                    attn_implementation=attn_implementation,
                    dtype=dtype,
                    use_selective_recompute=use_selective_recompute,
                )
            else:
                model = Qwen3VLForConditionalGeneration.from_pretrained(
                    checkpoint_path, attn_implementation=attn_implementation, dtype=dtype
                )
            _apply_debug_layer_count(model, num_hidden_layers)
            return model

        cfg = AutoConfig.from_pretrained(checkpoint_path)
        cfg._attn_implementation = attn_implementation
        if getattr(cfg, "text_config", None) is not None:
            cfg.text_config._attn_implementation = attn_implementation
        if getattr(cfg, "vision_config", None) is not None:
            cfg.vision_config._attn_implementation = attn_implementation
        if num_hidden_layers is not None:
            n = int(num_hidden_layers)
            text_cfg = getattr(cfg, "text_config", cfg)
            text_cfg.num_hidden_layers = n
            v_cfg = getattr(cfg, "vision_config", None)
            if v_cfg is not None and hasattr(v_cfg, "deepstack_visual_indexes"):
                v_cfg.deepstack_visual_indexes = [i for i in v_cfg.deepstack_visual_indexes if i < n]
        if self._model_backend == "native":
            return NativeQwen3VLForConditionalGeneration(
                cfg, use_selective_recompute=use_selective_recompute
            ).to(dtype=dtype)
        return Qwen3VLForConditionalGeneration(cfg).to(dtype=dtype)
