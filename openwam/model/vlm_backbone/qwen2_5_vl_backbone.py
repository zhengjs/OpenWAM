"""Qwen2.5-VL backbone adapter wrapping the native Qwen2_5_VLForConditionalGeneration."""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
from torch import Tensor
from transformers import AutoConfig

from openwam.model.vlm_backbone.qwen2_5.config import Qwen2_5_VLConfig
from openwam.model.vlm_backbone.qwen2_5.modeling import Qwen2_5_VLForConditionalGeneration
from openwam.model.vlm_backbone.qwen_vl_base_backbone import QwenBaseVLMBackbone


class Qwen2_5VLBackbone(QwenBaseVLMBackbone):
    """VlmBackbone adapter for the native Qwen2.5-VL implementation."""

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
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                checkpoint_path,
                attn_implementation=attn_implementation,
                dtype=dtype,
                use_selective_recompute=use_selective_recompute,
            )
            if num_hidden_layers is not None:
                n = int(num_hidden_layers)
                layers = model.model.layers
                if len(layers) > n:
                    model.model.layers = nn.ModuleList(list(layers)[:n])
                model.config.num_hidden_layers = n
            return model

        raw_cfg = AutoConfig.from_pretrained(checkpoint_path)
        cfg = raw_cfg if isinstance(raw_cfg, Qwen2_5_VLConfig) else Qwen2_5_VLConfig(**raw_cfg.to_dict())
        cfg._attn_implementation = attn_implementation
        if hasattr(cfg, "vision_config") and cfg.vision_config is not None:
            cfg.vision_config._attn_implementation = attn_implementation
        if num_hidden_layers is not None:
            cfg.num_hidden_layers = int(num_hidden_layers)
        return Qwen2_5_VLForConditionalGeneration(
            cfg, use_selective_recompute=use_selective_recompute
        ).to(dtype=dtype)

    def forward_hidden_states(
        self, vlm_inputs: dict, *, num_last_layers: Optional[int] = None
    ) -> tuple[Union[Tensor, list[Tensor]], Optional[Tensor]]:
        """Run full multimodal forward (vision encoding executes inside vlm_model.forward)."""
        batch = self.batch_vlm_inputs(vlm_inputs)
        model_inputs = self._move_inputs(batch)
        outputs = self.vlm_model(
            **model_inputs,
            past_key_values=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        hidden = list(hidden_states[-num_last_layers:]) if num_last_layers else hidden_states[-1]
        return hidden, model_inputs.get("attention_mask")

    def forward_hidden_states_and_loss(
        self,
        vlm_inputs: dict,
        *,
        num_last_layers: Optional[int] = None,
        labels: Optional[Tensor] = None,
    ) -> tuple[Union[Tensor, list[Tensor]], Optional[Tensor], Tensor, Tensor]:
        """Single-pass forward returning hidden states and token-sum LM CE loss."""
        batch = self.batch_vlm_inputs(vlm_inputs)
        model_inputs = self._move_inputs(batch)
        outputs = self.vlm_model(
            **model_inputs,
            past_key_values=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        hidden = list(hidden_states[-num_last_layers:]) if num_last_layers else hidden_states[-1]
        logits = outputs.logits
        eff_labels = labels if labels is not None else vlm_inputs.get("vlm_labels")
        if eff_labels is None:
            eff_labels = model_inputs["input_ids"]
        else:
            eff_labels = eff_labels.to(device=logits.device)
        sum_ce, n_tokens = self._ce_sum_and_count(logits, eff_labels)
        return hidden, model_inputs.get("attention_mask"), sum_ce, n_tokens
