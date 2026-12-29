"""Shared VlmBackbone base class for Qwen-VL family adapters."""

from __future__ import annotations

import os
import shutil
from abc import abstractmethod
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoProcessor

from openwam.model.utils.gradient_checkpoint import _FORWARD_BY_MODE
from openwam.model.utils.special_tokens import (
    SpecialTokenSpec,
    register_special_tokens as _register_special_tokens_impl,
)
from openwam.model.vlm_backbone.base import VlmBackbone
from openwam.utils.enums import GradientCheckpointingMode
from openwam.utils.logger import get_logger

logger = get_logger(__name__)


class QwenBaseVLMBackbone(VlmBackbone):
    """Common prompt, multi-view packing, batching, forward, and checkpoint helpers
    shared by ``Qwen2_5VLBackbone``, ``Qwen3_5Backbone``, and ``Qwen3VLBackbone``."""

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
        use_selective_recompute: bool = False,
        gradient_checkpointing: Union[GradientCheckpointingMode, str, None] = GradientCheckpointingMode.NONE,
    ):
        super().__init__()
        if prompt_style not in ("chat_messages", "processor_text"):
            raise ValueError(
                f"prompt_style must be 'chat_messages' or 'processor_text', got {prompt_style!r}"
            )
        if not checkpoint_path:
            raise ValueError(f"{self.__class__.__name__} requires a non-empty checkpoint_path.")

        self._prompt_style = prompt_style
        self._add_generation_prompt = add_generation_prompt
        self._max_length = max_length
        self._use_selective_recompute = use_selective_recompute
        self.dtype = dtype
        self._checkpoint_path = checkpoint_path

        self.vlm_model = self._build_vlm_model(
            checkpoint_path=checkpoint_path,
            dtype=dtype,
            load_pretrained=load_pretrained,
            attn_implementation=attn_implementation,
            num_hidden_layers=num_hidden_layers,
            use_selective_recompute=use_selective_recompute,
        )

        self.processor = None
        try:
            self.processor = AutoProcessor.from_pretrained(checkpoint_path)
        except Exception:
            if load_pretrained:
                raise
        if self.processor is not None and padding_side:
            self.processor.tokenizer.padding_side = padding_side
        tokenizer = getattr(self.processor, "tokenizer", None) if self.processor is not None else None
        if tokenizer is not None and not getattr(tokenizer, "is_fast", False):
            # A slow (pure-Python) tokenizer makes model-side prompt tokenization
            # in the training step scale from milliseconds to hundreds of ms.
            logger.warning(
                "Loaded a slow tokenizer from %s; install 'tokenizers' (or a checkpoint "
                "with tokenizer.json) so AutoProcessor picks the fast backend.",
                checkpoint_path,
            )

        self._vocab_extended = False
        self.special_token_spec: Optional[SpecialTokenSpec] = None

        self.gradient_checkpointing: GradientCheckpointingMode = GradientCheckpointingMode.NONE
        self.set_gradient_checkpointing(gradient_checkpointing)

    def register_special_tokens(
        self,
        tokens: Sequence[str],
        *,
        as_special: bool = True,
        pad_to_multiple: Optional[int] = 64,
        init_strategy: str = "mean",
    ) -> Optional[SpecialTokenSpec]:
        """Register special tokens on ``self.processor.tokenizer`` and resize ``self.vlm_model``."""
        if self.processor is None:
            raise RuntimeError(
                f"{self.__class__.__name__}.register_special_tokens requires a loaded AutoProcessor."
            )
        spec = _register_special_tokens_impl(
            self.processor.tokenizer,
            self.vlm_model,
            tokens=tokens,
            as_special=as_special,
            pad_to_multiple=pad_to_multiple,
            init_strategy=init_strategy,
        )
        self.special_token_spec = spec
        if spec.newly_added:
            self._vocab_extended = True
        return spec

    @abstractmethod
    def _build_vlm_model(
        self,
        *,
        checkpoint_path: str,
        dtype: torch.dtype,
        load_pretrained: bool,
        attn_implementation: str,
        num_hidden_layers: Optional[int],
        use_selective_recompute: bool,
    ) -> nn.Module:
        """Construct the underlying multimodal causal LM for this Qwen-VL family."""

    # --- VlmBackbone ABC ---

    @property
    def hidden_size(self) -> int:
        cfg = self.vlm_model.config
        text_cfg = getattr(cfg, "text_config", cfg)
        return int(text_cfg.hidden_size)

    @property
    def num_vl_layers(self) -> int:
        """Number of VL transformer layers (checks text_config first)."""
        cfg = self.vlm_model.config
        text_cfg = getattr(cfg, "text_config", cfg)
        return int(text_cfg.num_hidden_layers)

    def get_submodule(self, name: str) -> nn.Module | None:
        return getattr(self, name, None)

    @property
    def device(self) -> torch.device:
        try:
            return next(self.vlm_model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def set_dtype_device(self, dtype: torch.dtype, device: torch.device) -> None:
        self.dtype = dtype
        self.to(dtype=dtype, device=device)

    def set_gradient_checkpointing(
        self,
        mode: Union[GradientCheckpointingMode, str, None] = GradientCheckpointingMode.NONE,
    ) -> None:
        """Enable or disable activation gradient checkpointing on ``self.vlm_model``.

        Uses ``_set_gradient_checkpointing(..., use_reentrant=False)`` directly
        when available instead of ``gradient_checkpointing_enable()``, so frozen
        ``embed_tokens`` is not hooked to force ``requires_grad=True`` on dummy
        non-grad branches (which would defeat ``wrap_frozen_in_no_grad``).
        """
        resolved = GradientCheckpointingMode.from_value(mode)
        vlm = self.vlm_model
        if hasattr(vlm, "_set_gradient_checkpointing"):
            if resolved.is_enabled:
                if not getattr(vlm, "supports_gradient_checkpointing", False):
                    raise ValueError(f"{type(vlm).__name__} does not support gradient checkpointing.")
                vlm._set_gradient_checkpointing(
                    enable=True,
                    gradient_checkpointing_func=_FORWARD_BY_MODE[resolved],
                )
            else:
                vlm._set_gradient_checkpointing(enable=False)
        elif hasattr(vlm, "gradient_checkpointing_enable") and resolved.is_enabled:
            vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        elif hasattr(vlm, "gradient_checkpointing_disable") and not resolved.is_enabled:
            vlm.gradient_checkpointing_disable()

        self.gradient_checkpointing = resolved

    # --- Prompt rendering ---

    def format_prompt(self, prompt: str) -> str:
        """Render the chat template around one image placeholder (``processor_text`` branch)."""
        if self.processor is None:
            return prompt
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

    def prepare_vlm_inputs(self, prompts: list[str], images: list[Any]) -> dict[str, Tensor]:
        """``(prompts, per-sample image lists)`` -> one processor tensor dict."""
        if self._prompt_style == "processor_text":
            if self.processor is None:
                raise RuntimeError(f"{self.__class__.__name__}.prepare_vlm_inputs requires a loaded AutoProcessor.")
            texts = [self.format_prompt(prompt) for prompt in prompts]
            inputs = self.processor(
                text=texts,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=self._max_length is not None,
                max_length=self._max_length,
            )
            return {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}

        if self._prompt_style != "chat_messages":
            raise ValueError(f"Unknown prompt_style {self._prompt_style!r}")

        assert len(images) == len(prompts), "Images and prompts must have the same length"
        messages = []
        for imgs, prompt in zip(images, prompts):
            content = [{"type": "image", "image": img} for img in imgs]
            content.append({"type": "text", "text": prompt})
            messages.append([{"role": "user", "content": content}])

        batch_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=self._add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
        )
        return batch_inputs.to(self.device)

    def batch_vlm_inputs(self, vlm_inputs: dict | list[dict]) -> dict[str, Tensor]:
        """Collate one already-batched dict or a list of per-sample dicts (right-pad + concat)."""
        if isinstance(vlm_inputs, dict):
            return {
                key: value for key, value in vlm_inputs.items() if isinstance(value, torch.Tensor) and value is not None
            }

        if not isinstance(vlm_inputs, list) or not vlm_inputs:
            raise ValueError("vlm_inputs must be a non-empty dict or list of dicts.")

        input_ids_list = [item["input_ids"] for item in vlm_inputs]
        attention_mask_list = [
            item.get("attention_mask", torch.ones_like(item["input_ids"], dtype=torch.long)) for item in vlm_inputs
        ]
        for idx, (ids, mask) in enumerate(zip(input_ids_list, attention_mask_list)):
            if ids.ndim != 2:
                raise ValueError(f"vlm_inputs[{idx}]['input_ids'] must be 2D [B, L], got shape {tuple(ids.shape)}")
            if mask.shape != ids.shape:
                raise ValueError(
                    f"vlm_inputs[{idx}]['attention_mask'] must match input_ids shape "
                    f"{tuple(ids.shape)}, got {tuple(mask.shape)}"
                )
        max_seq_len = max(ids.shape[1] for ids in input_ids_list)
        pad_token_id = self._pad_token_id()

        padded_ids = []
        padded_masks = []
        for ids, mask in zip(input_ids_list, attention_mask_list):
            pad = max_seq_len - ids.shape[1]
            if pad > 0:
                padded_ids.append(F.pad(ids, (0, pad), value=pad_token_id))
                padded_masks.append(F.pad(mask, (0, pad), value=0))
            else:
                padded_ids.append(ids)
                padded_masks.append(mask)

        batched = {
            "input_ids": torch.cat(padded_ids, dim=0),
            "attention_mask": torch.cat(padded_masks, dim=0),
        }
        for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
            values = [item.get(key) for item in vlm_inputs]
            if any(value is not None for value in values):
                if not all(value is not None for value in values):
                    raise ValueError(f"Mixed missing/non-missing {key} in vlm_inputs list.")
                batched[key] = torch.cat(values, dim=0)
        return batched

    def _pad_token_id(self) -> int:
        tokenizer = getattr(self.processor, "tokenizer", None)
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            return int(pad_token_id)
        config_pad = getattr(getattr(self.vlm_model, "config", None), "pad_token_id", None)
        if config_pad is not None:
            return int(config_pad)
        raise ValueError(
            f"{self.__class__.__name__}: cannot determine pad_token_id from processor.tokenizer "
            "or model.config."
        )

    def _move_inputs(self, batch: dict) -> dict:
        model_inputs = {}
        for key, value in batch.items():
            if key == "vlm_labels" or not isinstance(value, torch.Tensor):
                continue
            if key in {"pixel_values", "pixel_values_videos"}:
                value = value.to(device=self.device, dtype=self.dtype)
            else:
                value = value.to(device=self.device)
            model_inputs[key] = value
        return model_inputs

    # --- Forward ---

    @staticmethod
    def _ce_sum_and_count(logits: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        """Unnormalized token-sum cross-entropy and active token count."""
        shift_logits = logits.float()[:, :-1, :]
        shift_labels = labels[:, 1:]
        n_tokens = (shift_labels != -100).sum()
        sum_ce = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        return sum_ce, n_tokens

    def forward_hidden_states(
        self, vlm_inputs: dict, *, num_last_layers: Optional[int] = None
    ) -> tuple[Union[Tensor, list[Tensor]], Optional[Tensor]]:
        """Run the multimodal base model (without LM head); return (hidden_states, attention_mask)."""
        batch = self.batch_vlm_inputs(vlm_inputs)
        model_inputs = self._move_inputs(batch)

        outputs = self.vlm_model.model(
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

        outputs = self.vlm_model.model(
            **model_inputs,
            past_key_values=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        hidden = list(hidden_states[-num_last_layers:]) if num_last_layers else hidden_states[-1]
        logits = self.vlm_model.lm_head(outputs.last_hidden_state)
        eff_labels = labels if labels is not None else vlm_inputs.get("vlm_labels")
        if eff_labels is None:
            eff_labels = model_inputs["input_ids"]
        else:
            eff_labels = eff_labels.to(device=logits.device)
        sum_ce, n_tokens = self._ce_sum_and_count(logits, eff_labels)
        return hidden, model_inputs.get("attention_mask"), sum_ce, n_tokens

    def extract_features(self, vlm_inputs: dict | list[dict]) -> Tensor:
        """Return last hidden states ([B, L, hidden_size]) aligned with ``attention_mask``."""
        hidden, _ = self.forward_hidden_states(vlm_inputs)
        assert isinstance(hidden, Tensor)
        return hidden

    def compute_vlm_loss(self, vlm_inputs: dict, labels: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        """Compute token-sum language CE over the full causal LM wrapper."""
        batch = self.batch_vlm_inputs(vlm_inputs)
        model_inputs = self._move_inputs(batch)

        outputs = self.vlm_model(
            **model_inputs,
            past_key_values=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            labels=labels,
            return_dict=True,
        )
        eff_labels = labels if labels is not None else model_inputs["input_ids"]
        return self._ce_sum_and_count(outputs.logits, eff_labels)

    # --- Deploy ---

    def save_deploy_assets(self, output_dir: str, cfg) -> None:
        """Copy the VLM checkpoint directory into ``<output_dir>/vlm_backbone``."""
        if getattr(self, "_vocab_extended", False):
            self.save_trainable_weights(output_dir)
            return
        if not self._checkpoint_path:
            return
        dest = os.path.join(output_dir, "vlm_backbone")
        if os.path.exists(dest):
            return
        shutil.copytree(self._checkpoint_path, dest)
        logger.info("Copied VLM checkpoint to %s", dest)

    def save_trainable_weights(self, output_dir: str, state_dict: Optional[dict] = None) -> None:
        """Persist updated VLM weights into ``<output_dir>/vlm_backbone``."""
        dest = os.path.join(output_dir, "vlm_backbone")
        os.makedirs(dest, exist_ok=True)
        model_sd = None
        if state_dict is not None:
            prefix = "vlm_model."
            stripped = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
            if stripped:
                model_sd = stripped
        self.vlm_model.save_pretrained(dest, state_dict=model_sd)
        if self.processor is not None:
            self.processor.save_pretrained(dest)
        logger.info("Saved trainable VLM checkpoint to %s", dest)
