"""Qwen3-VL backbone — ONE class for both consumers (tri_system understanding
stream and the VLA family), parameterized instead of subclassed.

The two former classes (``Qwen3VLBackbone`` tri variant and
``Qwen3VLVLABackbone``) differed ONLY in constructor-level choices; the
differences live in yaml now:

======================  =====================  ==========================
knob                    tri (qwen3_vl_2b)      VLA (qwen3_vl_vla)
======================  =====================  ==========================
prompt_style            processor_text         chat_messages
add_generation_prompt   false                  true
max_length              512 (truncate)         null (never — action
                                               placeholders must survive)
padding_side            tokenizer default      left
======================  =====================  ==========================

The two prompt-rendering branches are kept VERBATIM from the former classes:
prompt text feeds tokenization, and any character drift would silently change
model behavior (unverifiable offline — no real Qwen3-VL weights in CI), so
this is a config-selected branch, not a unified rewrite. Everything else
(loading, forward core, deploy assets, batching) was literal duplication and
is now written once.
"""

from __future__ import annotations

import logging
import os
import shutil
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

from openwam.contracts.data_contract import ModelInputBatch
from openwam.model.vlm_backbone.base import VlmBackbone
from openwam.model.vlm_backbone.qwen_pack import expand_qwen_image_placeholders, pack_qwen_vision_tensors

logger = logging.getLogger(__name__)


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


class Qwen3VLBackbone(VlmBackbone):
    """Qwen3-VL wrapper shared by tri_system and the VLA architectures.

    Construction loads the pretrained VLM via ``from_pretrained``;
    ``load_pretrained=False`` random-initializes from the local config at
    ``checkpoint_path`` (structural unit tests or ablations).
    """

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
    ):
        super().__init__()
        if prompt_style not in ("chat_messages", "processor_text"):
            raise ValueError(
                f"prompt_style must be 'chat_messages' or 'processor_text', got {prompt_style!r}"
            )
        if not checkpoint_path:
            raise ValueError("Qwen3VLBackbone requires a non-empty checkpoint_path.")
        self._prompt_style = prompt_style
        self._add_generation_prompt = add_generation_prompt
        self._max_length = max_length

        self.dtype = dtype
        self._checkpoint_path = checkpoint_path

        if load_pretrained:
            self.vlm_model = Qwen3VLForConditionalGeneration.from_pretrained(
                checkpoint_path, attn_implementation=attn_implementation, dtype=dtype
            )
            _apply_debug_layer_count(self.vlm_model, num_hidden_layers)
        else:
            cfg = AutoConfig.from_pretrained(checkpoint_path)
            if num_hidden_layers is not None:
                n = int(num_hidden_layers)
                text_cfg = getattr(cfg, "text_config", cfg)
                text_cfg.num_hidden_layers = n
                v_cfg = getattr(cfg, "vision_config", None)
                if v_cfg is not None and hasattr(v_cfg, "deepstack_visual_indexes"):
                    v_cfg.deepstack_visual_indexes = [i for i in v_cfg.deepstack_visual_indexes if i < n]
            self.vlm_model = Qwen3VLForConditionalGeneration(cfg).to(dtype=dtype)

        self.processor = None
        try:
            self.processor = AutoProcessor.from_pretrained(checkpoint_path)
        except Exception:
            if load_pretrained:
                raise
        if self.processor is not None and padding_side:
            self.processor.tokenizer.padding_side = padding_side

    # --- VlmBackbone ABC ---

    @property
    def hidden_size(self) -> int:
        return int(self.vlm_model.config.text_config.hidden_size)

    @property
    def num_vl_layers(self) -> int:
        """Number of VL transformer layers (Qwen3-VL stores it under text_config)."""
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

    # --- Prompt rendering (two config-selected branches, kept verbatim) ---

    def format_prompt(self, prompt: str) -> str:
        """``processor_text`` branch: render the chat template around ONE image
        placeholder (tri_system convention; the processor call supplies images)."""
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
                raise RuntimeError("Qwen3VLBackbone.prepare_vlm_inputs requires a loaded AutoProcessor.")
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

        if self._prompt_style != "chat_messages":  # constructor guard, re-checked at use
            raise ValueError(f"Unknown prompt_style {self._prompt_style!r}")

        # chat_messages branch: embed every sample's image list into the message
        # content. NO truncation — VLA prompts carry trailing action-token
        # placeholders (oftp) that right-truncation would cut off.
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

    @property
    def vision_pack_config(self) -> dict[str, Any]:
        """Resolve patch/merge/norm parameters from the loaded Qwen-VL config/processor."""
        v_cfg = getattr(getattr(self.vlm_model, "config", None), "vision_config", None)
        ip = getattr(self.processor, "image_processor", None)
        return {
            "patch_size": int(getattr(v_cfg, "patch_size", getattr(ip, "patch_size", 16))),
            "temporal_patch_size": int(
                getattr(v_cfg, "temporal_patch_size", getattr(ip, "temporal_patch_size", 2))
            ),
            "merge_size": int(getattr(v_cfg, "spatial_merge_size", getattr(ip, "merge_size", 2))),
            "image_mean": tuple(getattr(ip, "image_mean", (0.5, 0.5, 0.5))),
            "image_std": tuple(getattr(ip, "image_std", (0.5, 0.5, 0.5))),
        }

    def prepare_vlm_inputs_from_batch(
        self,
        batch: ModelInputBatch,
        prompts: Optional[list[str]] = None,
        *,
        use_last_frame_only: bool = True,
        obs_image_size=None,
    ) -> dict[str, Tensor]:
        """Pure-tensor entry for ``ModelInputBatch`` across all 3 visual layouts
        (``standard_tensor`` / ``wam_canvas`` / ``qwen_vl_patch``) and both
        language modes (raw ``prompt`` or worker-tokenized ``input_ids``)."""
        pack_cfg = self.vision_pack_config
        per_sample_grids: Optional[list[list[tuple[int, int, int]]]] = None
        vlm_inputs: dict[str, Tensor] = {}

        if batch.image_grid_thw is not None:
            if batch.pixel_values is None:
                raise ValueError("qwen_vl_patch batch requires both pixel_values and image_grid_thw")
            vlm_inputs["pixel_values"] = batch.pixel_values
            vlm_inputs["image_grid_thw"] = batch.image_grid_thw
        elif batch.pixel_values_by_cam is not None or batch.pixel_values is not None:
            packed, grid_thw, per_sample_grids = pack_qwen_vision_tensors(
                pixel_values=batch.pixel_values,
                pixel_values_by_cam=batch.pixel_values_by_cam,
                use_last_frame_only=use_last_frame_only,
                obs_image_size=obs_image_size,
                **pack_cfg,
            )
            vlm_inputs["pixel_values"] = packed
            vlm_inputs["image_grid_thw"] = grid_thw

        if batch.input_ids is not None:
            vlm_inputs["input_ids"] = batch.input_ids
            vlm_inputs["attention_mask"] = (
                batch.attention_mask
                if batch.attention_mask is not None
                else torch.ones_like(batch.input_ids, dtype=torch.long)
            )
            if batch.vlm_labels is not None:
                vlm_inputs["vlm_labels"] = batch.vlm_labels
            if "image_grid_thw" in vlm_inputs and "mm_token_type_ids" not in vlm_inputs:
                img_tok_id = getattr(getattr(self.vlm_model, "config", None), "image_token_id", None)
                if img_tok_id is not None:
                    vlm_inputs["mm_token_type_ids"] = (vlm_inputs["input_ids"] == int(img_tok_id)).to(torch.int32)
            return self._move_inputs_dict(vlm_inputs)

        if self.processor is None:
            raise RuntimeError("Qwen3VLBackbone.prepare_vlm_inputs_from_batch requires a loaded AutoProcessor.")

        text_list = list(prompts) if prompts is not None else list(batch.prompt or [])
        if per_sample_grids is None:
            if "image_grid_thw" in vlm_inputs:
                # Fallback when qwen_vl_patch was paired with raw prompts:
                # distribute evenly if counts divide B, otherwise require worker input_ids.
                n_img = int(vlm_inputs["image_grid_thw"].shape[0])
                b = len(text_list)
                if b == 0 or n_img % b != 0:
                    raise ValueError(
                        "qwen_vl_patch with variable images per sample requires worker-side input_ids"
                    )
                per = n_img // b
                rows = [tuple(int(x) for x in r) for r in vlm_inputs["image_grid_thw"].tolist()]
                per_sample_grids = [rows[i * per : (i + 1) * per] for i in range(b)]
            else:
                per_sample_grids = [[] for _ in text_list]

        image_token = getattr(self.processor, "image_token", "<|image_pad|>")
        vision_start = getattr(self.processor, "vision_start_token", "<|vision_start|>")
        vision_end = getattr(self.processor, "vision_end_token", "<|vision_end|>")
        single_placeholder = f"{vision_start}{image_token}{vision_end}"

        rendered_texts: list[str] = []
        for prompt, grids in zip(text_list, per_sample_grids):
            if self._prompt_style == "processor_text":
                rendered = self.format_prompt(prompt)
            else:
                content = [{"type": "image"} for _ in grids]
                content.append({"type": "text", "text": prompt})
                rendered = self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=self._add_generation_prompt,
                )
            rendered_texts.append(
                expand_qwen_image_placeholders(
                    rendered,
                    grids,
                    merge_size=pack_cfg["merge_size"],
                    image_token=image_token,
                    vision_start=vision_start,
                    vision_end=vision_end,
                    placeholder=single_placeholder,
                )
            )

        tok_kwargs: dict[str, Any] = {"text": rendered_texts, "return_tensors": "pt", "padding": True}
        if self._max_length is not None:
            tok_kwargs.update(truncation=True, max_length=self._max_length)
        tok_out = self.processor.tokenizer(**tok_kwargs)
        vlm_inputs["input_ids"] = tok_out["input_ids"]
        vlm_inputs["attention_mask"] = tok_out["attention_mask"]
        if batch.vlm_labels is not None:
            vlm_inputs["vlm_labels"] = batch.vlm_labels
        if "image_grid_thw" in vlm_inputs and "mm_token_type_ids" not in vlm_inputs:
            img_tok_id = getattr(getattr(self.vlm_model, "config", None), "image_token_id", None)
            if img_tok_id is not None:
                vlm_inputs["mm_token_type_ids"] = (vlm_inputs["input_ids"] == int(img_tok_id)).to(torch.int32)
        return self._move_inputs_dict(vlm_inputs)

    def _move_inputs_dict(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        out = {}
        for key, value in batch.items():
            if not isinstance(value, torch.Tensor):
                continue
            if key in {"pixel_values", "pixel_values_videos"}:
                out[key] = value.to(device=self.device, dtype=self.dtype)
            else:
                out[key] = value.to(device=self.device)
        return out

    def batch_vlm_inputs(self, vlm_inputs: dict | list[dict]) -> dict[str, Tensor]:
        """Collate one already-batched dict (passthrough of tensor entries) or a
        list of per-sample dicts (right-pad + concat)."""
        if isinstance(vlm_inputs, dict):
            # Only tensor entries are forwarded to the VLM; non-tensor metadata
            # (processor attributes, image grids stored as lists) is dropped.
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
            "Qwen3VLBackbone: cannot determine pad_token_id from processor.tokenizer "
            "or model.config. Pass a processor whose tokenizer has pad_token_id set, "
            "or set pad_token_id on the model config."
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
        """Unnormalized token-sum CE and active token count (FluxVLA pattern)."""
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
        """Run the Qwen3-VL base model; return (hidden_states, attention_mask).

        ``num_last_layers=None`` -> last layer only (B, L, H);
        ``num_last_layers=k`` -> list of the last k layers (VLA pi-style
        layer-wise DiT conditioning). Runs ``self.vlm_model.model`` (the
        multimodal base, no LM head) — same hidden states the full wrapper
        returns, minus the wasted logits projection.
        """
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
        """Single-pass co-training forward (spec §6.5): computes hidden states
        AND LM CE loss from ONE ``self.vlm_model.model`` pass + ``lm_head``."""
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
        """VlmBackbone contract: frozen last-hidden-state (B, L, hidden_size).

        **Alignment assumption** (Qwen2-VL family convention): the Qwen3-VL
        processor expands ``<image>`` placeholders in ``input_ids`` to one
        token per visual patch before the model forward, so
        ``hidden_states.shape[1] == input_ids.shape[1] == attention_mask.shape[1]``.
        This lets tri_system derive ``UnderstandingState.und_mask`` directly from
        ``vlm_inputs["attention_mask"]``; ``UnderstandingExpert.prepare_state``
        validates this contract at runtime.
        """
        hidden, _ = self.forward_hidden_states(vlm_inputs)
        assert isinstance(hidden, Tensor)
        return hidden

    def compute_vlm_loss(self, vlm_inputs: dict, labels: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        """Co-training leg (spec §6.5): token-sum language CE over the full VLM.

        Runs the full ``vlm_model`` (with LM head — unlike
        :meth:`forward_hidden_states`, which stops at the base model) and
        returns ``(sum_ce, n_tokens)``, NOT a mean: the caller normalizes
        with a GLOBAL token count (FluxVLA ``losses/causal_lm.py`` pattern).
        ``labels=None`` shifts ``input_ids``; ``-100`` positions are ignored.
        """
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
        """Copy the VLM checkpoint into the deploy dir so deploy is self-contained
        (no dependency on the training-time checkpoint_path). Idempotent. Invoked by
        the architecture's save_assets_for_deployment, same hook as video backbones."""
        if not self._checkpoint_path:
            return
        dest = os.path.join(output_dir, "vlm_backbone")
        if os.path.exists(dest):
            return
        shutil.copytree(self._checkpoint_path, dest)
        logger.info("Copied VLM checkpoint to %s", dest)

    def save_trainable_weights(self, output_dir: str, state_dict: Optional[dict] = None) -> None:
        """Persist updated VLM weights (co-training) into ``<output_dir>/vlm_backbone``."""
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
