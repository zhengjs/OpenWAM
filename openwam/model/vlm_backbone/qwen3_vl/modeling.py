"""Qwen3-VL modeling composed by reusing qwen2_5, qwen3_5, ops, and MultimodalMerger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, ModelOutput
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)

from openwam.model.vlm_backbone.multimodal_merge import MultimodalMerger
from openwam.model.vlm_backbone.ops.qwen35_index import qwen35_get_rope_index
from openwam.model.vlm_backbone.ops.rope import _rotate_half
from openwam.model.vlm_backbone.qwen2_5.modeling import (
    Qwen2_5_VLAttention,
    Qwen2_5_VLDecoderLayer,
    Qwen2MLP,
    Qwen2RMSNorm,
)
from openwam.model.vlm_backbone.qwen3_5.modeling import (
    Qwen3_5TextRotaryEmbedding,
    Qwen3_5VisionModel,
    Qwen3_5VisionPatchMerger,
)

__all__ = [
    "Qwen3VLConfig",
    "Qwen3VLTextConfig",
    "Qwen3VLVisionConfig",
    "Qwen3VLVisionModel",
    "Qwen3VLTextAttention",
    "Qwen3VLMLP",
    "Qwen3VLTextDecoderLayer",
    "Qwen3VLTextModel",
    "Qwen3VLModel",
    "Qwen3VLForConditionalGeneration",
]


@dataclass
class Qwen3VLVisionOutput(ModelOutput):
    """Vision encoder output carrying optional multi-scale DeepStack features."""

    last_hidden_state: Optional[torch.FloatTensor] = None
    pooler_output: Optional[torch.FloatTensor] = None
    deepstack_features: Optional[list[torch.FloatTensor]] = None


@dataclass
class Qwen3VLModelOutputWithPast(ModelOutput):
    """Multimodal backbone output with optional cache, hidden states, and rope deltas."""

    last_hidden_state: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[tuple[torch.FloatTensor, ...]] = None
    rope_deltas: Optional[torch.LongTensor] = None


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply precomputed interleaved cos/sin ([B, S, D]) to q/k ([B, H, S, D])."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standard scaled dot-product attention returning ([B, S, H, D], attn_weights)."""
    n_rep = module.num_key_value_groups
    if n_rep > 1:
        b, n_kv, s, d = key.shape
        key = key[:, :, None, :, :].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)
        value = value[:, :, None, :, :].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)

    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[:, :, :, : key.shape[-2]]
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value).transpose(1, 2).contiguous()
    return attn_output, attn_weights


def _build_causal_mask(
    attention_mask: Optional[torch.Tensor],
    inputs_embeds: torch.Tensor,
    past_seen_tokens: int = 0,
) -> Optional[torch.Tensor]:
    """Build finite additive causal mask ([B, 1, Q, K]) safe for left-padding backward."""
    bsz, q_len, _ = inputs_embeds.shape
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    k_len = q_len + past_seen_tokens
    min_val = torch.finfo(dtype).min

    if attention_mask is not None and attention_mask.ndim == 4:
        return attention_mask.to(device=device, dtype=dtype)

    if q_len == 1 and attention_mask is None:
        return None

    # Causal lower-triangular mask: True means allowed.
    q_pos = torch.arange(past_seen_tokens, past_seen_tokens + q_len, device=device)[:, None]
    k_pos = torch.arange(k_len, device=device)[None, :]
    allowed = k_pos <= q_pos  # [Q, K]
    allowed = allowed.unsqueeze(0).unsqueeze(0).expand(bsz, 1, q_len, k_len)

    if attention_mask is not None and attention_mask.ndim == 2:
        key_valid = attention_mask.to(device=device, dtype=torch.bool)
        if key_valid.shape[1] < k_len:
            pad = torch.ones((bsz, k_len - key_valid.shape[1]), device=device, dtype=torch.bool)
            key_valid = torch.cat([pad, key_valid], dim=1)
        else:
            key_valid = key_valid[:, :k_len]
        allowed = allowed & key_valid[:, None, None, :]

    # Keep at least the diagonal self-key unmasked for fully padded query rows so
    # softmax/SDPA never produces NaN gradients on left-padded batches.
    all_masked = ~allowed.any(dim=-1, keepdim=True)
    if all_masked.any():
        diag_idx = (torch.arange(q_len, device=device) + past_seen_tokens).clamp(max=k_len - 1)
        diag_mask = torch.zeros((1, 1, q_len, k_len), device=device, dtype=torch.bool)
        diag_mask[0, 0, torch.arange(q_len, device=device), diag_idx] = True
        allowed = allowed | (all_masked & diag_mask)

    mask = torch.zeros((bsz, 1, q_len, k_len), device=device, dtype=dtype)
    mask = mask.masked_fill(~allowed, min_val)
    return mask


class Qwen3VLPreTrainedModel(PreTrainedModel):
    """Shared base of the vendored Qwen3-VL modules (attention-dispatch flags)."""

    supports_gradient_checkpointing = True
    # Attention is dispatched through ALL_ATTENTION_FUNCTIONS (see Qwen3VLAttention),
    # so sdpa / flash_attention_2 are both valid; transformers >= 5 defaults these
    # flags to False and rejects `attn_implementation="sdpa"` at init without them.
    _supports_sdpa = True
    _supports_flash_attn = True


class Qwen3VLVisionModel(Qwen3_5VisionModel):
    """Vision encoder reusing Qwen3_5VisionModel blocks plus DeepStack patch mergers."""

    config_class = Qwen3VLVisionConfig

    def __init__(
        self,
        config: Qwen3VLVisionConfig,
        *inputs,
        use_selective_recompute: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            config,
            *inputs,
            use_selective_recompute=use_selective_recompute,
            **kwargs,
        )
        self.deepstack_visual_indexes = list(getattr(config, "deepstack_visual_indexes", []))
        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3_5VisionPatchMerger(config=config, use_postshuffle_norm=True)
                for _ in self.deepstack_visual_indexes
            ]
        )
        self.post_init()

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        **kwargs,
    ) -> Qwen3VLVisionOutput:
        hidden_states = self.patch_embed(hidden_states)

        total_output_tokens = kwargs.pop("total_output_tokens", None)
        pos_embeds = self.fast_pos_embed_interpolate(
            grid_thw, total_output_tokens=total_output_tokens
        )
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)

        rotary_pos_emb = self.rot_pos_emb(
            grid_thw, total_output_tokens=total_output_tokens
        )

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        position_embeddings = (
            rotary_pos_emb.cos().float(),
            rotary_pos_emb.sin().float(),
        )

        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(
            dim=0,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
        max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

        deepstack_features: list[torch.FloatTensor] = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if layer_num in self.deepstack_visual_indexes:
                merger_idx = self.deepstack_visual_indexes.index(layer_num)
                deepstack_features.append(self.deepstack_merger_list[merger_idx](hidden_states))

        merged_hidden_states = self.merger(hidden_states)
        return Qwen3VLVisionOutput(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
            deepstack_features=deepstack_features,
        )


class Qwen3VLMLP(Qwen2MLP):
    """SwiGLU MLP reusing Qwen2MLP activation and down projection with split gate/up."""

    def __init__(self, config: Qwen3VLTextConfig):
        # Skip Qwen2MLP.__init__ to avoid allocating an unused fused gate_up_proj.
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        from transformers.activations import ACT2FN

        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen3VLTextAttention(Qwen2_5_VLAttention):
    """GQA text attention extending Qwen2_5_VLAttention with split QKV, QK-Norm, and interleaved M-RoPE."""

    def __init__(self, config: Qwen3VLTextConfig, layer_idx: Optional[int] = None):
        # Skip Qwen2_5_VLAttention.__init__ to avoid allocating biased fused qkv_proj.
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        bias = bool(getattr(config, "attention_bias", False))
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=bias)
        self.q_norm = Qwen2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen2RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Cache]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))[0].transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape))[0].transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_value is not None:
            k, v = past_key_value.update(k, v, self.layer_idx)

        attn_impl = getattr(self.config, "_attn_implementation", "eager")
        if attn_impl == "eager":
            attention_interface: Callable = _eager_attention_forward
        else:
            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                attn_impl, _eager_attention_forward
            )

        attn_output, attn_weights = attention_interface(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None
        return attn_output, attn_weights, past_key_value


class Qwen3VLTextDecoderLayer(Qwen2_5_VLDecoderLayer):
    """Decoder layer reusing Qwen2_5_VLDecoderLayer forward flow with Qwen3VL attention/MLP."""

    def __init__(self, config: Qwen3VLTextConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3VLTextAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen3VLMLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Qwen3VLTextModel(Qwen3VLPreTrainedModel):
    """Language decoder stack with 3D interleaved M-RoPE and optional DeepStack injection."""

    config_class = Qwen3VLTextConfig
    _no_split_modules = ["Qwen3VLTextDecoderLayer"]

    def __init__(self, config: Qwen3VLTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3VLTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        **kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = (
            output_attentions if output_attentions is not None else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if self.gradient_checkpointing and self.training and use_cache:
            use_cache = False
        return_dict = return_dict if return_dict is not None else True

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        if cache_position is None:
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
            position_ids = position_ids[1:]

        causal_mask = _build_causal_mask(
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_seen_tokens=past_seen_tokens,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for layer_idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )

            hidden_states = layer_outputs[0]

            if (
                deepstack_visual_embeds is not None
                and visual_pos_masks is not None
                and layer_idx < len(deepstack_visual_embeds)
            ):
                hidden_states = MultimodalMerger.inject_deepstack(
                    hidden_states, visual_pos_masks, deepstack_visual_embeds[layer_idx]
                )

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states, _ = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = past_key_values if use_cache else None
        if not return_dict:
            return tuple(
                v for v in (hidden_states, next_cache, all_hidden_states, all_self_attns) if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class Qwen3VLModel(Qwen3VLPreTrainedModel):
    """Combined vision encoder, multimodal token merger, and language decoder."""

    config_class = Qwen3VLConfig

    def __init__(
        self,
        config: Qwen3VLConfig,
        use_selective_recompute: bool = False,
    ):
        super().__init__(config)
        attn_impl = getattr(config, "_attn_implementation", None)
        if attn_impl is not None:
            if getattr(config.vision_config, "_attn_implementation", None) is None:
                config.vision_config._attn_implementation = attn_impl
            if getattr(config.text_config, "_attn_implementation", None) is None:
                config.text_config._attn_implementation = attn_impl

        self.visual = Qwen3VLVisionModel(
            config.vision_config, use_selective_recompute=use_selective_recompute
        )
        self.language_model = Qwen3VLTextModel(config.text_config)
        self.merger = MultimodalMerger(image_token_id=config.image_token_id)
        self.rope_deltas = None
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.language_model.set_input_embeddings(value)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: Optional[torch.LongTensor] = None,
    ) -> Qwen3VLVisionOutput:
        pixel_values = pixel_values.type(self.visual.patch_embed.proj.weight.dtype)
        return self.visual(pixel_values, grid_thw=image_grid_thw)

    def get_rope_index(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 3D M-RoPE position_ids ([3, B, L]) and rope_deltas ([B, 1])."""
        spatial_merge_size = self.config.vision_config.spatial_merge_size
        if mm_token_type_ids is None:
            mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
            mm_token_type_ids = mm_token_type_ids.masked_fill(
                input_ids == self.config.image_token_id, 1
            )
            mm_token_type_ids = mm_token_type_ids.masked_fill(
                input_ids == self.config.video_token_id, 2
            )
        pos_ids_3d, rope_deltas = qwen35_get_rope_index(
            input_ids=input_ids,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            spatial_merge_size=spatial_merge_size,
        )
        return pos_ids_3d, rope_deltas

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, Qwen3VLModelOutputWithPast]:
        return_dict = return_dict if return_dict is not None else True

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if pixel_values is not None:
            if input_ids is None:
                raise ValueError("input_ids is required when pixel_values is provided.")
            vis_out = self.get_image_features(pixel_values, image_grid_thw=image_grid_thw)
            flat_indices, visual_pos_masks = self.merger.compute_indices(input_ids)
            inputs_embeds = self.merger.merge(
                inputs_embeds, vis_out.pooler_output, flat_indices=flat_indices
            )
            if vis_out.deepstack_features:
                deepstack_visual_embeds = vis_out.deepstack_features

        if position_ids is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            if input_ids is not None and (past_seen == 0 or self.rope_deltas is None):
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids=input_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                    mm_token_type_ids=mm_token_type_ids,
                )
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                    if cache_position is not None and self.rope_deltas is not None
                    else torch.tensor(past_seen, device=inputs_embeds.device)
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device).view(1, -1)
                position_ids = position_ids.expand(batch_size, -1) + delta
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )

        if not return_dict:
            return tuple(
                v
                for v in (
                    outputs.last_hidden_state,
                    outputs.past_key_values,
                    outputs.hidden_states,
                    outputs.attentions,
                    self.rope_deltas,
                )
                if v is not None
            )
        return Qwen3VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )


class Qwen3VLForConditionalGeneration(Qwen3VLPreTrainedModel):
    """Causal LM wrapper matching HF Qwen3VLForConditionalGeneration state dict layout."""

    config_class = Qwen3VLConfig
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(
        self,
        config: Qwen3VLConfig,
        use_selective_recompute: bool = False,
    ):
        super().__init__(config)
        self.model = Qwen3VLModel(config, use_selective_recompute=use_selective_recompute)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: Optional[torch.LongTensor] = None,
    ) -> Qwen3VLVisionOutput:
        return self.model.get_image_features(pixel_values=pixel_values, image_grid_thw=image_grid_thw)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else True

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            output = (logits,) + tuple(
                v for v in (outputs.past_key_values, outputs.hidden_states, outputs.attentions) if v is not None
            )
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
