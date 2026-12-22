"""Index-based multimodal token merging without backward dynamic-size sync."""

from __future__ import annotations

from typing import Optional, Tuple

from torch import Tensor

__all__ = ["MultimodalMerger"]


class MultimodalMerger:
    """Merge flattened visual tokens into text token embeddings via ``index_copy``."""

    def __init__(self, image_token_id: int):
        self.image_token_id = int(image_token_id)

    def compute_indices(self, input_ids: Tensor) -> Tuple[Tensor, Tensor]:
        """Return ``(flat_indices, visual_pos_mask)`` for image placeholder tokens."""
        visual_pos_mask = input_ids == self.image_token_id
        flat_indices = visual_pos_mask.reshape(-1).nonzero(as_tuple=True)[0]
        return flat_indices, visual_pos_mask

    def merge(
        self,
        inputs_embeds: Tensor,
        visual_tokens: Tensor,
        flat_indices: Optional[Tensor] = None,
        *,
        input_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """Scatter ``visual_tokens`` ([N, H]) into ``inputs_embeds`` ([B, L, H])."""
        if flat_indices is None:
            if input_ids is None:
                raise ValueError("MultimodalMerger.merge requires flat_indices or input_ids")
            flat_indices, _ = self.compute_indices(input_ids)
        n_expected = int(flat_indices.numel())
        n_got = int(visual_tokens.shape[0])
        if n_expected != n_got:
            raise ValueError(
                f"Image token/feature count mismatch: input_ids has {n_expected} "
                f"placeholders, vision encoder produced {n_got} tokens"
            )
        visual_tokens = visual_tokens.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        hidden = inputs_embeds.shape[-1]
        return inputs_embeds.reshape(-1, hidden).index_copy(0, flat_indices, visual_tokens).view_as(inputs_embeds)

    @staticmethod
    def inject_deepstack(
        hidden_states: Tensor,
        visual_pos_mask: Tensor,
        visual_embed: Tensor,
    ) -> Tensor:
        """Add one multi-scale visual feature tensor at ``visual_pos_mask`` locations."""
        visual_embed = visual_embed.to(device=hidden_states.device, dtype=hidden_states.dtype)
        flat_idx = visual_pos_mask.reshape(-1).nonzero(as_tuple=True)[0]
        hidden = hidden_states.shape[-1]
        flat_h = hidden_states.reshape(-1, hidden)
        updated = flat_h.index_add(0, flat_idx, visual_embed)
        return updated.view_as(hidden_states)
