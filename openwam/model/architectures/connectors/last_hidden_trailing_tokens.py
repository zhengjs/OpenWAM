"""Trailing-tokens connector selecting the last ``action_horizon`` hidden states."""

from __future__ import annotations

from typing import Optional

import torch

from openwam.contracts.model_contract import BackboneOutput, ConnectorOutput
from openwam.model.architectures.connectors.base import BaseConnector
from openwam.model.architectures.connectors.registry import register_connector

__all__ = ["LastHiddenTrailingTokensConnector"]


@register_connector("last_hidden_trailing_tokens")
class LastHiddenTrailingTokensConnector(BaseConnector):
    """Slice ``last_hidden_state[:, -action_horizon:, :]`` as a single stream."""

    def __init__(self, action_horizon: int):
        super().__init__()
        self.action_horizon = int(action_horizon)
        if self.action_horizon < 1:
            raise ValueError(f"action_horizon must be >= 1, got {action_horizon}")

    @property
    def required_backbone_layers(self) -> Optional[int]:
        return None

    def forward(
        self,
        backbone_output: BackboneOutput,
        *,
        input_ids: Optional[torch.Tensor] = None,
        orig_input_ids: Optional[torch.Tensor] = None,
        **aux,
    ) -> ConnectorOutput:
        """Slice ``last_hidden_state[:, -action_horizon:, :]`` as a single stream.

        When ``input_ids`` / ``orig_input_ids`` are supplied (architecture aux),
        fail fast unless the sequence carries exactly ``action_horizon``
        appended query tokens: trailing REAL tokens must never be silently
        used as action conditioning.
        """
        hidden = backbone_output.last_hidden_state
        if input_ids is not None and orig_input_ids is not None:
            appended = int(input_ids.shape[1]) - int(orig_input_ids.shape[1])
            if appended != self.action_horizon:
                raise ValueError(
                    f"last_hidden_trailing_tokens requires exactly {self.action_horizon} "
                    f"appended query tokens, but input_ids has {appended} more positions "
                    f"than orig_input_ids; query appending is missing or misconfigured "
                    f"(check _append_query_embeds / trajectory_embed wiring)"
                )
        if hidden.shape[1] < self.action_horizon:
            raise ValueError(
                f"Sequence length ({hidden.shape[1]}) is smaller than action_horizon ({self.action_horizon})"
            )
        trailing = hidden[:, -self.action_horizon :, :]
        return ConnectorOutput(
            condition_tokens=[trailing],
            condition_mask=torch.ones(trailing.shape[:2], dtype=torch.bool, device=trailing.device),
        )
