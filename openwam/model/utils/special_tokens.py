"""Unified special-token registration for VLM tokenizers and embedding tables.

Provides :func:`register_special_tokens` as a single idempotent entry point to
extend a HuggingFace tokenizer and resize the coupled LM input/output
embeddings (aligned to ``VOCAB_SIZE_MULTIPLE`` with neutral initialization).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from openwam.utils.constant import VLM_SPECIAL_TOKENS
from openwam.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "VOCAB_SIZE_MULTIPLE",
    "SpecialTokenSpec",
    "register_special_tokens",
]

VOCAB_SIZE_MULTIPLE = 64


@dataclass(frozen=True)
class SpecialTokenSpec:
    """Summary of a special-token registration pass."""

    token_to_id: Dict[str, int]
    newly_added: Tuple[str, ...]
    base_vocab_size: int
    padded_vocab_size: int


def _normalize_tokens(tokens: Sequence[str]) -> List[str]:
    """Deduplicate ``tokens`` while preserving order and rejecting empty strings."""
    ordered: List[str] = []
    seen = set()
    for tok in tokens:
        if not isinstance(tok, str) or not tok:
            raise ValueError(f"Special token must be a non-empty string, got {tok!r}")
        if tok not in seen:
            ordered.append(tok)
            seen.add(tok)
    return ordered


def _add_tokens_to_tokenizer(tokenizer, missing: Sequence[str], *, as_special: bool) -> int:
    """Append ``missing`` tokens to ``tokenizer`` without overwriting existing special tokens."""
    from transformers import AddedToken

    if not missing:
        return 0

    added_objs = [
        AddedToken(tok, single_word=False, rstrip=False, lstrip=False, normalized=False, special=as_special)
        for tok in missing
    ]
    if as_special and hasattr(tokenizer, "add_special_tokens"):
        params = inspect.signature(tokenizer.add_special_tokens).parameters
        kwargs = {}
        if "replace_extra_special_tokens" in params:
            kwargs["replace_extra_special_tokens"] = False
        elif "replace_additional_special_tokens" in params:
            kwargs["replace_additional_special_tokens"] = False
        return int(tokenizer.add_special_tokens({"additional_special_tokens": added_objs}, **kwargs))
    return int(tokenizer.add_tokens(added_objs, special_tokens=as_special))


def _resize_and_init_embeddings(
    model,
    target_vocab_size: int,
    *,
    pad_to_multiple: Optional[int],
    init_strategy: str,
) -> int:
    """Resize ``model`` embeddings to ``target_vocab_size`` and initialize newly added rows."""
    if init_strategy not in ("mean", "zero", "default"):
        raise ValueError(f"init_strategy must be 'mean', 'zero', or 'default', got {init_strategy!r}")

    in_emb = model.get_input_embeddings()
    if in_emb is None:
        raise ValueError(f"{type(model).__name__} has no input embeddings to resize")
    old_num_embeddings = int(in_emb.weight.shape[0])

    with torch.no_grad():
        old_mean = in_emb.weight.data[:old_num_embeddings].mean(dim=0).clone()

    resize_kwargs = {"pad_to_multiple_of": pad_to_multiple}
    if "mean_resizing" in inspect.signature(model.resize_token_embeddings).parameters:
        resize_kwargs["mean_resizing"] = init_strategy == "default"
    new_in_emb = model.resize_token_embeddings(target_vocab_size, **resize_kwargs)
    new_num_embeddings = int(new_in_emb.weight.shape[0])

    if new_num_embeddings > old_num_embeddings and init_strategy != "default":
        with torch.no_grad():
            fill_vec = old_mean.to(device=new_in_emb.weight.device, dtype=new_in_emb.weight.dtype) if init_strategy == "mean" else 0.0
            new_in_emb.weight.data[old_num_embeddings:] = fill_vec
            out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
            if out_emb is not None and out_emb.weight.data_ptr() != new_in_emb.weight.data_ptr():
                out_emb.weight.data[old_num_embeddings:] = 0.0

    config = getattr(model, "config", None)
    if config is not None:
        text_cfg = getattr(config, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "vocab_size"):
            text_cfg.vocab_size = new_num_embeddings
        if getattr(config, "vocab_size", None) is not None:
            config.vocab_size = new_num_embeddings
    if hasattr(model, "tie_weights"):
        model.tie_weights()

    return new_num_embeddings


def register_special_tokens(
    tokenizer,
    model=None,
    *,
    tokens: Sequence[str] = VLM_SPECIAL_TOKENS,
    as_special: bool = True,
    pad_to_multiple: Optional[int] = VOCAB_SIZE_MULTIPLE,
    init_strategy: str = "mean",
) -> SpecialTokenSpec:
    """Register special tokens on ``tokenizer`` and optionally resize ``model`` embeddings.

    Idempotent: tokens already present in ``tokenizer.get_vocab()`` are skipped.
    When ``model`` is provided and its embedding table is smaller than the
    updated tokenizer vocabulary, embeddings are resized (aligned to
    ``pad_to_multiple``) and new rows are initialized via ``init_strategy``.
    """
    ordered = _normalize_tokens(tokens)
    vocab = tokenizer.get_vocab()
    base_vocab_size = len(tokenizer)

    missing = [tok for tok in ordered if tok not in vocab]
    _add_tokens_to_tokenizer(tokenizer, missing, as_special=as_special)

    target_vocab_size = len(tokenizer)
    padded_vocab_size = target_vocab_size
    if model is not None:
        in_emb = model.get_input_embeddings()
        current_emb_size = int(in_emb.weight.shape[0]) if in_emb is not None else 0
        if target_vocab_size > current_emb_size:
            padded_vocab_size = _resize_and_init_embeddings(
                model,
                target_vocab_size,
                pad_to_multiple=pad_to_multiple,
                init_strategy=init_strategy,
            )
        else:
            padded_vocab_size = current_emb_size

    token_to_id = {tok: int(tokenizer.convert_tokens_to_ids(tok)) for tok in ordered}
    if missing:
        logger.info(
            "Registered %d special tokens (base=%d, tokenizer=%d, model_vocab=%d): %s",
            len(missing),
            base_vocab_size,
            target_vocab_size,
            padded_vocab_size,
            missing,
        )
    return SpecialTokenSpec(
        token_to_id=token_to_id,
        newly_added=tuple(missing),
        base_vocab_size=base_vocab_size,
        padded_vocab_size=padded_vocab_size,
    )
