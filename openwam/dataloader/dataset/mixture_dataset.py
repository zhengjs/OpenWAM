"""Weighted co-training over heterogeneous action datasets.

``MixtureDataset`` wraps already-normalized dataset readers behind one virtual
index space.  Sampling can be proportional, inverse-size, or manually weighted;
all strategies preserve each source's native sample semantics and expose the
selected source name with every item.
"""

import copy
import logging
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from openwam.contracts.data_contract import PipelineContext
from openwam.dataloader.dataset.base_dataset import BaseDataset

logger = logging.getLogger(__name__)


class MixtureDataset(BaseDataset):
    """Weighted mixture of multiple action datasets.

    Samples are drawn from sub-datasets according to normalized weights.
    Each sub-dataset contributes ``round(total_real * weight_i)`` virtual
    samples; samples cycle if the virtual count exceeds the real dataset size.
    The virtual index list is shuffled once with a fixed seed.

    Args:
        datasets:             List of BaseDataset instances.
        weights:              Sampling weight per dataset (normalized to sum=1).
                              If None, defaults to dataset sizes — equivalent to
                              ``weight_strategy=proportional``: every real sample
                              visited exactly once per virtual epoch.
        seed:                 Random seed for reproducible index shuffling.
        names:                Optional human-readable name per sub-dataset (for
                              logging and ``get_dataset`` lookup). Defaults to
                              ``source_<i>``.
        strict_action_dim:    When True, mismatched sub-dataset ``action_dim``
                              raises ValueError. When False (legacy auto-pad path,
                              opt-in via ``action_dim_override``), the max dim is
                              used and smaller actions are zero-padded with a warning.
        action_dim_override:  Only consulted when ``strict_action_dim=False``.
                              Forces the output action_dim regardless of
                              sub-source dims; smaller actions are zero-padded.
    """

    def __init__(
        self,
        datasets: Sequence[BaseDataset],
        weights: Optional[Sequence[float]] = None,
        seed: int = 42,
        action_dim_override: Optional[int] = None,
        names: Optional[Sequence[str]] = None,
        strict_action_dim: bool = False,
        anneal_start: Optional[Sequence[float]] = None,
        anneal_end: Optional[Sequence[float]] = None,
        anneal_schedule: str = "linear",
        num_epochs: Optional[int] = None,
    ):
        if not datasets:
            raise ValueError("MixtureDataset requires at least one sub-dataset")

        self._datasets = list(datasets)
        self._base_seed = seed
        self._seed = seed
        self._strict_action_dim = strict_action_dim

        if names is None:
            self._names = [f"source_{i}" for i in range(len(self._datasets))]
        else:
            names = list(names)
            if len(names) != len(self._datasets):
                raise ValueError(f"names length ({len(names)}) != datasets length ({len(self._datasets)})")
            self._names = [str(n) for n in names]

        dims = [d.action_dim for d in self._datasets]
        if strict_action_dim:
            if len(set(dims)) != 1:
                raise ValueError(
                    "MixtureDataset: all enabled sub-datasets must share the same action_dim, "
                    f"got {dict(zip(self._names, dims))}. Align action_dim across sub-sources "
                    "before mixing (e.g. pad in the per-source reader). To restore the legacy "
                    "auto-pad behavior, re-add ``action_dim_override`` to the yaml."
                )
            self._action_dim = dims[0]
        else:
            if action_dim_override is not None:
                self._action_dim = action_dim_override
            elif len(set(dims)) == 1:
                self._action_dim = dims[0]
            else:
                self._action_dim = max(dims)
                logger.warning(
                    "Sub-datasets have different action dims %s; padding to max=%d. "
                    "Set action_dim_override explicitly to suppress this warning.",
                    dims,
                    self._action_dim,
                )

        if weights is None:
            weights = [float(len(d)) for d in self._datasets]
        if len(weights) != len(self._datasets):
            raise ValueError(f"weights length ({len(weights)}) != datasets length ({len(self._datasets)})")
        weights = [float(w) for w in weights]
        if not all(np.isfinite(w) for w in weights):
            raise ValueError(f"MixtureDataset: weights must be finite: {weights}")
        if any(w < 0 for w in weights):
            raise ValueError(f"MixtureDataset: negative weights are not allowed: {weights}")
        total_w = sum(weights)
        if not np.isfinite(total_w):
            raise ValueError("MixtureDataset: the sum of weights must be finite")
        if total_w <= 0:
            raise ValueError("MixtureDataset: all sub-sources are empty or zero-weight; nothing to sample.")
        self._weights = [w / total_w for w in weights]

        # Epoch-driven weight annealing (spec_data_zh.md §6.1, ``annealed``).
        # ``anneal_start``/``anneal_end`` are RAW relative weights (normalized per
        # epoch); ``num_epochs`` is the anneal horizon injected by the training
        # engine via :meth:`set_num_epochs`. None horizon ⇒ static at start.
        self._anneal_start: Optional[np.ndarray] = None
        self._anneal_end: Optional[np.ndarray] = None
        self._anneal_schedule = anneal_schedule
        self._num_epochs: Optional[int] = None
        self._anneal_warned = False
        if anneal_start is not None or anneal_end is not None:
            if anneal_start is None or anneal_end is None:
                raise ValueError("MixtureDataset: anneal_start and anneal_end must be provided together")
            if anneal_schedule not in ("linear", "cosine"):
                raise ValueError(
                    f"MixtureDataset: unknown anneal_schedule={anneal_schedule!r}; use 'linear' or 'cosine'"
                )
            start = np.asarray(anneal_start, dtype=np.float64)
            end = np.asarray(anneal_end, dtype=np.float64)
            if start.shape != (len(self._datasets),) or end.shape != (len(self._datasets),):
                raise ValueError(
                    f"MixtureDataset: anneal_start/anneal_end length must match the dataset count "
                    f"({len(self._datasets)})"
                )
            for label, arr in (("anneal_start", start), ("anneal_end", end)):
                if not all(np.isfinite(arr)):
                    raise ValueError(f"MixtureDataset: {label} must be finite: {arr.tolist()}")
                if any(arr < 0):
                    raise ValueError(f"MixtureDataset: negative {label} is not allowed: {arr.tolist()}")
            if start.sum() <= 0 or end.sum() <= 0:
                raise ValueError("MixtureDataset: annealed weights must be positive at both endpoints")
            if num_epochs is not None and int(num_epochs) < 1:
                raise ValueError(f"MixtureDataset: num_epochs must be >= 1, got {num_epochs}")
            self._anneal_start = start
            self._anneal_end = end
            self._num_epochs = None if num_epochs is None else int(num_epochs)
            self._weights = self._effective_weights(0.0)

        self._build_index_map()

        logger.info(
            "MixtureDataset: %d sub-datasets, total %d virtual samples, weights={%s}",
            len(self._datasets),
            len(self),
            ", ".join(f"{n}: {w:.3f}" for n, w in zip(self._names, self._weights)),
        )

    def set_epoch(self, epoch: int) -> None:
        """Re-shuffle the virtual index_map for this epoch.

        Repeated calls for the same epoch are no-ops.  Accelerate's
        ``DataLoaderShard.set_epoch`` forwards to datasets that implement this
        method, while the trainer also calls the underlying dataset directly;
        without the idempotence guard that pair would rebuild the full index
        map twice at every epoch boundary.  The map built by the
        constructor already represents epoch 0, so its first ``set_epoch(0)``
        is also intentionally free.

        ===================================================================
        ⚠️  CALLER REQUIREMENT — READ BEFORE USE  ⚠️

        This method replaces ``self._index_map``. Under
        ``torch.utils.data.DataLoader`` with ``num_workers > 0``, each
        worker holds a forked copy of the dataset object; calling
        ``set_epoch`` on the parent only updates the parent's copy. To make
        the new shuffle visible inside the workers, the caller MUST:

          1. Use ``persistent_workers=False`` (workers are re-forked every
             epoch, so they pick up the parent's updated state on each
             epoch boundary), AND
          2. Call ``set_epoch(epoch)`` BEFORE constructing / iterating the
             DataLoader for that epoch (typically at the top of the
             per-epoch loop in the trainer).

        With ``persistent_workers=True`` the workers never see the new
        index_map — set_epoch becomes a silent no-op for sampling, and
        every epoch reuses the init-time shuffle. Use a custom Sampler
        instead if persistent workers are required.
        ===================================================================

        Mirrors ``torch.utils.data.distributed.DistributedSampler.set_epoch``:
        without this call the index_map keeps its init-time shuffle for the
        entire run — fine under ``proportional`` (full coverage every epoch
        regardless) but ``inverse_size`` / ``manual`` strategies will
        systematically miss any samples whose virtual_n < N.

        Safe to skip; default behavior is identical to the previous releases.
        """

        new_seed = self._base_seed + int(epoch) * 7919
        if new_seed == self._seed:
            return
        self._seed = new_seed
        if self._anneal_start is not None:
            if self._num_epochs is None:
                if not self._anneal_warned:
                    logger.warning(
                        "MixtureDataset: weight_strategy=annealed without num_epochs; weights stay "
                        "at anneal_start. Inject the horizon via set_num_epochs() before training."
                    )
                    self._anneal_warned = True
            else:
                self._weights = self._effective_weights(self._anneal_alpha(epoch))
        self._build_index_map()

    def set_num_epochs(self, num_epochs: int) -> None:
        """Training-engine injection point for the anneal horizon (spec §6.1).

        Call before the training loop. The constructor already built the index
        map at ``alpha(0)``; the next ``set_epoch`` picks the horizon up.
        The seed guard is reset so a ``set_epoch`` already seen at the old
        (horizon-less) state still rebuilds — e.g. resume calls ``set_epoch``
        before the trainer injects the horizon.
        """
        if self._anneal_start is None:
            return
        if int(num_epochs) < 1:
            raise ValueError(f"MixtureDataset: num_epochs must be >= 1, got {num_epochs}")
        self._num_epochs = int(num_epochs)
        # Unreachable-by-construction sentinel: set_epoch(e) yields
        # base_seed + e*7919 with e >= 0, never base_seed - 7919.
        self._seed = self._base_seed - 7919

    def _anneal_alpha(self, epoch: int) -> float:
        """Anneal progress in [0, 1] at ``epoch`` (linear default, or cosine)."""
        denom = max(self._num_epochs - 1, 1)
        e = min(max(int(epoch), 0), self._num_epochs - 1)
        if self._anneal_schedule == "cosine":
            return (1.0 - math.cos(e * math.pi / denom)) / 2.0
        return e / denom

    def _effective_weights(self, alpha: float) -> List[float]:
        """Lerp the raw start/end weights at ``alpha`` and normalize to sum=1."""
        raw = self._anneal_start + (self._anneal_end - self._anneal_start) * alpha
        total = float(raw.sum())
        return [float(w) / total for w in raw]

    def _build_index_map(self):
        """Build the shuffled ``(dataset_idx, sample_idx)`` virtual index.

        The map uses ``int32`` storage.  Empty and zero-weight sources are
        skipped explicitly, while non-empty sources cycle through their real
        indices to reach the requested virtual weight.
        """

        total_real = sum(len(d) for d in self._datasets)
        entries = []
        self._virtual_counts = [0] * len(self._datasets)
        for di, (ds, w) in enumerate(zip(self._datasets, self._weights)):
            n_real = len(ds)
            if n_real == 0 or w <= 0.0:
                logger.warning(
                    "MixtureDataset: skipping source '%s' (len=%d, weight=%.4f); not sampled.",
                    self._names[di],
                    n_real,
                    w,
                )
                continue
            if n_real - 1 > np.iinfo(np.int32).max:
                raise ValueError(f"MixtureDataset: source '{self._names[di]}' exceeds the int32 sample-index range")
            virtual_n = max(1, round(total_real * w))
            self._virtual_counts[di] = virtual_n
            entries.append((di, n_real, virtual_n))
        if not entries:
            raise RuntimeError("MixtureDataset: all sub-sources are empty or zero-weight; nothing to sample.")

        # Four-source pretraining has hundreds of millions of windows. Fill one
        # map with bounded temporary storage, then shuffle its rows in place;
        # this keeps the legacy seeded order without a second map/permutation.
        combined = np.empty((sum(self._virtual_counts), 2), dtype=np.int32)
        offset = 0
        block_size = 1_000_000
        for di, n_real, virtual_n in entries:
            combined[offset : offset + virtual_n, 0] = di
            for start in range(0, virtual_n, block_size):
                end = min(start + block_size, virtual_n)
                combined[offset + start : offset + end, 1] = np.arange(start, end, dtype=np.int64) % n_real
            offset += virtual_n
        # One eight-byte row per shuffle item uses NumPy's fast 1-D path.
        np.random.RandomState(self._seed).shuffle(combined.view(np.int64).reshape(-1))
        self._index_map = combined

    def __getitem__(self, idx: int) -> dict:
        di, si = self._index_map[idx]
        di, si = int(di), int(si)
        sample = self._datasets[di][si]

        if isinstance(sample, PipelineContext):
            # Contract items pass through untouched — collate consumes them
            # directly (same rule as IterMixtureDataset).
            return sample

        if not self._strict_action_dim:
            action_traj = sample.get("action")
            if (
                action_traj is not None
                and isinstance(action_traj, torch.Tensor)
                and action_traj.shape[-1] < self._action_dim
            ):
                pad_size = self._action_dim - action_traj.shape[-1]
                sample["action"] = torch.nn.functional.pad(action_traj, (0, pad_size))

        sample["_dataset_index"] = di
        sample["_dataset_name"] = self._names[di]
        return sample

    def __len__(self) -> int:
        return len(self._index_map)

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def normalization_stats(self) -> Optional[dict]:
        return None

    @property
    def datasets(self) -> List[BaseDataset]:
        return self._datasets

    @property
    def weights(self) -> List[float]:
        return self._weights

    @property
    def names(self) -> List[str]:
        return list(self._names)

    def get_dataset(self, name: str) -> BaseDataset:
        """Return the sub-dataset registered under ``name``.

        Raises ``KeyError`` with a helpful list when ``name`` is unknown.
        """

        try:
            idx = self._names.index(name)
        except ValueError:
            raise KeyError(f"MixtureDataset: no sub-dataset named '{name}'. Known: {self._names}") from None
        return self._datasets[idx]

    def dataset_sample_counts(self) -> Dict[str, int]:
        """Per-source virtual-sample counts, keyed by source name."""
        return dict(zip(self._names, self._virtual_counts))

    @classmethod
    def from_config(cls, config, split: str = "train") -> "MixtureDataset":
        """Build from a Hydra/OmegaConf config.

        Sub-sources live under the ``datasets:`` key. Two layouts:

        **dict** (recommended, used by ``configs/dataloader/mixture.yaml``).
        Sub-source config is composed in via Hydra ``defaults``
        (``<name>@datasets.<name>``); the per-source block under ``datasets:``
        only carries ``enabled`` / ``weight`` overrides. The dict key is the
        source name (used in logging, ``sample['_dataset_name']``,
        ``get_dataset(name)`` lookup, CLI override path
        ``dataloader.datasets.<name>.<field>``).

        .. code-block:: yaml

            defaults:
              - robocoin@datasets.robocoin
              - oxe_droid@datasets.oxe_droid
              - _self_
            type: MixtureDataset
            weight_strategy: manual
            datasets:
              robocoin: {enabled: true, weight: 1.0}
              oxe_droid: {enabled: true, weight: 0.3}

        **list** (legacy list form).
        ``datasets:`` is a list of inline configs; the source name is derived
        from the ``type`` field (with ``source_<i>`` fallback and a numeric
        suffix to disambiguate duplicate types).

        .. code-block:: yaml

            datasets:
              - type: MultiTaskRoboTwinDataset
                enabled: true
                weight: 1.0
                dataset_dir: /path/to/data
                ...

        Weight strategy (controlled by ``config.weight_strategy``):
          manual         — use the ``weight`` field on each sub-dataset entry.
          uniform        — ignore ``weight`` fields; each enabled source contributes
                           equal virtual samples regardless of size.
          inverse_size   — weight_i ∝ 1 / (len(ds_i) × num_frames_i): small sources
                           are oversampled, large sources undersampled. (Renamed
                           from the misleading legacy name ``token``.)
          proportional   — weight_i ∝ len(ds_i): virtual_n_i == len(ds_i) exactly,
                           every real sample is visited exactly once per virtual
                           epoch (full coverage, no waste, no duplication).
          annealed       — per-epoch weight annealing from ``weight_start`` to
                           ``weight_end`` (each falling back to ``weight``);
                           schedule ``weight_anneal_schedule`` (linear|cosine),
                           horizon ``weight_anneal_num_epochs`` injected by the
                           trainer via ``set_num_epochs`` (spec_data_zh §6.1).
                           Step-level annealing lives in the iter-based
                           pipeline (spec_data_zh §6.2), not here.
        """

        from openwam.dataloader.utils import get_cfg as _get

        weight_strategy = _get(config, "weight_strategy", "proportional")
        valid_strategies = ("manual", "uniform", "inverse_size", "proportional", "annealed")
        if weight_strategy not in valid_strategies:
            raise ValueError(
                f"MixtureDataset: unknown weight_strategy={weight_strategy!r}. Valid options: {valid_strategies}."
            )

        enabled_names, enabled_cfgs, sub_datasets = build_mixture_subdatasets(config, split=split)

        if weight_strategy == "uniform":
            weights = [1.0] * len(sub_datasets)
            logger.info("MixtureDataset: weight_strategy=uniform, all weights set to 1.0")
        elif weight_strategy == "inverse_size":
            weights = []
            for ds, sub_cfg in zip(sub_datasets, enabled_cfgs):
                nf = float(_get(sub_cfg, "num_frames", 49))
                weights.append(1.0 / max(len(ds) * nf, 1.0))
            logger.info(
                "MixtureDataset: weight_strategy=inverse_size, raw weights=%s",
                [f"{w:.2e}" for w in weights],
            )
        elif weight_strategy == "proportional":
            weights = [float(len(ds)) for ds in sub_datasets]
            logger.info("MixtureDataset: weight_strategy=proportional, raw weights=%s (= sub-source sizes)", weights)
        elif weight_strategy == "annealed":
            weights = None  # normalized per-epoch from anneal_start/anneal_end in __init__
        else:
            weights = [float(_get(sub_cfg, "weight", 1.0)) for sub_cfg in enabled_cfgs]
            logger.info("MixtureDataset: weight_strategy=manual, weights=%s", weights)

        anneal_kwargs: dict = {}
        if weight_strategy == "annealed":
            anneal_epochs = _get(config, "weight_anneal_num_epochs")
            anneal_kwargs = dict(
                anneal_start=[float(_get(c, "weight_start", _get(c, "weight", 1.0))) for c in enabled_cfgs],
                anneal_end=[float(_get(c, "weight_end", _get(c, "weight", 1.0))) for c in enabled_cfgs],
                anneal_schedule=str(_get(config, "weight_anneal_schedule", "linear")),
                num_epochs=None if anneal_epochs is None else int(anneal_epochs),
            )
            logger.info(
                "MixtureDataset: weight_strategy=annealed, start=%s, end=%s, schedule=%s, num_epochs=%s",
                anneal_kwargs["anneal_start"],
                anneal_kwargs["anneal_end"],
                anneal_kwargs["anneal_schedule"],
                anneal_kwargs["num_epochs"],
            )

        action_dim_override, strict_action_dim = resolve_action_dim_options(config)

        return cls(
            datasets=sub_datasets,
            weights=weights,
            seed=int(_get(config, "seed", 42)),
            action_dim_override=action_dim_override,
            names=enabled_names,
            strict_action_dim=strict_action_dim,
            **anneal_kwargs,
        )


def resolve_action_dim_options(config) -> tuple[Optional[int], bool]:
    """Return ``(action_dim_override, strict_action_dim)`` for mixture configs."""
    from openwam.dataloader.utils import get_cfg as _get

    try:
        has_override_field = "action_dim_override" in config
    except TypeError:
        has_override_field = hasattr(config, "action_dim_override")
    return (_get(config, "action_dim_override") if has_override_field else None, not has_override_field)


def build_mixture_subdatasets(
    config,
    split: str = "train",
    *,
    enforce_shape_fields: bool = True,
) -> tuple[List[str], list, List[BaseDataset]]:
    """Shared sub-source resolution and parallel instantiation for mixture datasets."""
    from concurrent.futures import ThreadPoolExecutor

    from openwam.dataloader.dataset.registry import build_dataset
    from openwam.dataloader.utils import get_cfg as _get

    def _copy_with_default(cfg, key, value):
        if value is None or _get(cfg, key) is not None:
            return cfg
        if hasattr(cfg, "items"):
            copied = {k: v for k, v in cfg.items()}
            copied[key] = value
            return copied
        copied = copy.copy(cfg)
        setattr(copied, key, value)
        return copied

    def _normalize_entries(datasets_cfg):
        if datasets_cfg is None:
            return []
        if hasattr(datasets_cfg, "items") and hasattr(datasets_cfg, "keys") and not isinstance(datasets_cfg, list):
            return [(str(name), c) for name, c in datasets_cfg.items()]
        entries = []
        seen = {}
        for i, c in enumerate(datasets_cfg):
            base = str(_get(c, "type", f"source_{i}"))
            n = seen.get(base, 0)
            seen[base] = n + 1
            name = base if n == 0 else f"{base}_{n}"
            entries.append((name, c))
        return entries

    split_manifest = _get(config, "split_manifest")
    mixture_seed = int(_get(config, "seed", 42))

    all_entries = _normalize_entries(_get(config, "datasets"))
    enabled_entries = []
    for name, c in all_entries:
        if _get(c, "enabled", True):
            c = _copy_with_default(c, "split_manifest", split_manifest)
            c = _copy_with_default(c, "seed", mixture_seed)
            enabled_entries.append((name, c))
        else:
            logger.info(
                "MixtureDataset: skipping disabled sub-dataset '%s' (type=%s)",
                name,
                _get(c, "type", "?"),
            )

    enabled_names = [n for n, _ in enabled_entries]
    enabled_cfgs = [c for _, c in enabled_entries]

    if enforce_shape_fields:
        shape_fields = ("num_frames", "video_stride", "height", "width")
        for key in shape_fields:
            present = [(n, _get(c, key)) for n, c in zip(enabled_names, enabled_cfgs) if _get(c, key) is not None]
            uniq = set(v for _, v in present)
            if len(uniq) > 1:
                raise ValueError(f"MixtureDataset: enabled sub-sources must share the same '{key}', got {present}")

    if not enabled_cfgs:
        raise RuntimeError("MixtureDataset: all sub-datasets are disabled or failed to load")
    n_workers = min(len(enabled_cfgs), 16)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        sub_datasets = list(pool.map(lambda c: build_dataset(c, split=split), enabled_cfgs))
    return enabled_names, enabled_cfgs, sub_datasets
