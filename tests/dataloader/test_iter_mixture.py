"""IterMixtureDataset + WeightAnnealingSampler (spec_data_zh.md §6.2/§6.3).

Core-algorithm coverage only: annealed weight curve (linear/cosine), plan
source-mix statistics, per-source sample sequences with cycling, plan
resolution + tagging, rank striding, and byte-identical resume — both the
``state_dict``/``load_state_dict`` roundtrip and the real training protocol
(``save_full_state``/``load_full_state``).
"""

import itertools

import accelerate
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from openwam.contracts.data_contract import PipelineContext
from openwam.dataloader.dataset.iter_mixture_dataset import IterMixtureDataset, WeightAnnealingSampler
from openwam.train.utils.checkpointing import load_full_state, save_full_state


class Fake:
    def __init__(self, n, dim=10):
        self._n, self._dim = n, dim

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        return {"action": torch.zeros(4, self._dim), "pos": i}

    @property
    def action_dim(self):
        return self._dim


def make_sampler(total_steps=8, batch_size=4, **kw):
    ds = IterMixtureDataset([Fake(20), Fake(30)], names=["a", "b"])
    defaults = dict(weight_start=[1.0, 0.0], weight_end=[0.0, 1.0], seed=7)
    defaults.update(kw)
    sampler = WeightAnnealingSampler(ds, total_steps=total_steps, batch_size=batch_size, **defaults)
    return ds, sampler


def _sig(sample):
    """Identity of one drawn sample: source attribution + in-source index."""
    return (sample["_dataset_name"], sample["pos"])


# --- annealed weights -----------------------------------------------------------


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
def test_weights_at_follows_schedule(schedule):
    """_weights_at interpolates start→end by the schedule and stays normalized."""
    total = 10
    start, end = np.array([0.9, 0.1]), np.array([0.1, 0.9])
    _, sampler = make_sampler(
        total_steps=total, batch_size=2, weight_start=start.tolist(), weight_end=end.tolist(), schedule=schedule
    )
    weights = np.stack([sampler._weights_at(k) for k in range(total)])
    assert np.allclose(weights[0], start / start.sum())
    assert np.allclose(weights[-1], end / end.sum())
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert (np.diff(weights[:, 0]) <= 0).all()  # source a drifts monotonically down

    k = np.arange(total, dtype=np.float64)
    if schedule == "linear":
        alpha = k / (total - 1)
    else:
        alpha = (1.0 - np.cos(k * np.pi / (total - 1))) / 2.0
    expected = start + (end - start) * alpha[:, None]
    assert np.allclose(weights, expected / expected.sum(axis=1, keepdims=True))
    if schedule == "cosine":
        # cosine rises slowly: halfway through, the blend is near the midpoint
        assert abs(weights[total // 2, 0] - 0.5) < 0.1


def test_plan_source_mix_tracks_annealed_weights():
    """Fixed-seed large-sample check: the drawn source mix follows the annealed
    weights. Per-segment expectation vs observed share with a binomial ~4σ
    tolerance (floored at 0.12) — deterministic for a given numpy Generator
    stream, tolerant to minor version RNG changes."""
    total_steps, batch_size = 200, 4
    ds = IterMixtureDataset([Fake(500), Fake(500)], names=["a", "b"])
    sampler = WeightAnnealingSampler(
        ds, weight_start=[0.9, 0.1], weight_end=[0.1, 0.9], total_steps=total_steps, batch_size=batch_size, seed=7
    )
    di = ds._plan_di.astype(np.int64)
    steps_per_seg = total_steps // 4
    pos_per_seg = steps_per_seg * batch_size
    shares = []
    for s in range(4):
        seg = di[s * pos_per_seg : (s + 1) * pos_per_seg]
        share = float((seg == 0).mean())
        w = np.stack([sampler._weights_at(k) for k in range(s * steps_per_seg, (s + 1) * steps_per_seg)])
        expected = float(w[:, 0].mean())
        sigma = (expected * (1.0 - expected) / pos_per_seg) ** 0.5
        assert abs(share - expected) < max(0.12, 4.0 * sigma)
        if shares:
            assert share < shares[-1]  # monotone drift toward source b
        shares.append(share)
    assert shares[0] > 0.7 and shares[3] < 0.3
    assert set(np.unique(di)) == {0, 1}  # both sources are drawn over the run


# --- plan resolution / rank striding ---------------------------------------------


def test_plan_attachment_resolution_and_tagging():
    ds, _ = make_sampler()
    assert ds.plan_attached
    assert len(ds) == 32 and len(ds) == 32
    x0, x_last = ds[0], ds[31]
    # deterministic 0/1 weights: alpha(0) draws source a, final step draws b
    assert x0["_dataset_index"] == 0 and x0["_dataset_name"] == "a"
    assert x_last["_dataset_index"] == 1 and x_last["_dataset_name"] == "b"
    # action padded to max dim across sources
    assert x0["action"].shape[-1] == 10


def test_annealing_endpoint_determinism():
    ds, _ = make_sampler()
    di = ds._plan_di
    assert (di[:4] == 0).all()
    assert (di[-4:] == 1).all()


def test_plan_sample_index_sequences_match_consumption_order():
    """plan_si walks each source's strided permutation in draw order and cycles
    (modulo) once the local slice is exhausted; indices stay in range."""
    src_len, seed = 6, 11  # ~16 draws per source > 6, so cycling is exercised
    ds = IterMixtureDataset([Fake(src_len), Fake(src_len)], names=["a", "b"])
    WeightAnnealingSampler(
        ds, weight_start=[0.5, 0.5], weight_end=[0.5, 0.5], total_steps=8, batch_size=4, seed=seed
    )
    plan_di = ds._plan_di.astype(np.int64)
    plan_si = ds._plan_si
    assert (plan_si >= 0).all() and (plan_si < src_len).all()
    for d in range(2):
        # expected shared permutation slice for rank 0 / world_size 1
        slice_d = np.random.default_rng(np.random.SeedSequence([seed, d])).permutation(src_len)
        stream = plan_si[plan_di == d]
        assert len(stream) > src_len
        # first full cycle reproduces the permutation slice in order, no repeats
        assert list(stream[:src_len]) == list(slice_d)
        assert len(set(stream[:src_len].tolist())) == src_len
        # further draws cycle modulo the slice length
        assert (stream[src_len:] == stream[: len(stream) - src_len]).all()


def test_rank_stride_disjoint_full_coverage():
    ds0 = IterMixtureDataset([Fake(12)], names=["only"])
    WeightAnnealingSampler(ds0, weight_start=[1.0], weight_end=[1.0], total_steps=3, batch_size=2, rank=0, world_size=2, seed=5)
    ds1 = IterMixtureDataset([Fake(12)], names=["only"])
    WeightAnnealingSampler(ds1, weight_start=[1.0], weight_end=[1.0], total_steps=3, batch_size=2, rank=1, world_size=2, seed=5)
    got0 = [ds0[i]["pos"] for i in range(len(ds0))]
    got1 = [ds1[i]["pos"] for i in range(len(ds1))]
    assert set(got0).isdisjoint(got1)
    assert sorted(got0 + got1) == list(range(12))  # ranks jointly cover the permutation


# --- resume: byte-identical remaining stream --------------------------------------


@pytest.mark.parametrize("k", [1, 8, 15, 16])
def test_resume_stream_matches_uninterrupted_run(k):
    """After a real (iter-driven) partial run, the restored sampler continues
    the uninterrupted sample stream exactly — source attribution, in-source
    indices, and cursors all match. N = batch_size × total_steps = 16."""
    cfg = dict(total_steps=8, batch_size=2, weight_start=[0.7, 0.3], weight_end=[0.3, 0.7])
    ref_ds, ref_sampler = make_sampler(**cfg)
    full_sig = [_sig(ref_ds[p]) for p in ref_sampler]

    ds, sampler = make_sampler(**cfg)
    prefix = [_sig(ds[p]) for p in itertools.islice(iter(sampler), k)]
    assert prefix == full_sig[:k]
    state = sampler.state_dict()
    assert state["consumed"] == k

    ds2, sampler2 = make_sampler(**cfg)
    sampler2.load_state_dict(state)
    assert sampler2._consumed == k
    expected_cursors = np.bincount([int(di) for di in ds._plan_di[:k]], minlength=2).tolist()
    assert sampler2._cursors == expected_cursors
    assert [_sig(ds2[p]) for p in sampler2] == full_sig[k:]


def test_resume_config_mismatch_guards():
    _, sampler = make_sampler()
    state = {**sampler.state_dict(), "consumed": 4}
    _, s2 = make_sampler()
    with pytest.raises(ValueError, match="total_steps"):
        s2.load_state_dict({**state, "total_steps": 99})
    with pytest.raises(ValueError, match="schedule"):
        s2.load_state_dict({**state, "schedule": "cosine"})
    with pytest.raises(ValueError, match="cursors"):
        s2.load_state_dict({**state, "cursors": [0]})
    with pytest.raises(ValueError, match="outside plan range"):
        s2.load_state_dict({**state, "consumed": 10**9})
    # plan-shaping config drift must also be rejected, not silently misaligned
    with pytest.raises(ValueError, match="batch_size"):
        make_sampler(batch_size=2)[1].load_state_dict(state)
    with pytest.raises(ValueError, match="world_size"):
        make_sampler(world_size=2)[1].load_state_dict(state)
    with pytest.raises(ValueError, match="weight_start"):
        make_sampler(weight_start=[0.8, 0.2])[1].load_state_dict(state)
    with pytest.raises(ValueError, match="seed"):
        make_sampler(seed=99)[1].load_state_dict(state)


def test_resume_via_save_full_state_roundtrip(tmp_path):
    """The sampler cursor survives the real training save/load protocol
    (save_full_state writes sampler_state.json into accel_state_step_N/) and
    the remaining stream matches an uninterrupted run."""
    n = 4 * 2
    cfg = dict(total_steps=4, batch_size=2, weight_start=[0.8, 0.2], weight_end=[0.2, 0.8])
    ref_ds, ref_sampler = make_sampler(**cfg)
    full_sig = [_sig(ref_ds[p]) for p in ref_sampler]

    ds, sampler = make_sampler(**cfg)
    first_half = [_sig(ds[p]) for p in itertools.islice(iter(sampler), n // 2)]
    acc = accelerate.Accelerator(mixed_precision="no")
    save_full_state(acc, str(tmp_path), global_step=2, opt_step=2, epoch=0, sampler=sampler)
    state_dir = tmp_path / "accel_state_step_2"
    assert (state_dir / "sampler_state.json").is_file()

    ds2, sampler2 = make_sampler(**cfg)
    meta = load_full_state(acc, str(state_dir), sampler=sampler2)
    assert meta["global_step"] == 2 and meta["opt_step"] == 2
    assert sampler2._consumed == n // 2
    assert sampler2._cursors == np.bincount([int(di) for di in ds._plan_di[: n // 2]], minlength=2).tolist()
    resumed = [_sig(ds2[p]) for p in sampler2]
    assert first_half == full_sig[: n // 2]
    assert resumed == full_sig[n // 2 :]
    assert len(first_half) + len(resumed) == n


# --- composition / Track B passthrough ---------------------------------------------


def test_dataloader_composition_and_shrunk_len_after_resume():
    ds, sampler = make_sampler(
        total_steps=5, batch_size=4, weight_start=[0.7, 0.3], weight_end=[0.3, 0.7]
    )
    steps = sum(1 for batch in DataLoader(ds, batch_size=4, sampler=sampler))
    assert steps == 5
    sampler.load_state_dict({**sampler.state_dict(), "consumed": 8})
    assert len(list(DataLoader(ds, batch_size=4, sampler=sampler))) == 3


def test_pipeline_context_passthrough_untouched():
    """Track B path: ctx samples carry their own metadata; no dict tagging."""

    class CtxSource(Fake):
        def __getitem__(self, i):
            return PipelineContext(sample_id=f"s{i}", source_name="drv")

    ds = IterMixtureDataset([CtxSource(8), Fake(8)], names=["drv", "rob"])
    WeightAnnealingSampler(ds, weight_start=[1.0, 1.0], weight_end=[1.0, 1.0], total_steps=2, batch_size=2, seed=3)
    seen_ctx = False
    for i in range(len(ds)):
        sample = ds[i]
        if isinstance(sample, PipelineContext):
            seen_ctx = True
            assert sample.source_name == "drv"
    assert seen_ctx
