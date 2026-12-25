"""End-to-end training pipeline tests for Track B dummy debugging & VLA wiring."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import accelerate
import pytest
import torch
from hydra import compose, initialize_config_dir

from openwam.dataloader.dataset.driving.dummy_dataset import DummyDrivingDataset
from openwam.dataloader.dataset.iter_mixture_dataset import IterMixtureDataset
from openwam.dataloader.utils.robot_data_adapter import collate_training_batch
from openwam.train.openwam_trainer import OpenWAMTrainer
from openwam.train.utils.checkpointing import (
    save_normalization_stats,
    verify_resume_normalization_stats,
)
from openwam.train.utils.training_utils import reduce_step_metrics, write_debug_loss_row

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"


# def test_dummy_dataset_auto_generates_storage_and_stats(tmp_path):
#     storage = tmp_path / "dummy_storage"
#     stats_file = storage / "dataset_statistics.json"
#     ds = DummyDrivingDataset(dataset_dir=str(storage), stats_path=str(stats_file), num_samples=4, name="dummy_clip")
#     assert (storage / "raw_clips").is_dir()
#     assert Path(ds.stats_path).is_file()
#     stats = json.loads(Path(ds.stats_path).read_text())
#     # Real ingest over the 30s clip: 6s@10Hz future (T_pred 60), D_state 6
#     # (dx_ego, dy_ego, dyaw, speed, a_lon, yaw_rate), ego stats sampled at the anchor (T_hist 1).
#     assert stats["T_hist"] == 1 and stats["T_pred"] == 60 and stats["D_state"] == 6


# def test_track_b_stats_checkpoint_copy_and_verify(tmp_path):
#     storage = tmp_path / "dummy_storage"
#     stats_file = storage / "dataset_statistics.json"
#     ds = DummyDrivingDataset(dataset_dir=str(storage), stats_path=str(stats_file), num_samples=4, name="dummy_clip")

#     ckpt_dir = tmp_path / "ckpt_run"
#     ckpt_dir.mkdir()
#     save_normalization_stats(str(ckpt_dir), ds)
#     saved_stats = ckpt_dir / "dataset_statistics.json"
#     assert saved_stats.is_file()

#     # Exact match passes
#     verify_resume_normalization_stats(str(ckpt_dir), ds)

#     # Mutated stats triggers ValueError
#     tampered = json.loads(saved_stats.read_text())
#     tampered["T_hist"] = 99
#     saved_stats.write_text(json.dumps(tampered))
#     with pytest.raises(ValueError, match="does not match dataset stats"):
#         verify_resume_normalization_stats(str(ckpt_dir), ds)


# def test_reduce_step_metrics_and_csv_with_vlm_loss(tmp_path):
#     losses = {
#         "total": torch.tensor(1.5),
#         "video": torch.tensor(0.0),
#         "action": torch.tensor(0.8),
#         "vlm": torch.tensor(7.0),
#     }
#     metrics = reduce_step_metrics(None, losses, torch.tensor(1.2))
#     assert metrics == {
#         "loss_total": pytest.approx(1.5),
#         "loss_video": pytest.approx(0.0),
#         "loss_action": pytest.approx(0.8),
#         "loss_vlm": pytest.approx(7.0),
#         "grad_norm": pytest.approx(1.2),
#     }
#     write_debug_loss_row(
#         str(tmp_path),
#         labels=[("action", "loss_action"), ("vlm", "loss_vlm")],
#         metrics=metrics,
#         global_step=1,
#         opt_step=1,
#         epoch=0,
#         lr=1e-4,
#         steps_per_sec=2.0,
#     )
#     with open(tmp_path / "debug_loss_history.csv", newline="", encoding="utf-8") as f:
#         rows = list(csv.reader(f))
#     assert rows[0] == ["step", "opt_step", "epoch", "loss", "loss_video", "loss_action", "loss_vlm", "grad_norm", "lr", "steps_per_sec"]
#     assert len(rows) == 2


class _StubQwenTokenizer:
    """Test-only minimal tokenizer (keeps synthetic stubs out of production code)."""

    _SPECIAL = {
        "<|vision_start|>": 2,
        "<|vision_end|>": 3,
        "<|image_pad|>": 4,
        "<|video_pad|>": 5,
        "🔍": 6,
    }

    def __init__(self, vocab_size: int = 256, padding_side: str = "left"):
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = padding_side
        self._added_vocab: dict[str, int] = dict(self._SPECIAL)

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return dict(self._added_vocab)

    def add_tokens(self, new_tokens, special_tokens: bool = False) -> int:
        _ = special_tokens
        added = 0
        for tok in new_tokens:
            key = str(tok)
            if key not in self._added_vocab:
                self._added_vocab[key] = self.vocab_size
                self.vocab_size += 1
                added += 1
        return added

    def convert_tokens_to_ids(self, token: str) -> int:
        if token in self._added_vocab:
            return self._added_vocab[token]
        return 10 + (abs(hash(token)) % max(self.vocab_size - 10, 1))

    def _encode_one(self, text: str) -> list[int]:
        buf = text
        for tok in self._added_vocab:
            buf = buf.replace(tok, f" {tok} ")
        return [self.convert_tokens_to_ids(p) for p in buf.split()] or [self.eos_token_id]

    def __call__(self, text, *, add_special_tokens=True, return_tensors=None, padding=False, truncation=False, max_length=None):
        _ = add_special_tokens
        is_batched = isinstance(text, (list, tuple))
        seqs = [self._encode_one(t) for t in (text if is_batched else [text])]
        if truncation and max_length is not None:
            seqs = [s[: int(max_length)] for s in seqs]
        if padding:
            max_len = max(len(s) for s in seqs)
            ids, masks = [], []
            for s in seqs:
                pad_n = max_len - len(s)
                if self.padding_side == "left":
                    ids.append([self.pad_token_id] * pad_n + s)
                    masks.append([0] * pad_n + [1] * len(s))
                else:
                    ids.append(s + [self.pad_token_id] * pad_n)
                    masks.append([1] * len(s) + [0] * pad_n)
        else:
            ids, masks = seqs, [[1] * len(s) for s in seqs]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(masks, dtype=torch.long)}
        return {"input_ids": ids if is_batched else ids[0], "attention_mask": masks if is_batched else masks[0]}

    def save_pretrained(self, save_directory: str) -> None:
        Path(save_directory).mkdir(parents=True, exist_ok=True)


class _StubImageProcessor:
    patch_size = 16
    temporal_patch_size = 2
    merge_size = 2
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)


class _StubQwenProcessor:
    image_token = "<|image_pad|>"
    video_token = "<|video_pad|>"
    vision_start_token = "<|vision_start|>"
    vision_end_token = "<|vision_end|>"

    def __init__(self, vocab_size: int = 256, padding_side: str = "left"):
        self.tokenizer = _StubQwenTokenizer(vocab_size=vocab_size, padding_side=padding_side)
        self.image_processor = _StubImageProcessor()

    def apply_chat_template(self, messages, *, tokenize: bool = False, add_generation_prompt: bool = True, **_):
        is_batched = bool(messages and isinstance(messages[0], list))
        batch = messages if is_batched else [messages]
        rendered = []
        for conv in batch:
            parts = []
            for msg in conv:
                for item in msg.get("content", []):
                    if item.get("type") == "image":
                        parts.append(f"{self.vision_start_token}{self.image_token}{self.vision_end_token}")
                    elif item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
            if add_generation_prompt:
                parts.append("<|assistant|>")
            rendered.append(" ".join(p for p in parts if p))
        return (rendered if is_batched else rendered[0]) if not tokenize else self.tokenizer(rendered, return_tensors="pt", padding=True)

    def save_pretrained(self, save_directory: str) -> None:
        Path(save_directory).mkdir(parents=True, exist_ok=True)


@pytest.fixture()
def tiny_qwen3_vl_dir(tmp_path, monkeypatch):
    """Write a real tiny HF Qwen3VLConfig directory and stub AutoProcessor for CPU/GPU tests."""
    from transformers import Qwen3VLConfig

    import openwam.model.vlm_backbone.qwen_vl_base_backbone as qwen_mod

    vlm_dir = tmp_path / "tiny_qwen3_vl"
    cfg = Qwen3VLConfig()
    cfg.text_config.num_hidden_layers = 4
    cfg.text_config.hidden_size = 128
    cfg.text_config.intermediate_size = 256
    cfg.text_config.num_attention_heads = 4
    cfg.text_config.num_key_value_heads = 2
    cfg.text_config.head_dim = 32
    cfg.text_config.vocab_size = 256
    cfg.vision_config.depth = 2
    cfg.vision_config.hidden_size = 128
    cfg.vision_config.intermediate_size = 256
    cfg.vision_config.num_heads = 4
    cfg.vision_config.out_hidden_size = 128
    cfg.vision_config.deepstack_visual_indexes = [0]
    cfg.vision_config.num_position_embeddings = 2304
    cfg.image_token_id = 4
    cfg.video_token_id = 5
    cfg.vision_start_token_id = 2
    cfg.vision_end_token_id = 3
    cfg.save_pretrained(vlm_dir)

    monkeypatch.setattr(qwen_mod.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **kw: _StubQwenProcessor(256)))
    return vlm_dir


# def test_qwen3_vl_backbone_requires_checkpoint_path():
#     from openwam.model.vlm_backbone.qwen3_vl_backbone import Qwen3VLBackbone

#     with pytest.raises(ValueError, match="checkpoint_path"):
#         Qwen3VLBackbone(checkpoint_path="", load_pretrained=False)


# @pytest.mark.parametrize(
#     "variant,head_type",
#     [
#         ("oftp", "MLP"),
#         ("pi", "LayerwiseFM"),
#         ("groot", "DiT-B"),
#         ("alondyaw", "AlonDyawLightning"),
#         ("alondyaw", "AlonDyawMLP"),
#     ],
# )
# def test_vla_driving_smoke_variants_end_to_end(tmp_path, tiny_qwen3_vl_dir, variant, head_type):
#     storage = tmp_path / f"storage_{variant}"
#     out_dir = tmp_path / f"ckpt_{variant}"
#     with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
#         cfg = compose(
#             config_name="train",
#             overrides=[
#                 "+experiment=vla_driving_smoke",
#                 f"model.vlm_backbone.checkpoint_path={tiny_qwen3_vl_dir}",
#                 "model.vlm_backbone.load_pretrained=false",
#                 "model.vlm_backbone.attn_implementation=eager",
#                 f"model.architecture.variant={variant}",
#                 f"model.architecture.action_head.action_model_type={head_type}",
#                 f"dataloader.dataset_dir={storage}",
#                 f"training.output_path={out_dir}",
#                 "training.max_steps=2",
#                 "training.mixed_precision=no",
#                 "training.debug=true",
#                 "training.debug_num_layers=2",
#             ],
#         )

#     from openwam.dataloader.dataset.registry import build_dataset
#     from openwam.dataloader.utils.synthetic_clip import CAMERA_LAYOUT

#     dataset = build_dataset(cfg.dataloader, split="train")
#     assert len(dataset) == 4  # 4 ingested keyframe rows (t=3/10/17/24s)

#     # Check forward/prepare_inputs contract directly as well as OpenWAMTrainer
#     batch = collate_training_batch([dataset[0], dataset[1]])
#     assert batch.pixel_values_by_cam is not None
#     assert set(batch.pixel_values_by_cam.keys()) == set(CAMERA_LAYOUT)
#     assert batch.gt_future_trajectory is not None and batch.gt_future_trajectory.shape == (2, 60, 2)
#     assert batch.gt_future_vxvy is not None and batch.gt_future_vxvy.shape == (2, 60, 2)

#     acc = accelerate.Accelerator(mixed_precision="no")
#     trainer = OpenWAMTrainer(cfg, accelerator=acc, dataset=dataset)
#     trainer.train()

#     run_dirs = [p for p in out_dir.iterdir() if p.is_dir()]
#     assert len(run_dirs) == 1
#     run_dir = run_dirs[0]
#     assert (run_dir / "checkpoint_step_2.safetensors").is_file()
#     assert (run_dir / "dataset_statistics.json").is_file()
#     assert (run_dir / "vlm_backbone").is_dir()
#     csv_lines = (run_dir / "debug_loss_history.csv").read_text().splitlines()
#     assert len(csv_lines) == 3  # header + 2 steps
#     assert "loss_vlm" in csv_lines[0]


def test_trainer_iter_mixture_and_resume_with_weight_annealing(tmp_path, tiny_qwen3_vl_dir):
    from omegaconf import OmegaConf

    from openwam.dataloader.dataset.registry import build_dataset

    pa_lance = PROJECT_ROOT / "data" / "physicalai_av_lance" / "lance_indices" / "physicalai_av_v0.lance"
    if not pa_lance.exists():
        pytest.skip(f"PhysicalAI-AV Lance dataset not found at {pa_lance}")

    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(
            config_name="train",
            overrides=[
                "+experiment=vla_driving_smoke",
                f"model.vlm_backbone.checkpoint_path={tiny_qwen3_vl_dir}",
                "model.vlm_backbone.load_pretrained=false",
                "model.vlm_backbone.attn_implementation=eager",
                f"training.output_path={tmp_path / 'runs'}",
                "training.max_steps=4",
                "training.save_steps=2",
                "training.save_full_states_for_resume=true",
                "training.keep_last_k_ckpts=2",
                "training.mixed_precision=no",
                "training.debug=false",
                "training.debug_num_layers=2",
            ],
        )
        cfg_pa = compose(
            config_name="train",
            overrides=["+experiment=vla_physicalai_smoke"],
        )

    dl_cfg = OmegaConf.to_container(cfg.dataloader, resolve=False)
    dl_cfg["dataset_dir"] = str(tmp_path / "storage_a")
    dl_cfg["stats_path"] = str(tmp_path / "storage_a" / "dataset_statistics.json")
    for step in dl_cfg["preprocessor_chain"]["chain"]:
        if step["name"] == "TrajectoryProcessor":
            step["kwargs"]["stats_path"] = dl_cfg["stats_path"]
    ds_dummy = build_dataset(OmegaConf.create(dl_cfg), split="train")

    pa_cfg = OmegaConf.to_container(cfg_pa.dataloader, resolve=True)
    pa_cfg["dataset_dir"] = str(PROJECT_ROOT / "data" / "physicalai_av_lance")
    pa_cfg["stats_path"] = str(PROJECT_ROOT / "data" / "physicalai_av_lance" / "dataset_statistics.json")
    for step in pa_cfg["preprocessor_chain"]["chain"]:
        if step["name"] == "TrajectoryProcessor":
            step["kwargs"]["stats_path"] = pa_cfg["stats_path"]
    ds_pa = build_dataset(OmegaConf.create(pa_cfg), split="train")

    iter_ds = IterMixtureDataset(datasets=[ds_dummy, ds_pa], names=["dummy", "physicalai_av"])
    cfg.dataloader = {
        "type": "IterMixtureDataset",
        "weight_anneal_schedule": "linear",
        "datasets": {
            "dummy": {"weight_start": 0.5, "weight_end": 0.5},
            "physicalai_av": {"weight_start": 0.5, "weight_end": 0.5},
        },
    }

    acc = accelerate.Accelerator(mixed_precision="no")
    trainer = OpenWAMTrainer(cfg, accelerator=acc, dataset=iter_ds)
    trainer.train()

    assert trainer._active_sampler is not None
    assert trainer._active_sampler._consumed == 4 * 2  # 4 steps * batch_size 2
    run_dirs = [p for p in (tmp_path / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "checkpoint_step_4.safetensors").is_file()
