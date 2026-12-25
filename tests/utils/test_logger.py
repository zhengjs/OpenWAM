"""Unit tests for openwam.utils.logger."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path

import pytest

from openwam.utils import logger as logger_mod
from openwam.utils.logger import PRESET_LOG_NAMES, get_logger, set_log_dir, setup_logging


@pytest.fixture(autouse=True)
def _reset_logger_state():
    """Keep root and domain file handlers isolated across tests."""
    root = logging.getLogger()
    orig_handlers = list(root.handlers)
    orig_level = root.level
    yield
    with logger_mod._LOCK:
        for preset, handler in list(logger_mod._DOMAIN_HANDLERS.items()):
            sink = logging.getLogger(f"_openwam_file.{preset}")
            sink.removeHandler(handler)
            handler.close()
        logger_mod._DOMAIN_HANDLERS.clear()
        logger_mod._LOG_DIR = None
    for h in list(root.handlers):
        if h not in orig_handlers:
            root.removeHandler(h)
            h.close()
    root.setLevel(orig_level)


def test_preset_log_names_and_auto_routing(tmp_path):
    assert set(("data", "model", "train")).issubset(set(PRESET_LOG_NAMES))
    log_dir = tmp_path / "run_out" / "logs"
    setup_logging(level="INFO", log_dir=log_dir)

    data_log = get_logger("openwam.dataloader.dummy_ds")
    model_log = get_logger("openwam.model.vla.base_vla")
    train_log = get_logger("openwam.train.trainer")
    explicit_log = get_logger("scripts.train", log_name="train")

    data_log.info("data msg")
    model_log.info("model msg")
    train_log.info("train msg")
    explicit_log.info("script msg")

    assert (log_dir / "data.log").read_text(encoding="utf-8").count("data msg") == 1
    assert "model msg" not in (log_dir / "data.log").read_text(encoding="utf-8")
    assert (log_dir / "model.log").read_text(encoding="utf-8").count("model msg") == 1
    train_txt = (log_dir / "train.log").read_text(encoding="utf-8")
    assert "train msg" in train_txt and "script msg" in train_txt

    with pytest.raises(ValueError, match="Unknown preset log_name"):
        get_logger("x", log_name="unknown_domain")


def test_log_format_includes_caller_file_line_and_function(tmp_path):
    log_dir = tmp_path / "logs"
    setup_logging(level="DEBUG", log_dir=log_dir)
    log = get_logger("openwam.model.test_caller")

    def _emit_all():
        lno_info = inspect.currentframe().f_lineno + 1
        log.info("info check")
        lno_fatal = inspect.currentframe().f_lineno + 1
        log.fatal("fatal check")
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            lno_exc = inspect.currentframe().f_lineno + 1
            log.exception("exc check")
        return lno_info, lno_fatal, lno_exc

    lno_info, lno_fatal, lno_exc = _emit_all()
    txt = (log_dir / "model.log").read_text(encoding="utf-8")
    assert f"[test_logger.py:{lno_info}:_emit_all][openwam.model.test_caller] info check" in txt
    assert f"[CRITICAL][rank=0][test_logger.py:{lno_fatal}:_emit_all][openwam.model.test_caller] fatal check" in txt
    assert f"[ERROR][rank=0][test_logger.py:{lno_exc}:_emit_all][openwam.model.test_caller] exc check" in txt
    assert "RuntimeError: boom" in txt


def test_error_and_fatal_flush_immediately(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    setup_logging(level="INFO", log_dir=log_dir)
    log = get_logger("openwam.model.flush_test")

    fsync_fds = []
    orig_fsync = logger_mod.os.fsync
    monkeypatch.setattr(logger_mod.os, "fsync", lambda fd: (fsync_fds.append(fd), orig_fsync(fd))[1])

    log.info("normal info")
    assert len(fsync_fds) == 0

    log.error("immediate error")
    assert len(fsync_fds) == 1

    log.fatal("immediate fatal")
    assert len(fsync_fds) == 2

    # Readable immediately from disk before closing handler
    disk_txt = Path(log_dir / "model.log").read_text(encoding="utf-8")
    assert "immediate error" in disk_txt and "immediate fatal" in disk_txt


def test_rank_gating_and_log_dir_migration(tmp_path, monkeypatch):
    early_dir = tmp_path / "early" / "logs"
    run_dir = tmp_path / "ckpt_run" / "logs"
    setup_logging(level="INFO", log_dir=early_dir)

    log = get_logger("openwam.train.rank_test")
    monkeypatch.setenv("RANK", "0")
    log.info("rank0 startup")

    monkeypatch.setenv("RANK", "2")
    log.info("rank2 info suppressed")
    log.info("rank2 info forced", main_process_only=False)
    log.warning("rank2 warn visible")
    log.error("rank2 error visible")

    early_txt = (early_dir / "train.log").read_text(encoding="utf-8")
    assert "rank0 startup" in early_txt
    assert "rank2 info suppressed" not in early_txt
    assert "[rank=2]" in early_txt and "rank2 info forced" in early_txt
    assert "rank2 warn visible" in early_txt
    assert "rank2 error visible" in early_txt

    monkeypatch.setenv("RANK", "0")
    set_log_dir(run_dir, migrate_existing=True)
    log.info("post migrate")

    run_txt = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "rank0 startup" in run_txt
    assert "rank2 error visible" in run_txt
    assert "post migrate" in run_txt
