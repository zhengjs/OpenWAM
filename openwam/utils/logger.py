"""Unified rank-aware logging with preset domain file export for OpenWAM.

Public interface:
    - :func:`get_logger`: obtain a :class:`RankAwareLogger` (replacing ``logging.getLogger(__name__)``).
    - :func:`setup_logging`: configure root/console formatting and optional ``<log_dir>/<preset>.log`` sinks.
    - :func:`set_log_dir`: bind or switch the active log output directory (e.g. to a run's ``logs/`` subdir).
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

__all__ = [
    "PRESET_LOG_NAMES",
    "DEFAULT_LOG_FORMAT",
    "RankAwareLogger",
    "get_logger",
    "setup_logging",
    "set_log_dir",
]

#: Preset domain log files created under ``<output_dir>/logs/<name>.log``.
#: Extend this tuple (and ``_MODULE_LOG_ROUTING``) when adding new log categories.
PRESET_LOG_NAMES: Tuple[str, ...] = ("data", "model", "train")

_MODULE_LOG_ROUTING: Dict[str, str] = {
    "openwam.dataloader": "data",
    "openwam.model": "model",
    "openwam.train": "train",
}

DEFAULT_LOG_FORMAT = (
    "%(asctime)s [%(levelname)s][rank=%(rank)s][%(filename)s:%(lineno)d:%(funcName)s][%(name)s] %(message)s"
)

_LOCK = threading.RLock()
_LOG_DIR: Optional[Path] = None
_LOG_LEVEL: int = logging.INFO
_LOG_FORMAT: str = DEFAULT_LOG_FORMAT
_DOMAIN_HANDLERS: Dict[str, logging.Handler] = {}


def _get_rank() -> int:
    for key in ("RANK", "LOCAL_RANK"):
        val = os.environ.get(key)
        if val is not None:
            try:
                return int(val)
            except ValueError:
                pass
    return 0


def _parse_level(level: int | str) -> int:
    env_override = os.environ.get("OPENWAM_LOG_LEVEL")
    raw = env_override if env_override else level
    if isinstance(raw, int):
        return raw
    resolved = logging.getLevelName(str(raw).strip().upper())
    if isinstance(resolved, int):
        return resolved
    raise ValueError(f"Invalid log level: {raw!r}")


def _resolve_log_name(name: Optional[str], log_name: Optional[str]) -> Optional[str]:
    if log_name is not None:
        if log_name not in PRESET_LOG_NAMES:
            raise ValueError(f"Unknown preset log_name {log_name!r}; expected one of {PRESET_LOG_NAMES}")
        return log_name
    if name:
        for prefix, preset in _MODULE_LOG_ROUTING.items():
            if name == prefix or name.startswith(prefix + "."):
                return preset
    return None


class _RankFilter(logging.Filter):
    """Inject ``rank`` onto every log record so formatters never raise KeyError."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "rank"):
            record.rank = _get_rank()
        return True


class _StartupNoiseFilter(logging.Filter):
    """Suppress noisy compiler/NCCL probes on root logger while keeping warnings and errors."""

    _HIDDEN_PREFIXES = ("gcc -pthread ", "NCCL version ")

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.name == "root" and record.getMessage().startswith(self._HIDDEN_PREFIXES))


class _FlushingFileHandler(logging.FileHandler):
    """FileHandler that immediately flushes (and fsyncs) ERROR/FATAL records for crash traceability."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        if record.levelno >= logging.ERROR:
            self.flush()
            if self.stream is not None:
                try:
                    os.fsync(self.stream.fileno())
                except (OSError, ValueError):
                    pass


class _FlushingStreamHandler(logging.StreamHandler):
    """StreamHandler that immediately flushes ERROR/FATAL records."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        if record.levelno >= logging.ERROR:
            self.flush()


def _get_file_sink_logger(preset: str) -> logging.Logger:
    sink = logging.getLogger(f"_openwam_file.{preset}")
    sink.propagate = False
    sink.setLevel(_LOG_LEVEL)
    return sink


def _attach_preset_file_handler(preset: str, log_dir: Path, prev_dir: Optional[Path], migrate_existing: bool) -> None:
    target_path = log_dir / f"{preset}.log"
    sink = _get_file_sink_logger(preset)

    old_handler = _DOMAIN_HANDLERS.pop(preset, None)
    if old_handler is not None:
        old_handler.flush()
        sink.removeHandler(old_handler)
        old_handler.close()

    if migrate_existing and prev_dir is not None and prev_dir != log_dir and _get_rank() == 0:
        prev_path = prev_dir / f"{preset}.log"
        if prev_path.is_file() and prev_path.stat().st_size > 0 and not target_path.exists():
            shutil.copy2(prev_path, target_path)

    handler = _FlushingFileHandler(target_path, mode="a", encoding="utf-8")
    handler.setLevel(_LOG_LEVEL)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.addFilter(_RankFilter())
    sink.addHandler(handler)
    sink.setLevel(_LOG_LEVEL)
    _DOMAIN_HANDLERS[preset] = handler


class RankAwareLogger(logging.LoggerAdapter):
    """Logger adapter with rank-0 gating for DEBUG/INFO and optional preset file routing."""

    def __init__(self, logger: logging.Logger, *, log_name: Optional[str] = None):
        super().__init__(logger, {})
        self.log_name = log_name

    def log(
        self,
        level: int,
        msg,
        *args,
        stacklevel: int = 1,
        main_process_only: Optional[bool] = None,
        exc_info=None,
        stack_info: bool = False,
        extra: Optional[dict] = None,
        **kwargs,
    ) -> None:
        if not self.isEnabledFor(level):
            return
        gate = (level < logging.WARNING) if main_process_only is None else bool(main_process_only)
        if gate and _get_rank() != 0:
            return

        fn, lno, func, sinfo = self.logger.findCaller(stack_info=stack_info, stacklevel=stacklevel + 1)
        if exc_info and not isinstance(exc_info, tuple):
            exc_info = sys.exc_info()
        rec_extra = dict(extra) if extra else {}
        rec_extra.setdefault("rank", _get_rank())
        record = self.logger.makeRecord(
            self.logger.name,
            level,
            fn,
            lno,
            msg,
            args,
            exc_info,
            func=func,
            extra=rec_extra,
            sinfo=sinfo,
        )
        self.logger.handle(record)
        if self.log_name is not None and self.log_name in _DOMAIN_HANDLERS:
            _get_file_sink_logger(self.log_name).handle(record)

    def exception(self, msg, *args, exc_info=True, stacklevel: int = 1, **kwargs) -> None:
        self.log(logging.ERROR, msg, *args, exc_info=exc_info, stacklevel=stacklevel + 1, **kwargs)

    def fatal(self, msg, *args, stacklevel: int = 1, **kwargs) -> None:
        self.log(logging.CRITICAL, msg, *args, stacklevel=stacklevel + 1, **kwargs)


def get_logger(name: Optional[str] = None, *, log_name: Optional[str] = None) -> RankAwareLogger:
    """Return a rank-aware logger optionally routed to a preset log file (``data``/``model``/``train``)."""
    resolved = _resolve_log_name(name, log_name)
    return RankAwareLogger(logging.getLogger(name or "openwam"), log_name=resolved)


def set_log_dir(log_dir: str | os.PathLike[str], *, migrate_existing: bool = True) -> Path:
    """Create ``log_dir`` and attach per-preset flushing ``<preset>.log`` file handlers."""
    path = Path(log_dir)
    with _LOCK:
        prev_dir = _LOG_DIR
        path.mkdir(parents=True, exist_ok=True)
        for preset in PRESET_LOG_NAMES:
            _attach_preset_file_handler(preset, path, prev_dir, migrate_existing)
        globals()["_LOG_DIR"] = path
    return path


def setup_logging(
    level: int | str = "INFO",
    *,
    log_dir: Optional[str | os.PathLike[str]] = None,
    log_format: str = DEFAULT_LOG_FORMAT,
    filter_startup_noise: bool = False,
) -> None:
    """Configure root/``openwam`` logging format and optional preset log file export."""
    resolved_level = _parse_level(level)
    with _LOCK:
        globals()["_LOG_LEVEL"] = resolved_level
        globals()["_LOG_FORMAT"] = log_format

        root = logging.getLogger()
        root.setLevel(resolved_level)
        openwam_root = logging.getLogger("openwam")
        openwam_root.setLevel(resolved_level)

        formatter = logging.Formatter(log_format)
        rank_filter = _RankFilter()
        noise_filter = _StartupNoiseFilter() if filter_startup_noise else None

        if not root.handlers:
            stream_handler = _FlushingStreamHandler(sys.stdout)
            stream_handler.setLevel(resolved_level)
            root.addHandler(stream_handler)

        for handler in root.handlers:
            handler.setFormatter(formatter)
            if not any(isinstance(f, _RankFilter) for f in handler.filters):
                handler.addFilter(rank_filter)
            if noise_filter is not None and not any(isinstance(f, _StartupNoiseFilter) for f in handler.filters):
                handler.addFilter(noise_filter)

        if log_dir is not None:
            set_log_dir(log_dir, migrate_existing=False)
        elif _LOG_DIR is not None:
            for preset in PRESET_LOG_NAMES:
                _attach_preset_file_handler(preset, _LOG_DIR, None, False)
