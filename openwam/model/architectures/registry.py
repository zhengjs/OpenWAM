"""Architecture registry.

Provides a decorator-based registration pattern for discovering and
instantiating architectures from configuration.

Registry keys ARE the class names (one per concrete architecture class):
    DualSystemCrossAttnArchitecture
    DualSystemSelfAttnArchitecture
    DualSystemIDMArchitecture
    SingleSystemVanillaArchitecture
    SingleSystemMoEArchitecture
    TriSystemJointSelfAttnArchitecture
    VLASystemArchitecture

Configs select an architecture directly via ``model.architecture.name``;
any architecture-specific preset/variant (such as ``VLASystemArchitecture``'s
``variant``) is passed as a normal constructor parameter.

Usage:
    @register_architecture("DualSystemCrossAttnArchitecture")
    class DualSystemCrossAttnArchitecture(BaseWAMArchitecture):
        ...

    arch = build_architecture("DualSystemCrossAttnArchitecture", cfg)
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, Type

from openwam.model.architectures.base import BaseArchitecture

ARCHITECTURE_REGISTRY: Dict[str, Type[BaseArchitecture]] = {}
ARCHITECTURE_SUPPORT: Dict[str, "ArchitectureSupport"] = {}


@dataclass(frozen=True)
class ArchitectureSupport:
    """Support metadata for a registered architecture."""

    status: str
    note: str = ""

    @property
    def supported(self) -> bool:
        return self.status == "supported"


@dataclass(frozen=True)
class ResolvedArchitectureConfig:
    """Resolved architecture build input shared by training and deployment."""

    registry_name: str
    params: dict


def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def resolve_architecture_config(
    model_cfg, *, video_dim: int = 0, num_dit_layers: int | None = None
) -> ResolvedArchitectureConfig:
    """Resolve model config into a single architecture build payload.

    ``model_cfg.architecture.name`` must be a registered architecture class name.
    ``video_dim`` and ``num_dit_layers`` are optional — when omitted the
    architecture derives them from ``self.video_backbone`` at init time.
    """
    arch_cfg = getattr(model_cfg, "architecture", {}) or {}
    action_cfg = getattr(model_cfg, "action_backbone", {}) or {}

    registry_name = _cfg_get(arch_cfg, "name", None)
    if not registry_name or registry_name not in ARCHITECTURE_REGISTRY:
        available = ", ".join(sorted(ARCHITECTURE_REGISTRY.keys()))
        raise KeyError(
            f"Unknown or missing architecture name {registry_name!r}. Available: {available}"
        )

    params = {k: v for k, v in arch_cfg.items() if k != "name"}
    if action_cfg:
        # ``text_dim`` is architecture-owned (raw context shared by both streams);
        # ``variant`` belongs to action_backbone selection, not the architecture.
        _non_arch = {"text_dim", "variant"}
        params.update({k: v for k, v in action_cfg.items() if k not in _non_arch})

    vb_cfg = getattr(model_cfg, "video_backbone", None)
    if vb_cfg is not None:
        params["video_backbone"] = vb_cfg
    vlm_cfg = getattr(model_cfg, "vlm_backbone", None)
    if vlm_cfg is not None:
        params["vlm_backbone"] = vlm_cfg
    if video_dim:
        params["video_dim"] = video_dim
    if num_dit_layers is not None:
        params.setdefault("num_dit_layers", int(num_dit_layers))

    return ResolvedArchitectureConfig(registry_name=registry_name, params=params)


def register_architecture(
    name: str,
    *,
    status: str = "supported",
    note: str = "",
):
    """Decorator to register an architecture class under its class name.

    Args:
        name: Registry key (e.g. ``"DualSystemCrossAttnArchitecture"``).
        status: ``"supported"`` or ``"experimental"``.
        note: Human-readable note.
    """

    def decorator(cls: Type[BaseArchitecture]):
        if name in ARCHITECTURE_REGISTRY:
            raise ValueError(f"Architecture '{name}' already registered")
        if status not in {"supported", "experimental"}:
            raise ValueError(f"Unsupported architecture status '{status}'")
        ARCHITECTURE_REGISTRY[name] = cls
        ARCHITECTURE_SUPPORT[name] = ArchitectureSupport(status=status, note=note)
        return cls

    return decorator


def get_architecture_support(name: str) -> ArchitectureSupport:
    """Return support metadata for a registered architecture."""
    if name not in ARCHITECTURE_SUPPORT:
        available = ", ".join(sorted(ARCHITECTURE_SUPPORT.keys()))
        raise KeyError(f"Unknown architecture '{name}'. Available: {available}")
    return ARCHITECTURE_SUPPORT[name]


def list_supported_architectures() -> tuple[str, ...]:
    """List architecture names that are part of the supported matrix."""
    return tuple(name for name in sorted(ARCHITECTURE_REGISTRY.keys()) if ARCHITECTURE_SUPPORT[name].supported)


def build_architecture(name: str, cfg=None, *, allow_experimental: bool = False) -> BaseArchitecture:
    """Instantiate a registered architecture by registry key.

    Parameters:
        name: Registry key (e.g. ``"DualSystemCrossAttnArchitecture"``).
        cfg: Configuration object passed to the architecture constructor.
        allow_experimental: If False, refuse architectures marked experimental.
    """
    if name not in ARCHITECTURE_REGISTRY:
        available = ", ".join(sorted(ARCHITECTURE_REGISTRY.keys()))
        raise KeyError(f"Unknown architecture '{name}'. Available: {available}")
    support = ARCHITECTURE_SUPPORT[name]
    if not support.supported and not allow_experimental:
        detail = f" {support.note}" if support.note else ""
        raise NotImplementedError(
            f"Architecture '{name}' is experimental and not part of the supported OpenWAM matrix.{detail}"
        )

    cfg_out = deepcopy(cfg) if isinstance(cfg, dict) else cfg
    return ARCHITECTURE_REGISTRY[name](cfg=cfg_out)
