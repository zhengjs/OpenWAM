# Import architecture packages to trigger @register_architecture decorators
from openwam.model import architectures  # noqa: F401
from openwam.model.action_backbone.separate_action_dit import ActionDiT, ActionDiTState
from openwam.model.action_backbone.shared_action_backbone import SharedMoEActionBackbone
from openwam.model.architectures import (
    ARCHITECTURE_REGISTRY,
    ARCHITECTURE_SUPPORT,
    ActionState,
    BaseArchitecture,
    BaseVLAArchitecture,
    BaseWAMArchitecture,
    build_architecture,
    get_architecture_support,
    list_supported_architectures,
    resolve_architecture_config,
)

__all__ = [
    "ActionDiT",
    "ActionDiTState",
    "SharedMoEActionBackbone",
    "BaseArchitecture",
    "BaseVLAArchitecture",
    "BaseWAMArchitecture",
    "ActionState",
    "ARCHITECTURE_REGISTRY",
    "ARCHITECTURE_SUPPORT",
    "build_architecture",
    "get_architecture_support",
    "list_supported_architectures",
    "resolve_architecture_config",
]
