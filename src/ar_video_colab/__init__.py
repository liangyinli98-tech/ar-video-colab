"""Open-source Google Colab toolkit for Autoregressive (AR) Video Generation."""

from ar_video_colab.config import (
    DEFAULT_NEGATIVE_PROMPT,
    FRAME_PRESETS,
    MODEL_PRESETS,
    TASK_DEFAULTS,
    ARGenerationParams,
    ModelPreset,
    VRAMStrategy,
    choose_vram_strategy,
    validate_ar_params,
)
from ar_video_colab.models_registry import (
    AR_BACKENDS,
    ARBackendSpec,
    build_external_setup_commands,
    get_backend,
    list_backends,
)

__all__ = [
    "AR_BACKENDS",
    "ARBackendSpec",
    "ARGenerationParams",
    "DEFAULT_NEGATIVE_PROMPT",
    "FRAME_PRESETS",
    "MODEL_PRESETS",
    "ModelPreset",
    "TASK_DEFAULTS",
    "VRAMStrategy",
    "build_external_setup_commands",
    "choose_vram_strategy",
    "get_backend",
    "list_backends",
    "validate_ar_params",
]

__version__ = "0.1.0"
