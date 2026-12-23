"""Model presets, VRAM auto-optimization profiles, and AR parameter validation.

Targets SkyReels-V2 Diffusion Forcing checkpoints integrated into Hugging Face
``diffusers`` (``>= 0.34.0``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

TaskType = Literal["t2v", "i2v", "v2v"]
VRAMMode = Literal[
    "auto",
    "full_cuda",
    "cpu_offload",
    "quant_4bit_transformer",
    "quant_4bit_all",
    "sequential_offload",
]

VAE_TEMPORAL_SCALE = 4
SPATIAL_MULTIPLE = 16

DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG compression "
    "residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, "
    "deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, "
    "three legs, many people in the background, walking backwards"
)


@dataclass(frozen=True)
class ModelPreset:
    """Verified Hugging Face Diffusers checkpoint metadata for SkyReels-V2 DF."""

    key: str
    repo_id: str
    params_b: float
    default_height: int
    default_width: int
    default_fps: int = 24
    base_num_frames: int = 97
    license_name: str = "Skywork Community License"
    recommended_gpu: str = "Colab L4 (24GB) / A100 (40GB/80GB)"
    description: str = ""


MODEL_PRESETS: dict[str, ModelPreset] = {
    "1.3B-540P": ModelPreset(
        key="1.3B-540P",
        repo_id="Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers",
        params_b=1.3,
        default_height=544,
        default_width=960,
        default_fps=24,
        base_num_frames=97,
        recommended_gpu="Colab L4 (24GB) / A100 (40GB/80GB)",
        description="Lightweight 1.3B Diffusion-Forcing AR model. Fast iteration and long-video rollout on L4 24GB.",
    ),
    "14B-540P": ModelPreset(
        key="14B-540P",
        repo_id="Skywork/SkyReels-V2-DF-14B-540P-Diffusers",
        params_b=14.0,
        default_height=544,
        default_width=960,
        default_fps=24,
        base_num_frames=97,
        recommended_gpu="Colab A100 (40GB/80GB) or L4 (24GB + 4-bit NF4)",
        description="High-fidelity 14B Diffusion-Forcing AR model at 540P (544x960).",
    ),
    "14B-720P": ModelPreset(
        key="14B-720P",
        repo_id="Skywork/SkyReels-V2-DF-14B-720P-Diffusers",
        params_b=14.0,
        default_height=720,
        default_width=1280,
        default_fps=24,
        base_num_frames=97,
        recommended_gpu="Colab A100 (80GB) or A100 (40GB + 4-bit NF4)",
        description="Flagship 14B 720P (720x1280) Diffusion-Forcing AR model for cinema-grade long videos.",
    ),
}

TASK_DEFAULTS: dict[TaskType, dict[str, float]] = {
    "t2v": {"flow_shift": 8.0, "guidance_scale": 6.0},
    "i2v": {"flow_shift": 5.0, "guidance_scale": 5.0},
    "v2v": {"flow_shift": 5.0, "guidance_scale": 5.0},
}

FRAME_PRESETS: dict[str, dict[str, int | None | str]] = {
    "short_4s": {
        "label": "4 秒短片 (97 帧, 单窗口)",
        "num_frames": 97,
        "base_num_frames": 97,
        "overlap_history": None,
    },
    "medium_7s": {
        "label": "7.4 秒自回归续写 (177 帧, 2 窗口)",
        "num_frames": 177,
        "base_num_frames": 97,
        "overlap_history": 17,
    },
    "long_11s": {
        "label": "10.7 秒长视频 (257 帧, 3 窗口)",
        "num_frames": 257,
        "base_num_frames": 97,
        "overlap_history": 17,
    },
    "extended_14s": {
        "label": "14.0 秒超长视频 (337 帧, 4 窗口)",
        "num_frames": 337,
        "base_num_frames": 97,
        "overlap_history": 17,
    },
}


@dataclass(frozen=True)
class VRAMStrategy:
    """Resolved memory optimization settings for a target GPU and model."""

    name: str
    offload_mode: Literal["none", "model_cpu_offload", "sequential_cpu_offload"]
    quantize_components: tuple[str, ...] = ()
    enable_vae_tiling: bool = True
    notes: str = ""


def choose_vram_strategy(
    vram_gb: float,
    model_key: str,
    mode: VRAMMode = "auto",
) -> VRAMStrategy:
    """Select an appropriate memory and quantization strategy for Colab GPUs.

    Args:
        vram_gb: Total detected GPU VRAM in GiB (0.0 if CPU-only).
        model_key: Key in ``MODEL_PRESETS`` (e.g. ``"1.3B-540P"``, ``"14B-540P"``, ``"14B-720P"``).
        mode: ``"auto"`` or an explicit override.
    """
    if model_key not in MODEL_PRESETS:
        raise ValueError(
            f"Unknown model_key '{model_key}'. Expected one of: {list(MODEL_PRESETS.keys())}"
        )

    if mode == "full_cuda":
        return VRAMStrategy(
            name="full_cuda",
            offload_mode="none",
            quantize_components=(),
            enable_vae_tiling=True,
            notes="Full pipeline resident on GPU (fastest; requires high VRAM).",
        )
    if mode == "cpu_offload":
        return VRAMStrategy(
            name="cpu_offload",
            offload_mode="model_cpu_offload",
            quantize_components=(),
            enable_vae_tiling=True,
            notes="Model-level CPU offloading in BF16 with VAE tiling.",
        )
    if mode == "quant_4bit_transformer":
        return VRAMStrategy(
            name="quant_4bit_transformer",
            offload_mode="model_cpu_offload",
            quantize_components=("transformer",),
            enable_vae_tiling=True,
            notes="4-bit NF4 transformer + model CPU offloading + VAE tiling.",
        )
    if mode == "quant_4bit_all":
        return VRAMStrategy(
            name="quant_4bit_all",
            offload_mode="model_cpu_offload",
            quantize_components=("transformer", "text_encoder"),
            enable_vae_tiling=True,
            notes="4-bit NF4 transformer & text encoder + model CPU offloading + VAE tiling.",
        )
    if mode == "sequential_offload":
        return VRAMStrategy(
            name="sequential_offload",
            offload_mode="sequential_cpu_offload",
            quantize_components=(),
            enable_vae_tiling=True,
            notes="Sequential layer-wise CPU offloading (lowest VRAM, slowest).",
        )
    if mode != "auto":
        raise ValueError(f"Unsupported VRAM mode: {mode}")

    # Auto selection tuned for Colab Pro / Pro+ (L4 24GB, A100 40GB, A100 80GB)
    if model_key == "1.3B-540P":
        if vram_gb >= 50.0:
            return VRAMStrategy(
                name="full_cuda",
                offload_mode="none",
                quantize_components=(),
                enable_vae_tiling=True,
                notes="1.3B on >=50GB GPU (e.g. A100 80GB): full GPU residency for maximum speed.",
            )
        if vram_gb >= 18.0:
            return VRAMStrategy(
                name="cpu_offload",
                offload_mode="model_cpu_offload",
                quantize_components=(),
                enable_vae_tiling=True,
                notes="1.3B on 18-48GB GPU (L4 24GB / A100 40GB): BF16 + model CPU offload + VAE tiling (avoids UMT5+97f OOM).",
            )
        return VRAMStrategy(
            name="sequential_offload",
            offload_mode="sequential_cpu_offload",
            quantize_components=(),
            enable_vae_tiling=True,
            notes="1.3B on <18GB GPU (e.g. T4 15GB): sequential CPU offload + VAE tiling.",
        )

    if model_key == "14B-540P":
        if vram_gb >= 70.0:
            return VRAMStrategy(
                name="full_cuda",
                offload_mode="none",
                quantize_components=(),
                enable_vae_tiling=True,
                notes="14B-540P on 80GB GPU (A100 80GB): full GPU residency with VAE tiling.",
            )
        if vram_gb >= 36.0:
            return VRAMStrategy(
                name="cpu_offload",
                offload_mode="model_cpu_offload",
                quantize_components=(),
                enable_vae_tiling=True,
                notes="14B-540P on 40GB GPU (A100 40GB): BF16 + model CPU offload + VAE tiling.",
            )
        if vram_gb >= 20.0:
            return VRAMStrategy(
                name="quant_4bit_all",
                offload_mode="model_cpu_offload",
                quantize_components=("transformer", "text_encoder"),
                enable_vae_tiling=True,
                notes="14B-540P on 24GB GPU (L4): 4-bit NF4 (transformer + text_encoder) + CPU offload.",
            )
        return VRAMStrategy(
            name="quant_4bit_all",
            offload_mode="sequential_cpu_offload",
            quantize_components=("transformer", "text_encoder"),
            enable_vae_tiling=True,
            notes="Warning: <20GB VRAM is below recommended minimum for 14B; using 4-bit + sequential offload.",
        )

    # 14B-720P
    if vram_gb >= 70.0:
        return VRAMStrategy(
            name="cpu_offload",
            offload_mode="model_cpu_offload",
            quantize_components=(),
            enable_vae_tiling=True,
            notes="14B-720P on 80GB GPU (A100 80GB): BF16 + model CPU offload + VAE tiling for long-video headroom.",
        )
    if vram_gb >= 36.0:
        return VRAMStrategy(
            name="quant_4bit_transformer",
            offload_mode="model_cpu_offload",
            quantize_components=("transformer",),
            enable_vae_tiling=True,
            notes="14B-720P on 40GB GPU (A100 40GB): 4-bit NF4 transformer + CPU offload + VAE tiling.",
        )
    if vram_gb >= 20.0:
        return VRAMStrategy(
            name="quant_4bit_all",
            offload_mode="model_cpu_offload",
            quantize_components=("transformer", "text_encoder"),
            enable_vae_tiling=True,
            notes="14B-720P on 24GB GPU (L4): 4-bit NF4 (transformer + text_encoder) + CPU offload (slower).",
        )
    return VRAMStrategy(
        name="quant_4bit_all",
        offload_mode="sequential_cpu_offload",
        quantize_components=("transformer", "text_encoder"),
        enable_vae_tiling=True,
        notes="Warning: 14B-720P on <20GB VRAM may OOM; recommend 1.3B-540P or A100.",
    )


@dataclass
class ARGenerationParams:
    """Validated parameters for SkyReels-V2 Diffusion Forcing generation."""

    height: int
    width: int
    num_frames: int
    base_num_frames: int
    num_inference_steps: int
    guidance_scale: float
    flow_shift: float
    ar_step: int
    causal_block_size: int
    overlap_history: int | None
    addnoise_condition: int
    fps: int = 24
    warnings: list[str] = field(default_factory=list)

    @property
    def num_latent_frames(self) -> int:
        return (self.num_frames - 1) // VAE_TEMPORAL_SCALE + 1

    @property
    def base_num_latent_frames(self) -> int:
        return (self.base_num_frames - 1) // VAE_TEMPORAL_SCALE + 1

    @property
    def estimated_duration_sec(self) -> float:
        return round(self.num_frames / max(self.fps, 1), 2)


def _align_to_multiple(value: int, multiple: int, minimum: int) -> int:
    aligned = max(minimum, int(round(value / multiple) * multiple))
    return aligned


def _frames_to_latents(num_frames: int) -> int:
    return (num_frames - 1) // VAE_TEMPORAL_SCALE + 1


def _latents_to_frames(num_latents: int) -> int:
    return (num_latents - 1) * VAE_TEMPORAL_SCALE + 1


def validate_ar_params(
    *,
    height: int = 544,
    width: int = 960,
    num_frames: int = 97,
    base_num_frames: int = 97,
    num_inference_steps: int = 30,
    guidance_scale: float | None = None,
    flow_shift: float | None = None,
    task: TaskType = "t2v",
    ar_step: int = 5,
    causal_block_size: int = 5,
    overlap_history: int | None = None,
    addnoise_condition: int = 20,
    fps: int = 24,
    auto_fix: bool = True,
) -> ARGenerationParams:
    """Validate and (optionally) auto-adjust Diffusion Forcing AR parameters.

    Prevents common runtime ``ValueError`` failures in
    ``SkyReelsV2DiffusionForcingPipeline``:
    - Spatial dimensions must be multiples of 16.
    - Frame counts must satisfy ``(frames - 1) % 4 == 0`` for the 3D Wan VAE.
    - In asynchronous mode (``ar_step > 0``), latent frame counts must be
      divisible by ``causal_block_size``.
    - When generating long videos (``num_frames > base_num_frames``) in
      asynchronous mode, ``ar_step >= ceil(num_inference_steps / base_num_blocks)``.
    """
    if task not in TASK_DEFAULTS:
        raise ValueError(f"Unknown task '{task}'. Expected one of: {list(TASK_DEFAULTS.keys())}")
    if num_inference_steps < 1:
        raise ValueError("num_inference_steps must be >= 1")
    if ar_step < 0:
        raise ValueError("ar_step must be >= 0 (0 = synchronous mode)")
    if causal_block_size < 1:
        raise ValueError("causal_block_size must be >= 1")

    warnings_list: list[str] = []

    defaults = TASK_DEFAULTS[task]
    eff_guidance = defaults["guidance_scale"] if guidance_scale is None else float(guidance_scale)
    eff_flow_shift = defaults["flow_shift"] if flow_shift is None else float(flow_shift)

    # 1. Spatial alignment (multiple of 16)
    if height % SPATIAL_MULTIPLE != 0 or width % SPATIAL_MULTIPLE != 0:
        if not auto_fix:
            raise ValueError(
                f"height ({height}) and width ({width}) must be multiples of {SPATIAL_MULTIPLE}."
            )
        new_h = _align_to_multiple(height, SPATIAL_MULTIPLE, 256)
        new_w = _align_to_multiple(width, SPATIAL_MULTIPLE, 256)
        warnings_list.append(
            f"Adjusted resolution from {height}x{width} to {new_h}x{new_w} (multiple of {SPATIAL_MULTIPLE})."
        )
        height, width = new_h, new_w

    # 2. Synchronous vs Asynchronous mode setup
    eff_block_size = causal_block_size
    if ar_step == 0:
        if eff_block_size != 1:
            if not auto_fix:
                raise ValueError("In synchronous mode (ar_step=0), causal_block_size must be 1.")
            warnings_list.append(
                f"Synchronous mode (ar_step=0): set causal_block_size from {eff_block_size} to 1."
            )
            eff_block_size = 1

    # 3. Validate base_num_frames temporal & causal block alignment
    if (base_num_frames - 1) % VAE_TEMPORAL_SCALE != 0:
        if not auto_fix:
            raise ValueError(
                f"base_num_frames ({base_num_frames}) must satisfy (frames - 1) % 4 == 0."
            )
        fixed_base = _latents_to_frames(max(1, round((base_num_frames - 1) / VAE_TEMPORAL_SCALE) + 1))
        warnings_list.append(
            f"Aligned base_num_frames from {base_num_frames} to {fixed_base} for 4x temporal VAE."
        )
        base_num_frames = fixed_base

    base_latents = _frames_to_latents(base_num_frames)
    if ar_step > 0 and base_latents % eff_block_size != 0:
        if not auto_fix:
            raise ValueError(
                f"base_num_latent_frames ({base_latents}) must be divisible by "
                f"causal_block_size ({eff_block_size}) in asynchronous AR mode."
            )
        aligned_base_latents = max(
            eff_block_size, math.ceil(base_latents / eff_block_size) * eff_block_size
        )
        fixed_base = _latents_to_frames(aligned_base_latents)
        warnings_list.append(
            f"Aligned base_num_frames from {base_num_frames} ({base_latents} latents) to "
            f"{fixed_base} ({aligned_base_latents} latents) to match causal_block_size={eff_block_size}."
        )
        base_num_frames = fixed_base
        base_latents = aligned_base_latents

    # 4. Validate num_frames temporal & causal block alignment
    if num_frames < base_num_frames and task != "v2v":
        # Allow shorter single-window generation as long as latent alignment holds,
        # but clamp base_num_frames <= num_frames? No, SkyReels uses base_num_frames as window cap.
        pass

    if (num_frames - 1) % VAE_TEMPORAL_SCALE != 0:
        if not auto_fix:
            raise ValueError(f"num_frames ({num_frames}) must satisfy (frames - 1) % 4 == 0.")
        fixed_nf = _latents_to_frames(max(1, math.ceil((num_frames - 1) / VAE_TEMPORAL_SCALE) + 1))
        warnings_list.append(
            f"Aligned num_frames from {num_frames} to {fixed_nf} for 4x temporal VAE."
        )
        num_frames = fixed_nf

    num_latents = _frames_to_latents(num_frames)
    if ar_step > 0 and num_latents % eff_block_size != 0:
        if not auto_fix:
            raise ValueError(
                f"num_latent_frames ({num_latents}) must be divisible by "
                f"causal_block_size ({eff_block_size}) in asynchronous AR mode."
            )
        aligned_num_latents = max(
            eff_block_size, math.ceil(num_latents / eff_block_size) * eff_block_size
        )
        fixed_nf = _latents_to_frames(aligned_num_latents)
        warnings_list.append(
            f"Aligned num_frames from {num_frames} ({num_latents} latents) to "
            f"{fixed_nf} ({aligned_num_latents} latents) to match causal_block_size={eff_block_size}."
        )
        num_frames = fixed_nf
        num_latents = aligned_num_latents

    # 5. Long-video sliding window overlap_history & minimum ar_step check
    eff_overlap = overlap_history
    is_long_video = num_frames > base_num_frames or task == "v2v"

    if is_long_video and eff_overlap is None:
        # Default to 17 frames (5 latents = 1 causal block when causal_block_size=5)
        default_overlap_latents = eff_block_size if ar_step > 0 else 5
        eff_overlap = _latents_to_frames(default_overlap_latents)
        warnings_list.append(
            f"Long/V2V generation enabled: set overlap_history={eff_overlap} frames "
            f"({default_overlap_latents} latents) for smooth cross-window transitions."
        )

    if eff_overlap is not None:
        if eff_overlap >= base_num_frames:
            raise ValueError(
                f"overlap_history ({eff_overlap}) must be smaller than base_num_frames ({base_num_frames})."
            )
        if (eff_overlap - 1) % VAE_TEMPORAL_SCALE != 0:
            if not auto_fix:
                raise ValueError(
                    f"overlap_history ({eff_overlap}) must satisfy (overlap_history - 1) % 4 == 0."
                )
            fixed_ov = _latents_to_frames(max(1, round((eff_overlap - 1) / VAE_TEMPORAL_SCALE) + 1))
            warnings_list.append(
                f"Aligned overlap_history from {eff_overlap} to {fixed_ov} for 4x temporal VAE."
            )
            eff_overlap = fixed_ov
        ov_latents = _frames_to_latents(eff_overlap)
        if ar_step > 0 and ov_latents % eff_block_size != 0:
            if not auto_fix:
                raise ValueError(
                    f"overlap_history latents ({ov_latents}) must be divisible by causal_block_size ({eff_block_size})."
                )
            aligned_ov_latents = max(
                eff_block_size, math.ceil(ov_latents / eff_block_size) * eff_block_size
            )
            if aligned_ov_latents >= base_latents:
                aligned_ov_latents = eff_block_size
            fixed_ov = _latents_to_frames(aligned_ov_latents)
            warnings_list.append(
                f"Aligned overlap_history from {eff_overlap} to {fixed_ov} to match causal_block_size={eff_block_size}."
            )
            eff_overlap = fixed_ov

    # 6. Diffusers asynchronous ar_step lower-bound guard for multi-window rollouts:
    #    if base_num_blocks < num_blocks: ar_step >= ceil(num_inference_steps / base_num_blocks)
    eff_ar_step = ar_step
    if eff_ar_step > 0:
        base_num_blocks = base_latents // eff_block_size
        num_blocks = num_latents // eff_block_size
        if base_num_blocks < num_blocks:
            min_ar_step = math.ceil(num_inference_steps / base_num_blocks)
            if eff_ar_step < min_ar_step:
                if not auto_fix:
                    raise ValueError(
                        f"`ar_step` ({eff_ar_step}) must be at least {min_ar_step} for "
                        f"num_inference_steps={num_inference_steps}, base_num_blocks={base_num_blocks}."
                    )
                warnings_list.append(
                    f"Increased ar_step from {eff_ar_step} to {min_ar_step} to satisfy "
                    f"Diffusers multi-window constraint: ceil({num_inference_steps} / {base_num_blocks}) = {min_ar_step}."
                )
                eff_ar_step = min_ar_step

    return ARGenerationParams(
        height=height,
        width=width,
        num_frames=num_frames,
        base_num_frames=base_num_frames,
        num_inference_steps=num_inference_steps,
        guidance_scale=eff_guidance,
        flow_shift=eff_flow_shift,
        ar_step=eff_ar_step,
        causal_block_size=eff_block_size,
        overlap_history=eff_overlap,
        addnoise_condition=addnoise_condition,
        fps=fps,
        warnings=warnings_list,
    )
