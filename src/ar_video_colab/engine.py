"""Inference engine wrapping SkyReels-V2 Diffusion Forcing pipelines for Colab."""

from __future__ import annotations

import gc
import inspect
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ar_video_colab.config import (
    DEFAULT_NEGATIVE_PROMPT,
    MODEL_PRESETS,
    ARGenerationParams,
    TaskType,
    VRAMMode,
    VRAMStrategy,
    choose_vram_strategy,
    validate_ar_params,
)

if TYPE_CHECKING:
    from PIL import Image


@dataclass(frozen=True)
class HardwareInfo:
    """Detected GPU and host memory environment."""

    cuda_available: bool
    gpu_name: str
    vram_gb: float
    ram_gb: float
    bf16_supported: bool


def detect_hardware() -> HardwareInfo:
    """Inspect CUDA GPU, VRAM, host RAM, and BF16 capability."""
    ram_gb = 0.0
    try:
        import psutil

        ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 1)
            bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
            return HardwareInfo(
                cuda_available=True,
                gpu_name=props.name,
                vram_gb=vram_gb,
                ram_gb=ram_gb,
                bf16_supported=bf16,
            )
    except Exception:
        pass

    return HardwareInfo(
        cuda_available=False,
        gpu_name="CPU (No CUDA GPU detected)",
        vram_gb=0.0,
        ram_gb=ram_gb,
        bf16_supported=False,
    )


def resize_image_for_video(image: Image.Image, width: int, height: int) -> Image.Image:
    """Center-crop and resize a conditioning image cleanly to ``(width, height)``."""
    from PIL import Image as PILImage
    from PIL import ImageOps

    rgb = image.convert("RGB")
    return ImageOps.fit(rgb, (width, height), method=PILImage.Resampling.LANCZOS)


def _filter_supported_kwargs(callable_obj: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Pass only arguments accepted by the installed ``diffusers`` pipeline signature."""
    sig = inspect.signature(callable_obj)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


@dataclass
class GenerationResult:
    """Structured output returned after video generation."""

    output_path: str
    task: TaskType
    model_key: str
    repo_id: str
    seed: int
    elapsed_sec: float
    peak_vram_gb: float
    params: ARGenerationParams
    vram_strategy: VRAMStrategy


class ARVideoEngine:
    """Colab-friendly manager for SkyReels-V2 Autoregressive Diffusion Forcing.

    Automatically handles:
    - Hardware detection and VRAM strategy selection (L4 24GB, A100 40GB/80GB).
    - Optional 4-bit NF4 quantization via ``PipelineQuantizationConfig``.
    - Float32 Wan 3D VAE with tiling enabled (safe against bfloat16 decode artifacts).
    - Switching cleanly between T2V, I2V, and V2V pipelines without leaking GPU memory.
    """

    def __init__(
        self,
        model_key: str = "1.3B-540P",
        vram_mode: VRAMMode = "auto",
        hf_token: str | None = None,
    ) -> None:
        if model_key not in MODEL_PRESETS:
            raise ValueError(
                f"Unknown model_key '{model_key}'. Choose from: {list(MODEL_PRESETS.keys())}"
            )
        self.model_key = model_key
        self.preset = MODEL_PRESETS[model_key]
        self.vram_mode: VRAMMode = vram_mode
        self.hf_token = hf_token
        self.hardware = detect_hardware()
        self.strategy = choose_vram_strategy(
            vram_gb=self.hardware.vram_gb,
            model_key=model_key,
            mode=vram_mode,
        )
        self._pipe: Any = None
        self._loaded_task: TaskType | None = None
        self._loaded_lora: str | None = None

    def unload(self) -> None:
        """Release the currently loaded pipeline and reclaim CUDA VRAM."""
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            self._loaded_task = None
            self._loaded_lora = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def load_pipeline(self, task: TaskType = "t2v", flow_shift: float | None = None) -> Any:
        """Load (or reuse) the SkyReels-V2 Diffusion Forcing pipeline for ``task``."""
        import torch
        from diffusers import (
            AutoencoderKLWan,
            SkyReelsV2DiffusionForcingImageToVideoPipeline,
            SkyReelsV2DiffusionForcingPipeline,
            SkyReelsV2DiffusionForcingVideoToVideoPipeline,
            UniPCMultistepScheduler,
        )

        if not self.hardware.cuda_available:
            raise RuntimeError(
                "No CUDA GPU detected. In Google Colab, go to "
                "Runtime -> Change runtime type -> Select L4 or A100 GPU."
            )

        if self._pipe is not None and self._loaded_task == task:
            if flow_shift is not None:
                self._pipe.scheduler = UniPCMultistepScheduler.from_config(
                    self._pipe.scheduler.config, flow_shift=flow_shift
                )
            return self._pipe

        # Free previous pipeline before loading a different task class
        self.unload()

        pipeline_cls_map = {
            "t2v": SkyReelsV2DiffusionForcingPipeline,
            "i2v": SkyReelsV2DiffusionForcingImageToVideoPipeline,
            "v2v": SkyReelsV2DiffusionForcingVideoToVideoPipeline,
        }
        pipeline_cls = pipeline_cls_map[task]
        compute_dtype = torch.bfloat16 if self.hardware.bf16_supported else torch.float16

        vae = AutoencoderKLWan.from_pretrained(
            self.preset.repo_id,
            subfolder="vae",
            torch_dtype=torch.float32,
            token=self.hf_token,
        )
        if self.strategy.enable_vae_tiling and hasattr(vae, "enable_tiling"):
            vae.enable_tiling()

        load_kwargs: dict[str, Any] = {
            "vae": vae,
            "torch_dtype": compute_dtype,
            "token": self.hf_token,
        }

        if self.strategy.quantize_components:
            from diffusers.quantizers import PipelineQuantizationConfig

            load_kwargs["quantization_config"] = PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit",
                quant_kwargs={
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": compute_dtype,
                },
                components_to_quantize=list(self.strategy.quantize_components),
            )

        pipe = pipeline_cls.from_pretrained(self.preset.repo_id, **load_kwargs)

        eff_flow_shift = flow_shift if flow_shift is not None else (8.0 if task == "t2v" else 5.0)
        pipe.scheduler = UniPCMultistepScheduler.from_config(
            pipe.scheduler.config, flow_shift=eff_flow_shift
        )

        if self.strategy.offload_mode == "none":
            pipe.to("cuda")
        elif self.strategy.offload_mode == "model_cpu_offload":
            pipe.enable_model_cpu_offload()
        elif self.strategy.offload_mode == "sequential_cpu_offload":
            pipe.enable_sequential_cpu_offload()

        self._pipe = pipe
        self._loaded_task = task
        return pipe

    def generate(
        self,
        *,
        prompt: str,
        output_path: str | Path = "outputs/ar_video.mp4",
        task: TaskType = "t2v",
        image: Image.Image | str | Path | None = None,
        video: list[Image.Image] | str | Path | None = None,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        height: int | None = None,
        width: int | None = None,
        num_frames: int = 97,
        base_num_frames: int | None = None,
        num_inference_steps: int = 30,
        guidance_scale: float | None = None,
        flow_shift: float | None = None,
        ar_step: int = 5,
        causal_block_size: int = 5,
        overlap_history: int | None = None,
        addnoise_condition: int = 20,
        fps: int | None = None,
        quality: int = 8,
        seed: int = 42,
        lora_path: str | Path | None = None,
        lora_weight_name: str | None = None,
        lora_scale: float = 1.0,
        auto_fix_params: bool = True,
    ) -> GenerationResult:
        """Generate an autoregressive video (T2V, I2V, or V2V extension) and save as MP4."""
        import torch
        from diffusers.utils import export_to_video, load_image, load_video

        params = validate_ar_params(
            height=height or self.preset.default_height,
            width=width or self.preset.default_width,
            num_frames=num_frames,
            base_num_frames=base_num_frames or self.preset.base_num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            flow_shift=flow_shift,
            task=task,
            ar_step=ar_step,
            causal_block_size=causal_block_size,
            overlap_history=overlap_history,
            addnoise_condition=addnoise_condition,
            fps=fps or self.preset.default_fps,
            auto_fix=auto_fix_params,
        )

        pipe = self.load_pipeline(task=task, flow_shift=params.flow_shift)

        # Optional PEFT LoRA adapter loading/unloading
        norm_lora = str(lora_path) if lora_path else None
        if norm_lora != self._loaded_lora:
            if self._loaded_lora is not None and hasattr(pipe, "unload_lora_weights"):
                pipe.unload_lora_weights()
                self._loaded_lora = None
            if norm_lora is not None and hasattr(pipe, "load_lora_weights"):
                lora_kwargs: dict[str, Any] = {}
                if lora_weight_name:
                    lora_kwargs["weight_name"] = lora_weight_name
                pipe.load_lora_weights(norm_lora, **lora_kwargs)
                self._loaded_lora = norm_lora

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "height": params.height,
            "width": params.width,
            "num_frames": params.num_frames,
            "base_num_frames": params.base_num_frames,
            "num_inference_steps": params.num_inference_steps,
            "guidance_scale": params.guidance_scale,
            "ar_step": params.ar_step,
            "causal_block_size": params.causal_block_size,
            "overlap_history": params.overlap_history,
            "addnoise_condition": params.addnoise_condition,
            "generator": torch.Generator(device="cpu").manual_seed(int(seed)),
        }
        if norm_lora is not None:
            call_kwargs["joint_attention_kwargs"] = {"scale": float(lora_scale)}

        if task == "i2v":
            if image is None:
                raise ValueError("Task 'i2v' requires an input image (PIL Image, path, or URL).")
            pil_img = load_image(str(image)) if isinstance(image, (str, Path)) else image
            call_kwargs["image"] = resize_image_for_video(pil_img, params.width, params.height)
        elif task == "v2v":
            if video is None:
                raise ValueError("Task 'v2v' requires an input video (path, URL, or list of frames).")
            raw_frames = load_video(str(video)) if isinstance(video, (str, Path)) else video
            call_kwargs["video"] = [
                resize_image_for_video(frame, params.width, params.height) for frame in raw_frames
            ]

        filtered_kwargs = _filter_supported_kwargs(pipe.__call__, call_kwargs)

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        frames = pipe(**filtered_kwargs).frames[0]
        elapsed = round(time.perf_counter() - t0, 2)
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(out_path), fps=params.fps, quality=quality)

        return GenerationResult(
            output_path=str(out_path),
            task=task,
            model_key=self.model_key,
            repo_id=self.preset.repo_id,
            seed=int(seed),
            elapsed_sec=elapsed,
            peak_vram_gb=peak_vram_gb,
            params=params,
            vram_strategy=self.strategy,
        )
