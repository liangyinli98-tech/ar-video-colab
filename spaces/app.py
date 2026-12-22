"""Standalone Hugging Face Spaces Gradio app for Autoregressive Video Generation.

Compatible with Hugging Face ZeroGPU (``spaces.GPU``) as well as dedicated
L4 / A100 Spaces and local GPU execution.
"""

from __future__ import annotations

import gc
import inspect
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import gradio as gr
import torch
from PIL import Image, ImageOps

try:
    import spaces  # type: ignore[import-not-found]

    gpu_decorator = spaces.GPU(duration=240)
except Exception:

    def gpu_decorator(fn: Any) -> Any:
        return fn


DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG compression "
    "residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, "
    "deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background"
)

MODELS = {
    "1.3B-540P (Fast · L4/ZeroGPU)": ("Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers", 544, 960, False),
    "14B-540P (High Quality · 4-bit/A100)": ("Skywork/SkyReels-V2-DF-14B-540P-Diffusers", 544, 960, True),
    "14B-720P (Cinema 720P · A100)": ("Skywork/SkyReels-V2-DF-14B-720P-Diffusers", 720, 1280, True),
}

DURATIONS = {
    "4.0s (97 frames · 1 window)": (97, 97, None),
    "7.4s (177 frames · 2 windows)": (177, 97, 17),
    "10.7s (257 frames · 3 windows)": (257, 97, 17),
}

_CACHE: dict[str, Any] = {"pipe": None, "repo_id": None, "task": None, "lora": None}


def _fit_image(image: Image.Image, width: int, height: int) -> Image.Image:
    return ImageOps.fit(image.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)


def _filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _load_pipeline(repo_id: str, task: str, is_14b: bool, lora_repo: str) -> Any:
    from diffusers import (
        AutoencoderKLWan,
        SkyReelsV2DiffusionForcingImageToVideoPipeline,
        SkyReelsV2DiffusionForcingPipeline,
        SkyReelsV2DiffusionForcingVideoToVideoPipeline,
        UniPCMultistepScheduler,
    )

    flow_shift = 8.0 if task == "t2v" else 5.0
    if _CACHE["pipe"] is not None and _CACHE["repo_id"] == repo_id and _CACHE["task"] == task:
        pipe = _CACHE["pipe"]
    else:
        if _CACHE["pipe"] is not None:
            del _CACHE["pipe"]
            _CACHE["pipe"] = None
            _CACHE["lora"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )

        vae = AutoencoderKLWan.from_pretrained(repo_id, subfolder="vae", torch_dtype=torch.float32)
        vae.enable_tiling()

        load_kwargs: dict[str, Any] = {"vae": vae, "torch_dtype": dtype}
        if is_14b and vram_gb < 36.0:
            from diffusers.quantizers import PipelineQuantizationConfig

            load_kwargs["quantization_config"] = PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit",
                quant_kwargs={
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": dtype,
                },
                components_to_quantize=["transformer", "text_encoder"],
            )

        cls_map = {
            "t2v": SkyReelsV2DiffusionForcingPipeline,
            "i2v": SkyReelsV2DiffusionForcingImageToVideoPipeline,
            "v2v": SkyReelsV2DiffusionForcingVideoToVideoPipeline,
        }
        pipe = cls_map[task].from_pretrained(repo_id, **load_kwargs)
        pipe.scheduler = UniPCMultistepScheduler.from_config(
            pipe.scheduler.config, flow_shift=flow_shift
        )

        if not is_14b and vram_gb >= 32.0:
            pipe.to("cuda")
        else:
            pipe.enable_model_cpu_offload()

        _CACHE.update({"pipe": pipe, "repo_id": repo_id, "task": task, "lora": None})

    norm_lora = lora_repo.strip() or None
    if norm_lora != _CACHE["lora"]:
        if _CACHE["lora"] is not None and hasattr(pipe, "unload_lora_weights"):
            pipe.unload_lora_weights()
            _CACHE["lora"] = None
        if norm_lora is not None and hasattr(pipe, "load_lora_weights"):
            pipe.load_lora_weights(norm_lora)
            _CACHE["lora"] = norm_lora

    return pipe


@gpu_decorator
def generate_ar_video(
    task: str,
    model_label: str,
    prompt: str,
    image_in: Image.Image | None,
    video_in: str | None,
    duration_label: str,
    steps: int,
    ar_mode: str,
    ar_step: int,
    lora_repo: str,
    lora_scale: float,
    seed: int,
) -> tuple[str, str]:
    from diffusers.utils import export_to_video, load_video

    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt.")
    if task == "i2v" and image_in is None:
        raise gr.Error("Please upload a first-frame conditioning image for I2V.")
    if task == "v2v" and not video_in:
        raise gr.Error("Please upload an input MP4 video for V2V extension.")

    repo_id, height, width, is_14b = MODELS[model_label]
    num_frames, base_num_frames, overlap = DURATIONS[duration_label]
    if task == "v2v" and overlap is None:
        overlap = 17

    eff_ar_step = int(ar_step) if ar_mode == "async" else 0
    eff_block = 5 if eff_ar_step > 0 else 1
    if eff_ar_step > 0 and num_frames > base_num_frames:
        base_blocks = ((base_num_frames - 1) // 4 + 1) // eff_block
        min_ar = math.ceil(int(steps) / max(base_blocks, 1))
        eff_ar_step = max(eff_ar_step, min_ar)

    pipe = _load_pipeline(repo_id, task, is_14b, lora_repo)
    kwargs: dict[str, Any] = {
        "prompt": prompt.strip(),
        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "base_num_frames": base_num_frames,
        "overlap_history": overlap,
        "ar_step": eff_ar_step,
        "causal_block_size": eff_block,
        "addnoise_condition": 20,
        "num_inference_steps": int(steps),
        "guidance_scale": 6.0 if task == "t2v" else 5.0,
        "generator": torch.Generator(device="cpu").manual_seed(int(seed)),
    }
    if lora_repo.strip():
        kwargs["joint_attention_kwargs"] = {"scale": float(lora_scale)}
    if task == "i2v" and image_in is not None:
        kwargs["image"] = _fit_image(image_in, width, height)
    elif task == "v2v" and video_in:
        kwargs["video"] = [_fit_image(f, width, height) for f in load_video(video_in)]

    t0 = time.perf_counter()
    frames = pipe(**_filter_kwargs(pipe.__call__, kwargs)).frames[0]
    elapsed = round(time.perf_counter() - t0, 1)

    tmp_file = Path(tempfile.gettempdir()) / f"ar_space_{task}_{int(time.time())}.mp4"
    export_to_video(frames, str(tmp_file), fps=24, quality=8)

    status = (
        f"**Model**: `{repo_id}` | **Resolution**: `{width}x{height}` | "
        f"**Frames**: `{num_frames}` (`ar_step={eff_ar_step}`) | **Elapsed**: `{elapsed}s`"
    )
    return str(tmp_file), status


with gr.Blocks(title="AR Video Studio · SkyReels-V2 Diffusion Forcing") as demo:
    gr.Markdown(
        """
# AR Video Studio · 自回归长视频生成在线 Demo
Powered by **SkyReels-V2 Diffusion Forcing** & Hugging Face `diffusers`. Supports **T2V / I2V / V2V** + custom **PEFT LoRA**.
"""
    )
    with gr.Row():
        model_dd = gr.Dropdown(list(MODELS.keys()), value="1.3B-540P (Fast · L4/ZeroGPU)", label="Model")
        dur_dd = gr.Dropdown(list(DURATIONS.keys()), value="4.0s (97 frames · 1 window)", label="Duration")
        ar_radio = gr.Radio(["async", "sync"], value="async", label="AR Mode")
    with gr.Row():
        steps_sl = gr.Slider(15, 45, value=30, step=5, label="Steps")
        ar_step_sl = gr.Slider(1, 10, value=5, step=1, label="ar_step")
        seed_num = gr.Number(value=42, precision=0, label="Seed")
    with gr.Row():
        lora_tb = gr.Textbox(label="Optional HF LoRA Repo ID", placeholder="e.g. username/skyreels-v2-ar-lora")
        lora_sc = gr.Slider(0.0, 1.5, value=0.85, step=0.05, label="LoRA Scale")

    with gr.Tabs():
        with gr.Tab("Text-to-Video (T2V)"):
            t2v_p = gr.Textbox(
                label="Prompt",
                lines=3,
                value="A cinematic tracking shot of a lone astronaut walking across a misty bioluminescent alien forest at twilight, 35mm film.",
            )
            t2v_btn = gr.Button("Generate AR Video (T2V)", variant="primary")
        with gr.Tab("Image-to-Video (I2V)"):
            i2v_img = gr.Image(type="pil", label="First Frame Image")
            i2v_p = gr.Textbox(label="Prompt", lines=2, value="Slow cinematic push-in, gentle breeze, natural lighting.")
            i2v_btn = gr.Button("Generate AR Video (I2V)", variant="primary")
        with gr.Tab("Video Extension (V2V)"):
            v2v_vid = gr.Video(label="Input Video (MP4)")
            v2v_p = gr.Textbox(label="Continuation Prompt", lines=2, value="The camera smoothly pans upward into a starry night sky.")
            v2v_btn = gr.Button("Extend Video Autoregressively (V2V)", variant="primary")

    vid_out = gr.Video(label="Generated AR Video")
    status_md = gr.Markdown()

    t2v_btn.click(
        lambda m, p, d, s, r, a, l, ls, sd: generate_ar_video("t2v", m, p, None, None, d, s, r, a, l, ls, sd),
        [model_dd, t2v_p, dur_dd, steps_sl, ar_radio, ar_step_sl, lora_tb, lora_sc, seed_num],
        [vid_out, status_md],
    )
    i2v_btn.click(
        lambda m, p, im, d, s, r, a, l, ls, sd: generate_ar_video("i2v", m, p, im, None, d, s, r, a, l, ls, sd),
        [model_dd, i2v_p, i2v_img, dur_dd, steps_sl, ar_radio, ar_step_sl, lora_tb, lora_sc, seed_num],
        [vid_out, status_md],
    )
    v2v_btn.click(
        lambda m, p, vd, d, s, r, a, l, ls, sd: generate_ar_video("v2v", m, p, None, vd, d, s, r, a, l, ls, sd),
        [model_dd, v2v_p, v2v_vid, dur_dd, steps_sl, ar_radio, ar_step_sl, lora_tb, lora_sc, seed_num],
        [vid_out, status_md],
    )

if __name__ == "__main__":
    demo.queue().launch()
