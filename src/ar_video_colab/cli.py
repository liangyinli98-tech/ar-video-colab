"""Command-line interface for Autoregressive (AR) video generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ar_video_colab.config import (
    DEFAULT_NEGATIVE_PROMPT,
    FRAME_PRESETS,
    MODEL_PRESETS,
    choose_vram_strategy,
    validate_ar_params,
)
from ar_video_colab.engine import ARVideoEngine, detect_hardware


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ar-video-gen",
        description="Generate autoregressive long videos with SkyReels-V2 Diffusion Forcing.",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_PRESETS.keys()),
        default="1.3B-540P",
        help="Model checkpoint preset (default: 1.3B-540P).",
    )
    parser.add_argument(
        "--task",
        choices=["t2v", "i2v", "v2v"],
        default="t2v",
        help="Generation task: text-to-video (t2v), image-to-video (i2v), or video extension (v2v).",
    )
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt describing the scene.")
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default=DEFAULT_NEGATIVE_PROMPT,
        help="Negative prompt.",
    )
    parser.add_argument("--image", type=str, default=None, help="Input image path or URL (for i2v).")
    parser.add_argument("--video", type=str, default=None, help="Input video path or URL (for v2v).")
    parser.add_argument(
        "--preset",
        choices=list(FRAME_PRESETS.keys()),
        default=None,
        help="Optional duration preset (overrides --num-frames/--overlap-history if given).",
    )
    parser.add_argument("--height", type=int, default=None, help="Output video height (multiple of 16).")
    parser.add_argument("--width", type=int, default=None, help="Output video width (multiple of 16).")
    parser.add_argument("--num-frames", type=int, default=97, help="Total target frames (default: 97).")
    parser.add_argument(
        "--base-num-frames",
        type=int,
        default=97,
        help="Sliding window base frame count (default: 97).",
    )
    parser.add_argument(
        "--overlap-history",
        type=int,
        default=None,
        help="Overlap frames between sliding windows (auto-set to 17 for long videos).",
    )
    parser.add_argument(
        "--ar-step",
        type=int,
        default=5,
        help="Asynchronous AR step lag (>0 for async Diffusion Forcing, 0 for sync mode).",
    )
    parser.add_argument(
        "--causal-block-size",
        type=int,
        default=5,
        help="Latent frames per causal block in async mode (default: 5).",
    )
    parser.add_argument(
        "--addnoise-condition",
        type=int,
        default=20,
        help="Conditioning noise level for long-video consistency (default: 20).",
    )
    parser.add_argument("--steps", type=int, default=30, help="Denoising steps (default: 30).")
    parser.add_argument("--guidance-scale", type=float, default=None, help="CFG guidance scale.")
    parser.add_argument("--flow-shift", type=float, default=None, help="UniPC scheduler flow shift.")
    parser.add_argument("--fps", type=int, default=24, help="Output MP4 FPS (default: 24).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--vram-mode",
        choices=[
            "auto",
            "full_cuda",
            "cpu_offload",
            "quant_4bit_transformer",
            "quant_4bit_all",
            "sequential_offload",
        ],
        default="auto",
        help="VRAM optimization strategy (default: auto).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/ar_video.mp4",
        help="Output MP4 path (default: outputs/ar_video.mp4).",
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        default=None,
        help="Optional local directory or Hugging Face repo ID containing PEFT LoRA weights.",
    )
    parser.add_argument(
        "--lora-weight-name",
        type=str,
        default="pytorch_lora_weights.safetensors",
        help="LoRA safetensors filename inside --lora-path.",
    )
    parser.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="LoRA adapter scale (default: 1.0).",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Optional Hugging Face access token.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print detected hardware, VRAM strategy, and validated AR parameters without running inference.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    preset = MODEL_PRESETS[args.model]
    num_frames = args.num_frames
    base_num_frames = args.base_num_frames
    overlap_history = args.overlap_history

    if args.preset:
        fp = FRAME_PRESETS[args.preset]
        num_frames = int(fp["num_frames"])  # type: ignore[arg-type]
        base_num_frames = int(fp["base_num_frames"])  # type: ignore[arg-type]
        overlap_history = fp["overlap_history"]  # type: ignore[assignment]

    validated = validate_ar_params(
        height=args.height or preset.default_height,
        width=args.width or preset.default_width,
        num_frames=num_frames,
        base_num_frames=base_num_frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        flow_shift=args.flow_shift,
        task=args.task,
        ar_step=args.ar_step,
        causal_block_size=args.causal_block_size,
        overlap_history=overlap_history,
        addnoise_condition=args.addnoise_condition,
        fps=args.fps,
        auto_fix=True,
    )

    hw = detect_hardware()
    strategy = choose_vram_strategy(hw.vram_gb, args.model, mode=args.vram_mode)

    if args.dry_run:
        summary = {
            "hardware": {
                "cuda_available": hw.cuda_available,
                "gpu_name": hw.gpu_name,
                "vram_gb": hw.vram_gb,
                "ram_gb": hw.ram_gb,
                "bf16_supported": hw.bf16_supported,
            },
            "model": {"key": preset.key, "repo_id": preset.repo_id},
            "vram_strategy": {
                "name": strategy.name,
                "offload_mode": strategy.offload_mode,
                "quantize_components": list(strategy.quantize_components),
                "enable_vae_tiling": strategy.enable_vae_tiling,
                "notes": strategy.notes,
            },
            "validated_params": {
                "height": validated.height,
                "width": validated.width,
                "num_frames": validated.num_frames,
                "base_num_frames": validated.base_num_frames,
                "num_latent_frames": validated.num_latent_frames,
                "overlap_history": validated.overlap_history,
                "ar_step": validated.ar_step,
                "causal_block_size": validated.causal_block_size,
                "num_inference_steps": validated.num_inference_steps,
                "guidance_scale": validated.guidance_scale,
                "flow_shift": validated.flow_shift,
                "estimated_duration_sec": validated.estimated_duration_sec,
                "warnings": validated.warnings,
            },
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    for warning in validated.warnings:
        print(f"[AR Param Auto-Fix] {warning}", file=sys.stderr)

    engine = ARVideoEngine(
        model_key=args.model,
        vram_mode=args.vram_mode,
        hf_token=args.hf_token,
    )
    result = engine.generate(
        prompt=args.prompt,
        output_path=Path(args.output),
        task=args.task,
        image=args.image,
        video=args.video,
        negative_prompt=args.negative_prompt,
        height=validated.height,
        width=validated.width,
        num_frames=validated.num_frames,
        base_num_frames=validated.base_num_frames,
        num_inference_steps=validated.num_inference_steps,
        guidance_scale=validated.guidance_scale,
        flow_shift=validated.flow_shift,
        ar_step=validated.ar_step,
        causal_block_size=validated.causal_block_size,
        overlap_history=validated.overlap_history,
        addnoise_condition=validated.addnoise_condition,
        fps=validated.fps,
        seed=args.seed,
        lora_path=args.lora_path,
        lora_weight_name=args.lora_weight_name if args.lora_path else None,
        lora_scale=args.lora_scale,
    )
    print(
        f"Saved AR video to {result.output_path} "
        f"({result.params.num_frames} frames / {result.params.estimated_duration_sec}s, "
        f"elapsed={result.elapsed_sec}s, peak_vram={result.peak_vram_gb} GB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
