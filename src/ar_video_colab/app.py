"""Interactive Gradio WebUI for Autoregressive (AR) video generation in Colab / Spaces."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from ar_video_colab.config import (
    DEFAULT_NEGATIVE_PROMPT,
    FRAME_PRESETS,
    MODEL_PRESETS,
    VRAMMode,
)
from ar_video_colab.engine import ARVideoEngine, detect_hardware

_ENGINE_CACHE: dict[tuple[str, str], ARVideoEngine] = {}


def _get_engine(model_key: str, vram_mode: VRAMMode) -> ARVideoEngine:
    cache_key = (model_key, vram_mode)
    if cache_key not in _ENGINE_CACHE:
        for old_engine in _ENGINE_CACHE.values():
            old_engine.unload()
        _ENGINE_CACHE.clear()
        _ENGINE_CACHE[cache_key] = ARVideoEngine(model_key=model_key, vram_mode=vram_mode)
    return _ENGINE_CACHE[cache_key]


def build_demo() -> Any:
    """Create the Gradio Blocks application for T2V, I2V, and V2V AR video synthesis."""
    import gradio as gr

    hw = detect_hardware()
    preset_choices = [(f"{v['label']} ({k})", k) for k, v in FRAME_PRESETS.items()]
    model_choices = [
        (f"{k} — {m.recommended_gpu}", k) for k, m in MODEL_PRESETS.items()
    ]
    vram_choices = [
        ("自动优化 (推荐)", "auto"),
        ("全显存驻留 (A100 80G / 1.3B on A100)", "full_cuda"),
        ("模型级 CPU Offload (BF16)", "cpu_offload"),
        ("4-bit NF4 (Transformer) + Offload", "quant_4bit_transformer"),
        ("4-bit NF4 (Transformer + TextEncoder) + Offload", "quant_4bit_all"),
        ("逐层 Sequential Offload (最低显存)", "sequential_offload"),
    ]

    def run_generation(
        task: str,
        model_key: str,
        vram_mode: VRAMMode,
        prompt: str,
        negative_prompt: str,
        image_input: Any,
        video_input: str | None,
        frame_preset_key: str,
        steps: int,
        ar_mode: str,
        ar_step: int,
        seed: int,
    ) -> tuple[str | None, str]:
        if not prompt or not prompt.strip():
            raise gr.Error("请输入 Prompt（视频描述词）。")
        if task == "i2v" and image_input is None:
            raise gr.Error("图生视频 (I2V) 需要上传一张起始帧参考图。")
        if task == "v2v" and not video_input:
            raise gr.Error("视频续写 (V2V) 需要上传一段输入视频。")

        fp = FRAME_PRESETS[frame_preset_key]
        eff_ar_step = int(ar_step) if ar_mode == "async" else 0
        eff_block_size = 5 if eff_ar_step > 0 else 1

        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"ar_{task}_{model_key}_{int(time.time())}.mp4"

        engine = _get_engine(model_key, vram_mode)
        result = engine.generate(
            prompt=prompt.strip(),
            negative_prompt=negative_prompt.strip(),
            task=task,  # type: ignore[arg-type]
            image=image_input,
            video=video_input,
            num_frames=int(fp["num_frames"]),  # type: ignore[arg-type]
            base_num_frames=int(fp["base_num_frames"]),  # type: ignore[arg-type]
            overlap_history=fp["overlap_history"],  # type: ignore[arg-type]
            num_inference_steps=int(steps),
            ar_step=eff_ar_step,
            causal_block_size=eff_block_size,
            seed=int(seed),
            output_path=out_path,
        )

        notes_lines = [
            f"- **模型**: `{result.repo_id}`",
            f"- **显存策略**: `{result.vram_strategy.name}` ({result.vram_strategy.notes})",
            f"- **输出规格**: `{result.params.width}x{result.params.height}`, "
            f"`{result.params.num_frames}` 帧 (约 `{result.params.estimated_duration_sec}s` @ `{result.params.fps}fps`)",
            f"- **自回归配置**: `ar_step={result.params.ar_step}`, "
            f"`causal_block_size={result.params.causal_block_size}`, "
            f"`overlap_history={result.params.overlap_history}`",
            f"- **耗时 / 峰值显存**: `{result.elapsed_sec}s` / `{result.peak_vram_gb} GB`",
        ]
        if result.params.warnings:
            notes_lines.append("- **参数自动校正**:")
            for w in result.params.warnings:
                notes_lines.append(f"  - {w}")

        return result.output_path, "\n".join(notes_lines)

    with gr.Blocks(title="AR Video Generation (SkyReels-V2 Diffusion Forcing)") as demo:
        gr.Markdown(
            f"""
# 自回归（AR）长视频生成 WebUI · SkyReels-V2 Diffusion Forcing
当前硬件：`{hw.gpu_name}` | 显存：`{hw.vram_gb} GB` | 系统内存：`{hw.ram_gb} GB` | BF16：`{"支持" if hw.bf16_supported else "不支持"}`
"""
        )

        with gr.Row():
            model_dd = gr.Dropdown(
                choices=model_choices,
                value="1.3B-540P",
                label="模型版本 (SkyReels-V2 Diffusion Forcing)",
            )
            vram_dd = gr.Dropdown(
                choices=vram_choices,
                value="auto",
                label="显存优化策略",
            )

        with gr.Tabs():
            with gr.Tab("文生视频 (T2V)"):
                t2v_prompt = gr.Textbox(
                    label="Prompt（建议英文电影镜头描述，效果最佳）",
                    lines=3,
                    value=(
                        "A cinematic tracking shot of a lone astronaut walking across a misty "
                        "bioluminescent alien forest at twilight, glowing blue spores floating "
                        "through the air, soft volumetric light, shallow depth of field, 35mm film."
                    ),
                )
                t2v_btn = gr.Button("生成自回归视频 (T2V)", variant="primary")

            with gr.Tab("图生视频 (I2V)"):
                i2v_image = gr.Image(type="pil", label="上传首帧参考图")
                i2v_prompt = gr.Textbox(
                    label="运动与镜头描述 Prompt",
                    lines=3,
                    value="Slow cinematic camera push-in, gentle wind moving hair and clothes, natural lighting.",
                )
                i2v_btn = gr.Button("生成自回归视频 (I2V)", variant="primary")

            with gr.Tab("视频自回归续写 (V2V)"):
                v2v_video = gr.Video(label="上传待续写视频 (MP4)")
                v2v_prompt = gr.Textbox(
                    label="后续剧情与镜头描述 Prompt",
                    lines=3,
                    value="The camera smoothly pans upward revealing towering futuristic skyscrapers under starry skies.",
                )
                v2v_btn = gr.Button("续写长视频 (V2V)", variant="primary")

        with gr.Accordion("自回归参数与高级设置", open=True):
            with gr.Row():
                frame_dd = gr.Dropdown(
                    choices=preset_choices,
                    value="short_4s",
                    label="视频长度预设 (24 fps)",
                )
                ar_mode_radio = gr.Radio(
                    choices=[
                        ("异步自回归 (Diffusion Forcing, 画质与连贯性更佳)", "async"),
                        ("同步扩散模式 (ar_step=0, 速度更快)", "sync"),
                    ],
                    value="async",
                    label="推理模式",
                )
            with gr.Row():
                steps_slider = gr.Slider(15, 50, value=30, step=5, label="采样步数 (Steps)")
                ar_step_slider = gr.Slider(1, 10, value=5, step=1, label="异步步长 (ar_step)")
                seed_num = gr.Number(value=42, precision=0, label="随机种子 (Seed)")
            neg_prompt = gr.Textbox(
                label="Negative Prompt",
                value=DEFAULT_NEGATIVE_PROMPT,
                lines=2,
            )

        with gr.Row():
            video_out = gr.Video(label="生成结果 (MP4)")
            info_md = gr.Markdown(label="运行信息")

        def run_t2v(
            model_key: str,
            vram_mode: VRAMMode,
            prompt: str,
            negative_prompt: str,
            frame_preset_key: str,
            steps: int,
            ar_mode: str,
            ar_step: int,
            seed: int,
        ) -> tuple[str | None, str]:
            return run_generation(
                "t2v",
                model_key,
                vram_mode,
                prompt,
                negative_prompt,
                None,
                None,
                frame_preset_key,
                steps,
                ar_mode,
                ar_step,
                seed,
            )

        def run_i2v(
            model_key: str,
            vram_mode: VRAMMode,
            prompt: str,
            negative_prompt: str,
            image_input: Any,
            frame_preset_key: str,
            steps: int,
            ar_mode: str,
            ar_step: int,
            seed: int,
        ) -> tuple[str | None, str]:
            return run_generation(
                "i2v",
                model_key,
                vram_mode,
                prompt,
                negative_prompt,
                image_input,
                None,
                frame_preset_key,
                steps,
                ar_mode,
                ar_step,
                seed,
            )

        def run_v2v(
            model_key: str,
            vram_mode: VRAMMode,
            prompt: str,
            negative_prompt: str,
            video_input: str | None,
            frame_preset_key: str,
            steps: int,
            ar_mode: str,
            ar_step: int,
            seed: int,
        ) -> tuple[str | None, str]:
            return run_generation(
                "v2v",
                model_key,
                vram_mode,
                prompt,
                negative_prompt,
                None,
                video_input,
                frame_preset_key,
                steps,
                ar_mode,
                ar_step,
                seed,
            )

        t2v_btn.click(
            fn=run_t2v,
            inputs=[
                model_dd,
                vram_dd,
                t2v_prompt,
                neg_prompt,
                frame_dd,
                steps_slider,
                ar_mode_radio,
                ar_step_slider,
                seed_num,
            ],
            outputs=[video_out, info_md],
        )
        i2v_btn.click(
            fn=run_i2v,
            inputs=[
                model_dd,
                vram_dd,
                i2v_prompt,
                neg_prompt,
                i2v_image,
                frame_dd,
                steps_slider,
                ar_mode_radio,
                ar_step_slider,
                seed_num,
            ],
            outputs=[video_out, info_md],
        )
        v2v_btn.click(
            fn=run_v2v,
            inputs=[
                model_dd,
                vram_dd,
                v2v_prompt,
                neg_prompt,
                v2v_video,
                frame_dd,
                steps_slider,
                ar_mode_radio,
                ar_step_slider,
                seed_num,
            ],
            outputs=[video_out, info_md],
        )

    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch AR Video Generation Gradio WebUI.")
    parser.add_argument("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link (recommended inside Google Colab).",
    )
    args = parser.parse_args(argv)

    demo = build_demo()
    demo.queue().launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
