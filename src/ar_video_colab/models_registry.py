"""Unified registry for open-source Autoregressive (AR) video generation backends.

Covers:
1. SkyReels-V2 Diffusion Forcing (native Hugging Face Diffusers, zero compile)
2. Self-Forcing (real-time streaming AR diffusion with KV-cache, Apache-2.0)
3. LongLive (NVIDIA real-time interactive long-video AR generator with KV-recache)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

BackendKey = Literal["skyreels-v2-df", "self-forcing", "longlive"]


@dataclass(frozen=True)
class ARBackendSpec:
    """Metadata and setup/inference references for an AR video generation family."""

    key: BackendKey
    display_name: str
    organization: str
    paradigm: str
    github_url: str
    hf_repos: tuple[str, ...]
    license_name: str
    min_vram_gb: int
    recommended_colab_gpu: str
    requires_flash_attn: bool
    supports_tasks: tuple[str, ...]
    highlights: str


AR_BACKENDS: dict[BackendKey, ARBackendSpec] = {
    "skyreels-v2-df": ARBackendSpec(
        key="skyreels-v2-df",
        display_name="SkyReels-V2 Diffusion Forcing",
        organization="Skywork AI",
        paradigm="Asynchronous Causal-Block Diffusion Forcing (Sliding Window)",
        github_url="https://github.com/SkyworkAI/SkyReels-V2",
        hf_repos=(
            "Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers",
            "Skywork/SkyReels-V2-DF-14B-540P-Diffusers",
            "Skywork/SkyReels-V2-DF-14B-720P-Diffusers",
        ),
        license_name="Skywork Community License",
        min_vram_gb=16,
        recommended_colab_gpu="Colab L4 (24GB) / A100 (40GB/80GB)",
        requires_flash_attn=False,
        supports_tasks=("t2v", "i2v", "v2v", "lora"),
        highlights="Native Hugging Face Diffusers integration, zero CUDA compilation, T2V/I2V/V2V + PEFT LoRA support.",
    ),
    "self-forcing": ARBackendSpec(
        key="self-forcing",
        display_name="Self-Forcing (1.3B Real-Time Streaming)",
        organization="Adobe Research & UT Austin",
        paradigm="Autoregressive Rollout Training with KV-Cache + 4-Step DMD Distillation",
        github_url="https://github.com/gdhe17/Self-Forcing",
        hf_repos=(
            "gdhe17/Self-Forcing",
            "Wan-AI/Wan2.1-T2V-1.3B",
        ),
        license_name="Apache-2.0",
        min_vram_gb=24,
        recommended_colab_gpu="Colab L4 (24GB) / A100 (40GB/80GB)",
        requires_flash_attn=True,
        supports_tasks=("t2v", "streaming"),
        highlights="Eliminates AR exposure bias via self-rollout training; real-time streaming generation on 1.3B backbone.",
    ),
    "longlive": ARBackendSpec(
        key="longlive",
        display_name="LongLive (1.3B Interactive Long Video)",
        organization="NVIDIA (NVlabs)",
        paradigm="Frame-Level AR Diffusion with KV-Recache & Attention Sinks",
        github_url="https://github.com/NVlabs/LongLive",
        hf_repos=(
            "Efficient-Large-Model/LongLive-1.3B",
            "Wan-AI/Wan2.1-T2V-1.3B",
        ),
        license_name="NVIDIA / Upstream Wan2.1 Terms",
        min_vram_gb=24,
        recommended_colab_gpu="Colab L4 (24GB) / A100 (40GB/80GB)",
        requires_flash_attn=True,
        supports_tasks=("t2v", "interactive_long_video"),
        highlights="Minute-scale (up to 240s) real-time AR generation with mid-rollout prompt switching via KV-recache.",
    ),
}


def list_backends() -> list[ARBackendSpec]:
    """Return all registered AR video generation backends in display order."""
    return list(AR_BACKENDS.values())


def get_backend(key: str) -> ARBackendSpec:
    """Look up a registered backend specification by key."""
    if key not in AR_BACKENDS:
        raise ValueError(f"Unknown backend '{key}'. Available: {list(AR_BACKENDS.keys())}")
    return AR_BACKENDS[key]  # type: ignore[index]


def build_external_setup_commands(backend_key: BackendKey, workdir: str = "/content") -> list[str]:
    """Return verified shell commands to set up external AR repos inside Google Colab."""
    if backend_key == "skyreels-v2-df":
        return [
            "pip install -q -U diffusers>=0.34.0 transformers accelerate sentencepiece protobuf ftfy imageio[ffmpeg] bitsandbytes"
        ]
    if backend_key == "self-forcing":
        return [
            f"git clone --depth 1 https://github.com/gdhe17/Self-Forcing.git {workdir}/Self-Forcing",
            f"cd {workdir}/Self-Forcing && pip install -q -r requirements.txt",
            "pip install -q flash-attn --no-build-isolation",
            f"cd {workdir}/Self-Forcing && python setup.py develop",
            f"cd {workdir}/Self-Forcing && huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B",
            f"cd {workdir}/Self-Forcing && huggingface-cli download gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt --local-dir .",
        ]
    if backend_key == "longlive":
        return [
            f"git clone --depth 1 https://github.com/NVlabs/LongLive.git {workdir}/LongLive",
            f"cd {workdir}/LongLive && pip install -q -r requirements.txt",
            "pip install -q flash-attn --no-build-isolation",
            f"cd {workdir}/LongLive && huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B",
            f"cd {workdir}/LongLive && huggingface-cli download Efficient-Large-Model/LongLive-1.3B --local-dir checkpoints/LongLive-1.3B",
        ]
    raise ValueError(f"Unsupported backend: {backend_key}")
