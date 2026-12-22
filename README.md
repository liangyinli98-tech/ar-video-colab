# AR Video Colab · 自回归长视频生成全栈开源套件

[![Colab 主推理](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liangyinli98-tech/ar-video-colab/blob/main/notebooks/AR_Video_Generation_Colab.ipynb)
[![HF Space Live](https://img.shields.io/badge/🤗%20HF%20Space-AR%20Video%20Studio-orange)](https://huggingface.co/spaces/liangyinli/ar-video-studio)
[![Release v0.1.0](https://img.shields.io/badge/Release-v0.1.0-blue)](https://github.com/liangyinli98-tech/ar-video-colab/releases/tag/v0.1.0)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Diffusers](https://img.shields.io/badge/Hugging%20Face-Diffusers%20%3E%3D0.34.0-yellow)](https://github.com/huggingface/diffusers)

面向 **Google Colab Pro / Pro+（L4 24GB / A100 40GB / A100 80GB）** 的开源**自回归（Autoregressive, AR）长视频生成**全栈工具箱：内置 **SkyReels-V2 Diffusion Forcing** 一键推理、**Self-Forcing / LongLive** 多模型对比、**PEFT LoRA 微调训练** 以及 **Hugging Face Spaces** 在线 Demo 一键部署。

---

## 一键在 Google Colab 打开

| Notebook | 核心功能 | 推荐 Colab GPU | 一键启动 |
| :--- | :--- | :--- | :---: |
| **1. 主推理版** | SkyReels-V2 Diffusion Forcing（T2V / I2V / V2V + 自动显存优化 + Gradio WebUI） | L4 24GB / A100 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liangyinli98-tech/ar-video-colab/blob/main/notebooks/AR_Video_Generation_Colab.ipynb) |
| **2. 多模型对比版** | 自由切换 **SkyReels-V2 DF**、**Self-Forcing 1.3B**（4步实时流式）、**LongLive 1.3B**（NVIDIA 交互超长视频） | L4 24GB / A100 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liangyinli98-tech/ar-video-colab/blob/main/notebooks/AR_Video_MultiModel_Colab.ipynb) |
| **3. LoRA 微调版** | 预编码潜空间 + Diffusion Forcing 逐帧采样 PEFT LoRA 训练 + 推理验证 + 一键推送 HF Hub | L4 24GB / A100 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liangyinli98-tech/ar-video-colab/blob/main/notebooks/AR_Video_LoRA_FineTuning_Colab.ipynb) |

---

## 支持的自回归（AR）视频模型家族

| 模型家族 | 提出机构 | 核心自回归机制 | 开源协议 | 支持能力 |
| :--- | :--- | :--- | :--- | :--- |
| **SkyReels-V2 DF** (`1.3B` / `14B`) | Skywork AI | 异步因果块 Diffusion Forcing + 滑窗重叠 | Skywork Community | T2V / I2V / V2V / PEFT LoRA（原生 `diffusers`，零编译） |
| **Self-Forcing 1.3B** | Adobe & UT Austin | 训练期自回归 Rollout + KV-Cache + 4步 DMD 蒸馏 | Apache-2.0 | 实时流式 T2V（消除曝光偏差） |
| **LongLive 1.3B** | NVIDIA (NVlabs) | 帧级 AR + KV-Recache + Attention Sinks | NVIDIA / Wan2.1 | 分钟级超长视频（最高 240s，支持中途切换 Prompt） |

---

## 自回归 Diffusion Forcing 原理简图

```mermaid
flowchart LR
    P["Text Prompt / 首帧参考图 / 历史视频"] --> Enc["UMT5 Text Encoder & Wan 3D VAE"]
    Enc --> B1["Causal Block 1<br/>(优先去噪 · t 最小)"]
    B1 -->|"异步步长滞后 ar_step"| B2["Causal Block 2<br/>(跟随去噪)"]
    B2 -->|"异步步长滞后 ar_step"| B3["Causal Block N<br/>(顺序展开)"]
    B3 -->|"滑窗重叠 overlap_history=17<br/>+ addnoise_condition=20"| Next["下一自回归窗口<br/>(97 -> 177 -> 257 -> 337 帧)"]
    Next --> Dec["Float32 Wan 3D VAE Tiling 解码"]
    Dec --> MP4["输出 MP4 (24 fps)"]
```

---

## Colab GPU 显存自动适配矩阵（SkyReels-V2 DF）

| Colab GPU | 显存 | 推荐 Checkpoint | 自动显存策略 | 适用场景 |
| :--- | :---: | :--- | :--- | :--- |
| **L4** (Colab Pro) | 24 GB | `1.3B-540P` | `cpu_offload` (BF16) | 快速实验、多轮迭代、10s+ 长视频、LoRA 训练 |
| **L4** (Colab Pro) | 24 GB | `14B-540P` | `quant_4bit_all` (NF4 + Offload) | 24GB 显存体验 14B 高画质 |
| **A100 40GB** (Colab Pro+) | 40 GB | `14B-540P` / `14B-720P` | `cpu_offload` / `quant_4bit_transformer` | 高画质 540P / 720P 生产与高效 LoRA 微调 |
| **A100 80GB** (Colab Pro+) | 80 GB | `14B-720P` / `14B-540P` | `cpu_offload` / `full_cuda` | 电影级 720P 流畅生成与超长续写 |

---

## 本地 / 服务器 CLI 与 Gradio WebUI

```bash
pip install -e ".[all]"

# 1) 预检硬件、显存策略与 AR 参数对齐（不下载权重）
ar-video-gen --model 1.3B-540P --preset long_11s --prompt "A cinematic drone shot over misty mountains" --dry-run

# 2) 生成 10.7 秒 (257帧) 自回归长视频（可选 --lora-path 加载自定义 LoRA）
ar-video-gen \
  --model 1.3B-540P \
  --task t2v \
  --preset long_11s \
  --ar-step 6 \
  --steps 30 \
  --prompt "A cinematic tracking shot of a futuristic neon street in the rain, 35mm film" \
  --output outputs/cyberpunk_11s.mp4

# 3) 启动交互式 Gradio WebUI
ar-video-webui --share
```

---

## 在线项目主页与 Hugging Face Spaces 部署

- **在线交互主页（免费 Static Space）**：[https://huggingface.co/spaces/liangyinli/ar-video-studio](https://huggingface.co/spaces/liangyinli/ar-video-studio)（含 3 个 Colab 一键入口与交互式 AR 参数/显存策略计算器）
- **带 Python 后端的 Gradio Space（适用于 HF PRO / ZeroGPU / 专用 L4 & A100）**：项目同时内置了完整的 `spaces/` 部署目录，配置 Write 权限 Token 后可一键发布：

```bash
# 设置具有 Write 权限的 HF Token 后一键创建并上传 Space
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
python scripts/deploy_hf_space.py --space-id <你的HF用户名>/ar-video-studio
```

---

## 一键配置并发布到 GitHub

```bash
# 1. 自动替换 README 与 3 个 Colab Notebook 中的仓库与徽章链接
python scripts/configure_repo.py --github-user <你的GitHub用户名> --repo ar-video-colab

# 2. 运行全量本地单元测试与全部 Notebook 语法校验（零外部测试依赖）
PYTHONPATH=src python -m unittest discover -s tests -v

# 3. 初始化 Git 并推送
git init -b main
git add .
git commit -m "feat: release open-source AR video generation Colab suite"
git remote add origin https://github.com/<你的GitHub用户名>/ar-video-colab.git
git push -u origin main
```

---

## 项目目录结构

```text
ar-video-colab/
├── notebooks/
│   ├── AR_Video_Generation_Colab.ipynb       # 主推理 Notebook（SkyReels-V2 T2V/I2V/V2V + WebUI）
│   ├── AR_Video_MultiModel_Colab.ipynb       # 多模型对比 Notebook（SkyReels-V2 / Self-Forcing / LongLive）
│   └── AR_Video_LoRA_FineTuning_Colab.ipynb  # Colab Pro/Pro+ LoRA 微调训练 + HF Hub 发布
├── spaces/
│   ├── README.md                             # HF Spaces YAML 配置与说明
│   ├── app.py                                # 兼容 ZeroGPU / L4 / A100 的独立 Gradio 应用
│   └── requirements.txt
├── src/ar_video_colab/
│   ├── config.py                             # 模型预设、VRAM 自动策略、AR 参数约束校验
│   ├── models_registry.py                    # SkyReels-V2 / Self-Forcing / LongLive 统一注册表
│   ├── engine.py                             # 推理引擎（支持 T2V/I2V/V2V + PEFT LoRA）
│   ├── cli.py                                # 命令行工具 (ar-video-gen)
│   └── app.py                                # 本地/Colab Gradio WebUI (ar-video-webui)
├── scripts/
│   ├── configure_repo.py                     # 一键替换 GitHub / Open-in-Colab 链接
│   └── deploy_hf_space.py                    # 一键部署到 Hugging Face Spaces
├── tests/
│   └── test_config.py                        # 单元测试 + 全 Notebook AST 语法校验
├── LICENSE                                   # 本仓库代码采用 MIT 协议
└── NOTICE                                    # 上游模型权重与开源组件许可声明
```

---

## 开源协议与致谢

- **本仓库代码、脚本与 Notebook**：采用 [MIT License](LICENSE) 开源。
- **上游预训练权重与外部仓库**：`SkyReels-V2`（Skywork Community License）、`Self-Forcing`（Apache-2.0）、`LongLive`（NVIDIA / Wan2.1 许可）均受各自上游协议约束，详见 [NOTICE](NOTICE)。
