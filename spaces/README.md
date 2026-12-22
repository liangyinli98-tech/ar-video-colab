---
title: AR Video Studio (SkyReels-V2 Diffusion Forcing)
emoji: 🎬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.20.0
python_version: 3.10
app_file: app.py
suggested_hardware: l4x1
suggested_storage: medium
license: mit
short_description: Autoregressive long-video generation (T2V / I2V / V2V + LoRA)
---

# AR Video Studio · Hugging Face Spaces Demo

Open-source **Autoregressive (AR) Long-Video Generation** Space powered by **SkyReels-V2 Diffusion Forcing** and Hugging Face `diffusers`.

- Supports **Text-to-Video (T2V)**, **Image-to-Video (I2V)**, and **Autoregressive Video Extension (V2V)**.
- Supports loading custom **PEFT LoRA** checkpoints directly from Hugging Face Hub.
- Compatible with both **Hugging Face ZeroGPU** (`@spaces.GPU`) and dedicated **L4 / A100** Spaces.

> Pretrained SkyReels-V2 model weights are provided by Skywork AI under the Skywork Community License.
