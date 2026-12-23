"""Verification tests for AR parameters, multi-model registry, Spaces, CLI, and all Colab notebooks."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ar_video_colab.config import (
    FRAME_PRESETS,
    MODEL_PRESETS,
    choose_vram_strategy,
    validate_ar_params,
)
from ar_video_colab.models_registry import (
    AR_BACKENDS,
    build_external_setup_commands,
    get_backend,
    list_backends,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

ALL_NOTEBOOKS = [
    "AR_Video_Generation_Colab.ipynb",
    "AR_Video_MultiModel_Colab.ipynb",
    "AR_Video_LoRA_FineTuning_Colab.ipynb",
]


class TestARVideoColab(unittest.TestCase):
    def test_vram_strategy_auto_matrix(self) -> None:
        self.assertEqual(choose_vram_strategy(80.0, "1.3B-540P").offload_mode, "none")
        self.assertEqual(choose_vram_strategy(40.0, "1.3B-540P").offload_mode, "model_cpu_offload")
        self.assertEqual(choose_vram_strategy(24.0, "1.3B-540P").offload_mode, "model_cpu_offload")
        self.assertEqual(
            choose_vram_strategy(15.0, "1.3B-540P").offload_mode, "sequential_cpu_offload"
        )

        self.assertEqual(choose_vram_strategy(80.0, "14B-540P").offload_mode, "none")
        self.assertEqual(choose_vram_strategy(40.0, "14B-540P").offload_mode, "model_cpu_offload")
        self.assertEqual(choose_vram_strategy(40.0, "14B-540P").quantize_components, ())
        l4_14b = choose_vram_strategy(24.0, "14B-540P")
        self.assertEqual(l4_14b.offload_mode, "model_cpu_offload")
        self.assertEqual(set(l4_14b.quantize_components), {"transformer", "text_encoder"})

        self.assertEqual(choose_vram_strategy(80.0, "14B-720P").offload_mode, "model_cpu_offload")
        a100_40_720 = choose_vram_strategy(40.0, "14B-720P")
        self.assertEqual(a100_40_720.quantize_components, ("transformer",))
        self.assertTrue(a100_40_720.enable_vae_tiling)

    def test_validate_single_window_clean(self) -> None:
        params = validate_ar_params(
            height=544,
            width=960,
            num_frames=97,
            base_num_frames=97,
            num_inference_steps=30,
            ar_step=5,
            causal_block_size=5,
            overlap_history=None,
            task="t2v",
            auto_fix=False,
        )
        self.assertEqual(params.num_latent_frames, 25)
        self.assertEqual(params.base_num_latent_frames, 25)
        self.assertEqual(params.ar_step, 5)
        self.assertEqual(params.guidance_scale, 6.0)
        self.assertEqual(params.flow_shift, 8.0)
        self.assertEqual(params.warnings, [])

    def test_validate_multi_window_bumps_ar_step_and_sets_overlap(self) -> None:
        params = validate_ar_params(
            height=544,
            width=960,
            num_frames=257,
            base_num_frames=97,
            num_inference_steps=30,
            ar_step=5,
            causal_block_size=5,
            overlap_history=None,
            task="t2v",
            auto_fix=True,
        )
        self.assertEqual(params.num_frames, 257)
        self.assertEqual(params.num_latent_frames, 65)
        self.assertEqual(params.overlap_history, 17)
        self.assertEqual(params.ar_step, 6)
        self.assertGreaterEqual(len(params.warnings), 2)

    def test_validate_strict_mode_rejects_bad_ar_step(self) -> None:
        with self.assertRaisesRegex(ValueError, "ar_step"):
            validate_ar_params(
                num_frames=177,
                base_num_frames=97,
                num_inference_steps=30,
                ar_step=5,
                causal_block_size=5,
                overlap_history=17,
                auto_fix=False,
            )

    def test_validate_synchronous_mode_sets_block_size_one(self) -> None:
        params = validate_ar_params(
            num_frames=121,
            base_num_frames=121,
            ar_step=0,
            causal_block_size=5,
            auto_fix=True,
        )
        self.assertEqual(params.ar_step, 0)
        self.assertEqual(params.causal_block_size, 1)
        self.assertEqual(params.num_frames, 121)

    def test_all_presets_validate_cleanly(self) -> None:
        for model_key, preset in MODEL_PRESETS.items():
            for frame_key, fp in FRAME_PRESETS.items():
                validated = validate_ar_params(
                    height=preset.default_height,
                    width=preset.default_width,
                    num_frames=int(fp["num_frames"]),  # type: ignore[arg-type]
                    base_num_frames=int(fp["base_num_frames"]),  # type: ignore[arg-type]
                    overlap_history=fp["overlap_history"],  # type: ignore[arg-type]
                    num_inference_steps=30,
                    ar_step=6,
                    causal_block_size=5,
                    auto_fix=False,
                )
                self.assertEqual(validated.num_latent_frames % 5, 0, f"{model_key}/{frame_key}")

    def test_models_registry_and_setup_commands(self) -> None:
        backends = list_backends()
        self.assertEqual(len(backends), 3)
        self.assertEqual(set(AR_BACKENDS.keys()), {"skyreels-v2-df", "self-forcing", "longlive"})
        for key in ("skyreels-v2-df", "self-forcing", "longlive"):
            spec = get_backend(key)
            self.assertTrue(spec.github_url.startswith("https://github.com/"))
            cmds = build_external_setup_commands(key)  # type: ignore[arg-type]
            self.assertGreaterEqual(len(cmds), 1)
        with self.assertRaises(ValueError):
            get_backend("unknown-backend")

    def test_all_notebooks_json_and_python_ast_valid(self) -> None:
        for nb_name in ALL_NOTEBOOKS:
            nb_path = REPO_ROOT / "notebooks" / nb_name
            self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_name}")
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(data["nbformat"], 4, nb_name)
            self.assertEqual(data["metadata"].get("accelerator"), "GPU", nb_name)
            code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
            self.assertGreaterEqual(len(code_cells), 5, nb_name)
            for idx, cell in enumerate(code_cells):
                source = "".join(cell["source"])
                ast.parse(source, filename=f"{nb_name}#cell-{idx}")

    def test_all_python_sources_including_spaces_parse_cleanly(self) -> None:
        for folder in ("src", "scripts", "spaces"):
            for py_file in (REPO_ROOT / folder).rglob("*.py"):
                ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    def test_spaces_frontmatter_and_files_exist(self) -> None:
        spaces_readme = (REPO_ROOT / "spaces" / "README.md").read_text(encoding="utf-8")
        self.assertTrue(spaces_readme.startswith("---\n"))
        self.assertIn("sdk: gradio", spaces_readme)
        self.assertIn("app_file: app.py", spaces_readme)
        self.assertTrue((REPO_ROOT / "spaces" / "requirements.txt").exists())
        self.assertTrue((REPO_ROOT / "spaces" / "app.py").exists())

    def test_configure_repo_script_updates_readme_and_all_notebooks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "README.md").write_text(
                "https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME/blob/main/notebooks/AR_Video_Generation_Colab.ipynb\n",
                encoding="utf-8",
            )
            (tmp_path / "notebooks").mkdir()
            for nb_name in ALL_NOTEBOOKS:
                sample_nb = {
                    "nbformat": 4,
                    "nbformat_minor": 5,
                    "metadata": {"accelerator": "GPU"},
                    "cells": [
                        {
                            "cell_type": "markdown",
                            "metadata": {},
                            "source": [
                                f"https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME/blob/main/notebooks/{nb_name}\n"
                            ],
                        }
                    ],
                }
                (tmp_path / "notebooks" / nb_name).write_text(
                    json.dumps(sample_nb, indent=2), encoding="utf-8"
                )

            sys.path.insert(0, str(REPO_ROOT / "scripts"))
            import configure_repo

            updated = configure_repo.configure_repository(tmp_path, "alice", "my-ar-video")
            self.assertEqual(len(updated), 4)

            readme = (tmp_path / "README.md").read_text(encoding="utf-8")
            self.assertIn("alice/my-ar-video", readme)
            self.assertNotIn("YOUR_GITHUB_USERNAME", readme)

            for nb_name in ALL_NOTEBOOKS:
                nb = json.loads((tmp_path / "notebooks" / nb_name).read_text(encoding="utf-8"))
                intro = "".join(nb["cells"][0]["source"])
                self.assertIn("alice/my-ar-video", intro, nb_name)
                self.assertNotIn("YOUR_GITHUB_USERNAME", intro, nb_name)

    def test_cli_dry_run_outputs_valid_json(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ar_video_colab.cli",
                "--model",
                "1.3B-540P",
                "--preset",
                "long_11s",
                "--ar-step",
                "5",
                "--steps",
                "30",
                "--prompt",
                "A test prompt",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["model"]["repo_id"], "Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers")
        self.assertEqual(payload["validated_params"]["num_frames"], 257)
        self.assertEqual(payload["validated_params"]["overlap_history"], 17)
        self.assertEqual(payload["validated_params"]["ar_step"], 6)


if __name__ == "__main__":
    unittest.main()
