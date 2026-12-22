"""One-command deployment script to publish spaces/ to Hugging Face Spaces."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deploy the AR Video Studio Gradio Space to Hugging Face Spaces."
    )
    parser.add_argument(
        "--space-id",
        required=True,
        help="Target Space repo ID, e.g. your-username/ar-video-studio",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Hugging Face write token (falls back to HF_TOKEN env var).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Space as private (default: public).",
    )
    args = parser.parse_args(argv)

    from huggingface_hub import HfApi

    token = args.token or os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Error: pass --token or set the HF_TOKEN environment variable.")

    spaces_dir = Path(__file__).resolve().parent.parent / "spaces"
    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.space_id.strip(),
        repo_type="space",
        space_sdk="gradio",
        private=args.private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(spaces_dir),
        repo_id=args.space_id.strip(),
        repo_type="space",
        commit_message="Deploy AR Video Studio Gradio Space",
    )
    print(f"Space deployed! Open: https://huggingface.co/spaces/{args.space_id.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
