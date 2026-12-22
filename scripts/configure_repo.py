"""Update GitHub repository placeholders and Open-in-Colab badges before release."""

from __future__ import annotations

import argparse
from pathlib import Path

PLACEHOLDER_USER = "YOUR_GITHUB_USERNAME"
PLACEHOLDER_REPO = "YOUR_REPO_NAME"

TARGET_FILES = [
    "README.md",
    "notebooks/AR_Video_Generation_Colab.ipynb",
    "notebooks/AR_Video_MultiModel_Colab.ipynb",
    "notebooks/AR_Video_LoRA_FineTuning_Colab.ipynb",
    "pyproject.toml",
]


def configure_repository(
    repo_root: Path,
    github_user: str,
    repo_name: str,
    branch: str = "main",
) -> list[Path]:
    """Replace placeholder GitHub username and repo name in project files."""
    updated: list[Path] = []
    for rel_path in TARGET_FILES:
        file_path = repo_root / rel_path
        if not file_path.exists():
            continue
        original = file_path.read_text(encoding="utf-8")
        badge_repo = repo_name.replace("-", "--")
        replaced = (
            original.replace(f"badge/GitHub-{PLACEHOLDER_REPO}-", f"badge/GitHub-{badge_repo}-")
            .replace(PLACEHOLDER_USER, github_user)
            .replace(PLACEHOLDER_REPO, repo_name)
            .replace("/blob/main/", f"/blob/{branch}/")
        )
        if replaced != original:
            file_path.write_text(replaced, encoding="utf-8")
            updated.append(file_path)
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Configure GitHub username, repo name, and Open-in-Colab badge URLs."
    )
    parser.add_argument("--github-user", required=True, help="Your GitHub username or org.")
    parser.add_argument(
        "--repo",
        default="ar-video-colab",
        help="Target GitHub repository name (default: ar-video-colab).",
    )
    parser.add_argument("--branch", default="main", help="Default branch name (default: main).")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    updated = configure_repository(
        repo_root=repo_root,
        github_user=args.github_user.strip(),
        repo_name=args.repo.strip(),
        branch=args.branch.strip(),
    )
    if updated:
        print("Updated files:")
        for p in updated:
            print(f"  - {p.relative_to(repo_root)}")
        colab_url = (
            f"https://colab.research.google.com/github/"
            f"{args.github_user.strip()}/{args.repo.strip()}/blob/{args.branch.strip()}/"
            f"notebooks/AR_Video_Generation_Colab.ipynb"
        )
        print(f"\nYour Open-in-Colab URL:\n  {colab_url}")
    else:
        print("No placeholders found (repository may already be configured).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
