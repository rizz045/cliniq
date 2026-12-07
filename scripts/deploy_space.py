"""Deploy the demo to a Hugging Face Space (Docker SDK).

Uploads only what the image build needs (Dockerfile, lockfile, src/,
configs/, the curated corpus) plus the Space README, then sets the Space's
runtime variables. Hugging Face builds the image itself; nothing is built
locally.

Needs HF_TOKEN (a write token from https://huggingface.co/settings/tokens).
With --with-llm, the provider's API key (GROQ_API_KEY or XAI_API_KEY) is
stored as an encrypted Space secret so the demo can call the model; without
it, the demo serves template narratives only. If the provider's quota runs
out, the demo falls back to the template narrative and says so.

Usage:
    python scripts/deploy_space.py --space <hf-username>/cliniq [--with-llm] [--provider groq|xai] [--private]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
FILES = ["Dockerfile", ".dockerignore", "pyproject.toml", "uv.lock", "data/corpus/sources.json"]
DIRS = ["src", "configs"]
# Fast models for interactive use, and the key each provider needs.
DEMO = {
    "groq": ("GROQ_API_KEY", "openai/gpt-oss-20b"),
    "xai": ("XAI_API_KEY", "grok-4.20-0309-non-reasoning"),
}


def stage(dest: Path) -> None:
    for f in FILES:
        (dest / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dest / f)
    for d in DIRS:
        shutil.copytree(ROOT / d, dest / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "deploy" / "space" / "README.md", dest / "README.md")


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--space", required=True, help="<hf-username>/<space-name>")
    parser.add_argument("--with-llm", action="store_true", help="store the provider's API key as a Space secret")
    parser.add_argument(
        "--provider",
        choices=sorted(DEMO),
        help="LLM provider for the demo (default: groq if GROQ_API_KEY is set, else xai)",
    )
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--daily-budget", default="1.00", help="demo LLM spend cap per day, USD")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set. Create a write token at https://huggingface.co/settings/tokens and add it to .env.")
        return 1
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)

    provider = args.provider or ("groq" if os.environ.get("GROQ_API_KEY") else "xai")
    key_env, demo_model = DEMO[provider]
    variables = {"CLINIQ_DEMO_DAILY_BUDGET_USD": args.daily_budget, "CLINIQ_LLM_PROVIDER": "template"}
    if args.with_llm:
        key = os.environ.get(key_env)
        if not key:
            print(f"--with-llm needs {key_env} in .env.")
            return 1
        api.add_space_secret(args.space, key_env, key)
        variables |= {"CLINIQ_LLM_PROVIDER": provider, "CLINIQ_LLM_MODEL": demo_model}
    for name, value in variables.items():
        api.add_space_variable(args.space, name, value)

    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        api.upload_folder(folder_path=tmp, repo_id=args.space, repo_type="space", commit_message="Deploy ClinIQ demo")

    print(f"Uploaded. The Space builds itself (about 5-10 minutes): https://huggingface.co/spaces/{args.space}")
    print(
        f"LLM narratives: {f'on ({provider}: {demo_model})' if args.with_llm else 'off (template only)'}; "
        f"daily budget ${args.daily_budget}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
