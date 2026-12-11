"""
Puts the ClaimCheck app online as a Hugging Face Space, in one command.

What it does:
1. Creates the Space (if it doesn't exist yet) under your Hugging Face account.
2. Uploads only the files the app needs (never .env, results or the raw FEVER data).
3. Stores your Groq key as a Space SECRET (hidden, not in any file) and the checker model name.
The Space then builds itself (about 5-10 minutes the first time) and gives you a public link.

Needs in .env:  HF_TOKEN (a Hugging Face Write token), GROQ_API_KEY, CHECKER_MODEL
Run:            python src/deploy_space.py
Run it again whenever you change the app: it uploads the new version.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

SPACE_NAME = "claimcheck"
FILES = [
    "app.py", "Dockerfile", "requirements.txt", ".streamlit/config.toml",
    "results/combine_rule.json",
    "src/llm.py", "src/retriever.py", "src/rag_llm.py", "src/checker.py", "src/combine.py", "src/pipeline.py",
]


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Add HF_TOKEN=hf_... (a Write token) to your .env first.")
    for key in ("GROQ_API_KEY", "CHECKER_MODEL"):
        if not os.environ.get(key):
            raise SystemExit(f"{key} is missing from your .env.")

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{SPACE_NAME}"

    print(f"Creating or updating the Space {repo_id}...")
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    for f in FILES:
        if not (ROOT / f).exists():
            raise SystemExit(f"Missing file: {f}")
        api.upload_file(path_or_fileobj=str(ROOT / f), path_in_repo=f, repo_id=repo_id, repo_type="space")
        print(f"  uploaded {f}")
    api.upload_file(path_or_fileobj=str(ROOT / "space" / "README.md"), path_in_repo="README.md",
                    repo_id=repo_id, repo_type="space")
    print("  uploaded README.md (the Space's own description)")

    # Secrets are encrypted and never shown publicly; variables are plain settings
    api.add_space_secret(repo_id, "GROQ_API_KEY", os.environ["GROQ_API_KEY"])
    api.add_space_variable(repo_id, "CHECKER_MODEL", os.environ["CHECKER_MODEL"])
    api.add_space_variable(repo_id, "GROQ_MODEL", os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"))
    if os.environ.get("FACTCHECK_API_KEY"):
        api.add_space_secret(repo_id, "FACTCHECK_API_KEY", os.environ["FACTCHECK_API_KEY"])
    print("  stored your keys as Space secrets")

    print(f"\nDone. The Space is building now (5-10 minutes the first time).")
    print(f"Watch it here: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
