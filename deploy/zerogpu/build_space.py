"""Assemble (and optionally upload) the ZeroGPU Space from this repo.

    python deploy/zerogpu/build_space.py --out /tmp/the-tell-space
    python deploy/zerogpu/build_space.py --out /tmp/the-tell-space --upload <hf-user>/the-tell

--upload needs `hf auth login` first. It uses the Hub API rather than
`git push`, because the Hub rejects binary files (the font, the favicon)
pushed over plain git.
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def build_frontend() -> Path:
    env = dict(os.environ, VITE_API_BASE="", VITE_API_MODE="gradio")
    frontend = ROOT / "frontend"
    subprocess.run(["npm", "ci"], cwd=frontend, check=True, shell=os.name == "nt")
    subprocess.run(["npm", "run", "build"], cwd=frontend, env=env, check=True, shell=os.name == "nt")
    return frontend / "dist"


def assemble(out: Path, dist: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(ROOT / "backend" / "app", out / "app", ignore=shutil.ignore_patterns("__pycache__"))
    (out / "data").mkdir()
    shutil.copy2(ROOT / "backend" / "data" / "counter_moves.yaml", out / "data" / "counter_moves.yaml")
    shutil.copytree(dist, out / "static")
    for name in ("space_app.py", "constrained.py", "requirements.txt"):
        shutil.copy2(HERE / name, out / name)
    shutil.copy2(HERE / "space_readme_header.md", out / "README.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upload", metavar="USER/SPACE", help="Space repo id to upload to")
    parser.add_argument("--skip-frontend-build", action="store_true")
    args = parser.parse_args()

    dist = ROOT / "frontend" / "dist" if args.skip_frontend_build else build_frontend()
    assemble(args.out, dist)
    print(f"Space assembled in {args.out}")

    if args.upload:
        from huggingface_hub import upload_folder

        upload_folder(repo_id=args.upload, repo_type="space", folder_path=str(args.out),
                      commit_message="Deploy The Tell")
        print(f"Uploaded to https://huggingface.co/spaces/{args.upload}")


if __name__ == "__main__":
    main()
