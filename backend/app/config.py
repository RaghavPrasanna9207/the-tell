"""Runtime configuration, read from the environment.

Until this file existed nothing in the project read an environment variable
anywhere — every host, model name, path and threshold was a module-level
constant. That was fine while the only deployment target was "this laptop",
and it stops being fine the moment the same image has to run against a
container-networked Ollama.

Every default here reproduces the previous hardcoded constant exactly, so a
checkout with no environment set behaves identically to before.

Nothing here reads a `.env` file: the values come from the process
environment, which is what Docker Compose, an HF Space secret, and a shell
export all produce. One less dependency and one less place for a key to end
up on disk.
"""

import os
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    """Empty string is treated as unset — an env var set to "" in a compose
    file or a Space secret is almost always an accident, and silently using
    it as a hostname produces a confusing failure much later."""
    return os.environ.get(name, "").strip() or default


def _env_float(name: str, default: float) -> float:
    raw = _env(name, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


# --- ollama (the teacher for Layer 1 and Layer 2) ---------------------------
OLLAMA_HOST = _env("OLLAMA_HOST", "http://localhost:11434")
TEACHER_MODEL = _env("TEACHER_MODEL", "qwen2.5:7b-instruct-q4_K_M")

TEACHER_PROVIDER = _env("TEACHER_PROVIDER", "ollama").lower()
"""Where the teacher runs. "ollama" (the default, and the setup every result
in the README was measured on) or "transformers", meaning the same Qwen2.5-7B
loaded in-process with Hugging Face Transformers. The ZeroGPU Space uses
"transformers" because ZeroGPU only hands a GPU to PyTorch code running inside
the Space's own process, so Ollama can't use it. See deploy/zerogpu/."""
if TEACHER_PROVIDER not in ("ollama", "transformers"):
    raise ValueError(f"TEACHER_PROVIDER must be 'ollama' or 'transformers', got {TEACHER_PROVIDER!r}")

# --- student gate ----------------------------------------------------------
STUDENT_MODEL_DIR = Path(_env("STUDENT_MODEL_DIR", str(_BACKEND_DIR / "models" / "student")))
STUDENT_HF_REPO = _env("STUDENT_HF_REPO", "")
"""Hugging Face repo to pull the distilled student from when STUDENT_MODEL_DIR
is empty — the deployed image has no local training output. Blank means "no
remote fallback", which keeps a fresh clone's behavior unchanged: no student
means no gate, and every message goes straight to the teacher."""

GATE_THRESHOLD = _env_float("GATE_THRESHOLD", 0.05)

STUDENT_DEVICE = _env("STUDENT_DEVICE", "auto").lower()
""""auto" (CUDA if available, else CPU), "cpu" or "cuda". The ZeroGPU Space
pins "cpu": there the GPU exists only inside @spaces.GPU calls, and the gate
is meant to run without waking it."""

# --- api -------------------------------------------------------------------
CORS_ORIGINS = [o.strip() for o in _env("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]

STATIC_DIR = Path(_env("STATIC_DIR", str(_BACKEND_DIR / "static")))
"""Built frontend to serve from the same origin as the API. Only mounted if
it exists, so local development (Vite on :5173, API on :8000) is unaffected."""

