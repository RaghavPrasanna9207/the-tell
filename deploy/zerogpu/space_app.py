"""The Tell on a Hugging Face ZeroGPU Space: the full system, nothing cut.

- The distilled ModernBERT student runs on CPU as the high-recall gate, as in
  app/main.py. Clean messages never touch the GPU.
- The teacher is the same Qwen2.5-7B-Instruct, loaded with Transformers and
  decoded under the same JSON-schema constraint Ollama's `format` gives
  locally (see constrained.py). ZeroGPU only gives a GPU to PyTorch code inside
  this process, which is why Ollama can't be used here.
- Layers 1 and 2 run unchanged (app.main.teacher_stage), inside one GPU call.
- The React frontend is served from the same origin and calls the `analyze`
  endpoint through Gradio's queue, which is what ZeroGPU needs to schedule and
  meter GPU time per visitor.

Laid out by deploy/zerogpu/build_space.py; see deploy/zerogpu/README.md.
"""

import logging
import os
import time
from pathlib import Path

# Before anything imports app.config, which reads these once.
os.environ.setdefault("TEACHER_PROVIDER", "transformers")
os.environ.setdefault("TEACHER_MODEL", "Qwen/Qwen2.5-7B-Instruct")
os.environ.setdefault("STUDENT_DEVICE", "cpu")

import spaces  # noqa: E402  must come before torch on ZeroGPU
import torch  # noqa: E402
import gradio as gr  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from gradio import Server  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from app import config, llm, student  # noqa: E402
from app.llm import LLMUnavailableError  # noqa: E402
from app.main import AnalyzeRequest, gate_says_clean, teacher_stage  # noqa: E402
from constrained import OutputCutOff, build_tokenizer_data, generate_json  # noqa: E402

# Transformers asks this on every forward pass. The native call makes torch count
# GPUs, and here in the main process it finds none and caches 0. ZeroGPU forks its
# GPU worker from this process, so after one gate prediction every teacher call
# failed with "No CUDA GPUs are available". CUDA graph capture is never used here,
# so False is always the right answer.
torch.cuda.is_current_stream_capturing = lambda: False

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("the-tell")

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"

# --- load everything once, at startup -----------------------------------------
# ZeroGPU wants models moved to cuda at module level; the move really happens
# when a @spaces.GPU call starts.
t0 = time.monotonic()
tokenizer = AutoTokenizer.from_pretrained(config.TEACHER_MODEL)
teacher = AutoModelForCausalLM.from_pretrained(config.TEACHER_MODEL, dtype=torch.bfloat16)
# On ZeroGPU torch.cuda reports available here even before a GPU is attached.
# TELL_TEACHER_DEVICE=cpu exists only for smoke-testing this file without a GPU.
teacher.to(os.environ.get("TELL_TEACHER_DEVICE", "cuda"))
teacher.eval()
tokenizer_data = build_tokenizer_data(tokenizer)
logger.info("teacher %s loaded (%.0fs)", config.TEACHER_MODEL, time.monotonic() - t0)

if not student.is_available():
    # Without the gate every message would wake the GPU and burn visitors'
    # quota. Fail loudly at startup rather than run a quietly different system.
    raise RuntimeError("No student model: set STUDENT_HF_REPO in the Space's variables.")
t0 = time.monotonic()
student.warm_up()
logger.info("student gate warmed up on %s (%.0fs)", config.STUDENT_DEVICE, time.monotonic() - t0)


def _generate(messages: list[dict], schema: dict) -> str:
    try:
        return generate_json(teacher, tokenizer, tokenizer_data, messages, schema)
    except OutputCutOff as exc:
        raise LLMUnavailableError("The model's answer was cut off. Try a shorter message.") from exc


llm.register_local_generator(_generate)


@spaces.GPU(duration=60)
def run_teacher(text: str) -> dict:
    """Layers 1 and 2 in a single GPU allocation. Returns plain dicts, since
    ZeroGPU pickles results across processes."""
    try:
        return {"ok": teacher_stage(text).model_dump(mode="json")}
    except LLMUnavailableError as exc:
        return {"error": str(exc)}


# --- the server ------------------------------------------------------------------
server = Server(title="The Tell")


@server.api(name="analyze", concurrency_limit=1)
def analyze(text: str) -> dict:
    try:
        AnalyzeRequest(text=text)  # same 1..4000 character limits as /analyze
    except ValueError as exc:
        raise gr.Error("Paste a message between 1 and 4,000 characters.") from exc

    start = time.monotonic()
    if gate_says_clean(text):
        logger.info("gate: clean, teacher skipped (%.0fms)", (time.monotonic() - start) * 1000)
        return {"is_clean": True, "cards": []}

    result = run_teacher(text)
    if "error" in result:
        raise gr.Error(result["error"])
    return result["ok"]


@server.get("/health")
def health() -> dict:
    return {"status": "ok"}


@server.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@server.get("/favicon.svg")
def favicon():
    return FileResponse(STATIC / "favicon.svg")


server.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")

if __name__ == "__main__":
    server.launch(show_error=True)
