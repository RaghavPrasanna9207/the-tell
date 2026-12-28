# Deploying the full system to a free Hugging Face ZeroGPU Space

This is the public deployment. It runs everything the README describes,
with no part cut:

- The distilled ModernBERT student as the high-recall gate, on CPU. Clean
  messages resolve here and never touch the GPU.
- Qwen2.5-7B-Instruct as the teacher, on ZeroGPU, decoded under the same JSON
  schema constraint Ollama's `format` gives locally.
- Layers 1 and 2 unchanged (`app.main.teacher_stage`), in one GPU call.
- The same React UI, served from the same origin.

Cost: nothing. Free personal accounts can host up to 2 ZeroGPU Spaces (the
account needs a verified email and must be at least 30 days old).

## What differs from the local setup, and why

- **Transformers instead of Ollama.** ZeroGPU only attaches a GPU to PyTorch
  code inside the Space's own process, so Ollama can't use it. The weights are
  the same model in bf16, one step more precise than the local q4_K_M quant,
  so outputs can differ slightly from the measured ones. Constrained decoding
  is lm-format-enforcer (`constrained.py`), so malformed JSON is still
  impossible.
- **The frontend calls Gradio's queue** (`VITE_API_MODE=gradio`) instead of
  `POST /analyze`. ZeroGPU meters GPU time per visitor through that queue.
- **Visitor GPU quota.** ZeroGPU gives each visitor a daily GPU allowance
  (2 minutes signed out, 5 signed in to a free HF account, per the HF docs).
  Each flagged message reserves up to 60 seconds, so a signed-out visitor
  gets a few scam analyses a day. Clean messages are resolved by the gate on
  CPU and cost no quota.
- **Sleep.** Free Spaces sleep when unused. Waking one reloads the 15GB
  teacher, which takes a few minutes. Open the Space yourself before sending
  a batch of outreach.

## One-time setup

1. Publish the student from the machine that trained it (`backend/models/`
   is gitignored, so it exists only there):

   ```bash
   hf auth login
   python backend/eval/publish_student.py --repo <user>/the-tell-student-modernbert
   ```

2. Create the Space at https://huggingface.co/new-space: SDK **Gradio**,
   hardware **ZeroGPU**, name `the-tell`.

3. In the Space's Settings > Variables and secrets, add a variable
   `STUDENT_HF_REPO` = `<user>/the-tell-student-modernbert`. The Space refuses
   to start without it, on purpose: with no gate every message would wake the
   GPU.

4. Build and upload:

   ```bash
   python deploy/zerogpu/build_space.py --out ../the-tell-space --upload <user>/the-tell
   ```

   It builds the frontend in Gradio mode, lays out the Space (`app/`, `data/`,
   `static/`, `space_app.py`, `constrained.py`, `requirements.txt`,
   `README.md` with the Space front matter) and uploads it through the Hub
   API. `git push` won't work: the Hub rejects binary files pushed over git.

## Verifying a deploy

1. The Space URL loads the UI with no console errors.
2. A digital-arrest message returns technique cards with the span
   highlighted and working source links.
3. A benign message returns "No manipulation techniques detected", never
   "safe", and the Space logs show `gate: clean, teacher skipped`.
4. Time the first request after the Space wakes, and one warm request, and
   put both numbers in the root README.

## What was tested before the first deploy

In a sandbox without a GPU or Hub access, the assembled Space ran with tiny
stand-in models: the UI and assets served, the official `@gradio/client`
reached `analyze` through the queue, the gate ran, the teacher stage ran under
constrained decoding, the verbatim-span check dropped a bad span, and error
messages reached the client. The real 7B on ZeroGPU had not been run yet.
