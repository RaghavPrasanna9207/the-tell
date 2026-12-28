# Deploying to Hugging Face Spaces

> **Superseded.** Creating a Docker Space now needs a paid Hugging Face plan.
> The public deployment is the free ZeroGPU Space in `deploy/zerogpu/`, which
> also solves the missing-teacher problem below. This page is kept for the
> record.

> **Unresolved: there is no teacher on the Space.** The student gate runs on
> the Space's CPU, but the 7B teacher needs a GPU and Ollama isn't in the image.
> Any message that clears the gate gets a 503. Decide that before deploying.

Free tier: Docker SDK, 2 vCPU / 16GB RAM, no credit card. Sleeps after 48h idle.

## One-time setup

### 1. Publish the student

`backend/models/` is gitignored, so the image has nothing to load without this.

```bash
huggingface-cli login
python backend/eval/publish_student.py --repo <user>/the-tell-student-modernbert
```

### 2. Create the Space

Create it at https://huggingface.co/new-space with Docker as the SDK (blank
template), then in Settings → Variables and secrets:

| Name | Kind | Value |
|---|---|---|
| `STUDENT_HF_REPO` | Variable | `<user>/the-tell-student-modernbert` |

### 3. Push

The Space repo needs `Dockerfile` at its root and a `README.md` carrying the
front matter below. Build context is the repo root, so both `backend/` and
`frontend/` must be present.

```bash
git remote add space https://huggingface.co/spaces/<user>/the-tell
git push space HEAD:main
```

## Required Space README front matter

Hugging Face reads this from `README.md` at the Space root. Without
`app_port: 7860` it will not route traffic to the container.

```yaml
---
title: The Tell
emoji: 🎣
colorFrom: gray
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
```

## How the image is put together

See `Dockerfile.space`. Three things in it are non-obvious:

- CPU torch is installed explicitly from the PyTorch CPU index. A plain
  `pip install torch` resolves to the CUDA build, which is ~2.5GB of GPU
  libraries that cannot run here.
- The student is baked in at build time via `snapshot_download`. The free tier
  has no persistent volume, so a runtime download would repeat on every cold
  start, and `/data` isn't available during build anyway.
- The container runs as uid 1000. Every `COPY` uses `--chown=user`; without it
  the app cannot read its own files.

The frontend is built in a first stage with `VITE_API_BASE=""` and served by
FastAPI from the same origin, so there is no CORS boundary. `app/main.py`
mounts it last, after `/health` and `/analyze`, because Starlette matches
routes in registration order and a catch-all mounted earlier would swallow the
API.

## Verifying a deploy

It is not done until all of these hold:

1. The Space URL loads the UI with no console errors.
2. Pasting a digital-arrest message returns technique cards with the
   manipulated span highlighted and clickable source links.
3. Pasting a benign message returns "No manipulation techniques detected",
   never the word "safe".
4. The gate is running: a clean message resolves without a teacher call.
   Confirm in the Space logs via the `gate: clean, teacher skipped` line.
5. Cold-start-from-sleep time is measured and written into the root README.
   The 20-30s warm-up figure recorded elsewhere was measured on an RTX 4060;
   two shared vCPUs will be slower, and the measured number belongs in the docs.
