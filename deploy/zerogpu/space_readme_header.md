---
title: The Tell
emoji: 🎣
colorFrom: gray
colorTo: indigo
sdk: gradio
sdk_version: "6.34.0"
python_version: "3.12"
app_file: space_app.py
pinned: false
license: mit
short_description: Names the manipulation technique a scam message uses
---

# The Tell

Paste a suspicious message and The Tell names the manipulation technique
being used, grounded in published advisories. Source and evaluation:
https://github.com/RaghavPrasanna9207/the-tell

This Space runs the full system: the distilled ModernBERT student as a gate
on CPU, and Qwen2.5-7B-Instruct as the teacher on ZeroGPU, with schema-
constrained decoding.
