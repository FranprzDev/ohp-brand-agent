# Demo: base model vs OHP-patched model

A local page that ranks taglines twice, once with the base model and once with the patch written into two rows of its output head.

## Run

From the repo root:

    python3 -m venv .venv
    .venv/bin/pip install -r demo/requirements.txt
    OHP_MODEL=unsloth/gemma-3-270m-it .venv/bin/python demo/ohp_demo.py

Then open http://localhost:7860. Nothing is precomputed: both rankings come from the model running on CPU.

First start takes about two minutes. It downloads torch and the 550 MB base model, then scores the 114 rated taglines once so the reference panel at the bottom can show the aggregate effect (2 of the base model's top 8 are rated good, 5 of the patched model's).

## What you see

- Six taglines in, two rankings out, each line labelled GOOD or BAD from the rated set.
- A fixed panel with the top 8 of the 114 rated taglines under each model.

## Limits

The labels come from one LLM judge, not from people. The patch re-weights a judgement the base model can already make; it does not add knowledge. Numbers and method: `docs/real-renders-example.md` and the README.
