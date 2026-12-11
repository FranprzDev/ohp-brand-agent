# Demo: base model vs OHP-patched model

A local page that ranks taglines twice, once with the base model and once with the patch written into two rows of its output head.

## Run

From the repo root, one command:

    bash demo/run.sh

It creates `.venv`, installs the demo requirements and starts the page on http://localhost:7860. The first run downloads torch and the 550 MB base model, so give it a few minutes; later runs start in about 20 seconds.

## What you see

- Six taglines in, two rankings out, each line labelled GOOD or BAD from the rated set the patch was fitted on.
- A panel with the top 8 of the 114 rated taglines under each model, computed after the page is up: 2 of the base model's top 8 are rated good, 5 of the patched model's.

Nothing is precomputed. Both rankings come from the same Gemma 3 270M running on CPU, one with the patch applied.

## Limits

The labels come from one LLM judge, not from people. The patch re-weights a judgement the base model can already make; it does not add knowledge. On the full rated set, base AUC 0.582 +/- 0.087 against 0.704 +/- 0.080 patched (5-fold, 4 repeats; the patched score is the edited model's own). Method and the video example: `docs/real-renders-example.md`.

## The loop, in the browser

`demo/ohp_loop_ui.py` is the feedback loop with buttons instead of a JSON file. From the repo root, with the venv already there:

    .venv/bin/python demo/ohp_loop_ui.py

Then open http://127.0.0.1:7861: start a batch, mark each candidate keep or reject and write the reason, refit, and the new order appears with where each one was before. It uses the patch that ships in the repo (SmolLM2-135M, about 270 MB on the first run) and CPU only.
