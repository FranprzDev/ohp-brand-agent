# OHP Brand Agent

**Output Head Patching (OHP)** gives a small open model a specific taste by editing two rows of its output head. A ridge regression over the model's own final-layer hidden states becomes an exact, reversible edit of the "Yes" and "No" rows: 1,152 parameters on SmolLM2-135M, fitted on CPU in minutes, no gradient descent and no fine-tuning run.

This repo is one working example of the technique: an [eve](https://eve.dev) agent that fits an OHP patch for branding judgement and then judges taglines with the patched model.

**[Live demo page](https://franprzdev.github.io/ohp-brand-agent/)**: the before and after renders side by side, the measured numbers, the limits, and an interactive tagline ranking. The page is static and every number on it was measured offline.

Method and experiment: https://github.com/FranprzDev/ohp-programming-lab

## The agent

`agent/agent.ts` is the entry point: one `defineAgent` call picks the model, and the runtime loads everything else by convention from `agent/`. The agent has three tools, in `agent/tools/`:

- `fit_patch`: fits the patch on the bundled taglines, reports the cross-validated base and patched AUC, applies the two-row edit to the real weights and verifies that the edited model reproduces the linear score.
- `judge_tagline`: scores the taglines a person brings, with the base and the patched model side by side, so the change is visible per tagline.
- `feedback_loop`: takes one plain-language correction ("I would not ship these"), turns it into labels, refits and shows the next batch.

Run it:

    npm install
    python3 -m venv .venv
    .venv/bin/pip install -r worker/requirements.txt
    npx eve dev

The same agent is also served as an MCP server at `/eve/v1/mcp` (`agent/channels/mcp.ts`). The Python worker in `worker/` is what the tools call; it is the part that touches the model.

The patch that ships in `worker/artifacts/patch.npz` was fitted on **SmolLM2-135M-Instruct**, the default model. A patch only means something on the model it was fitted for, so `judge_tagline` reads the model name out of the patch and loads that, and if you refit with `OHP_MODEL=...` the judge follows the new patch with no other change.

## The technique

![Where the patch lives: two rows of the output head, 1,280 numbers](docs/media/ohp-patch.svg)

Fine-tuning teaches taste with gradient descent: GPUs, hours, thousands of examples, and a new copy of every weight. OHP starts from a simpler observation: the base model already represents the difference between two taglines in its last hidden state; what it lacks is which side of that difference you prefer. So the patch learns a linear preference over that hidden state (ridge regression, closed form) and writes it into the two output rows that decide Yes vs No.

What that buys:

- **Cheap**: closed-form fit, CPU only, seconds to minutes.
- **Small**: 1-2k parameters, two rows of the output head.
- **Exact and reversible**: the patched model's score equals the linear score to floating-point error, so you can verify the edit and undo it by keeping the original rows.
- **Composable**: one patch per taste (brand A, brand B, a client's editing style), same base model, swap the patch.

What it does not do: it re-weights a decision the model can already see. If the base model cannot tell the options apart, the patch has nothing to work with.

## The example: a branding agent

The agent takes labeled examples of your taste (taglines rated good or bad), fits the patch, applies it to the real weights, verifies the edit, and then scores new taglines with the base and the patched model side by side.

- `fit_patch`: fits the patch, reports cross-validated base vs patched AUC, edits the model, verifies the edit, saves the patch.
- `judge_tagline`: scores new taglines with the base and the patched model.

On the bundled dataset (114 real SaaS taglines, good vs bad), the base model's Yes/No score ranks good taglines at 0.41 AUC, worse than chance. After the patch, about 0.73.

## Same technique, other tastes

The patch does not know what a tagline is. Any labelled "which of these two is better" set works, as long as the base model can see the difference.

Measured with the same worker (5-fold x 4 repeats, ridge on the final-layer hidden state, regularization by inner CV):

| Base model | Rows patched | AUC before | AUC after |
| --- | --- | --- | --- |
| SmolLM2-135M-Instruct | 1,152 | 0.41 | 0.73 |
| Gemma 3 270M (it) | 1,280 | 0.58 | 0.70 |

`AUC before` is the base model's own Yes/No logit difference. `AUC after` is that same score plus `h @ v` from the fold's own patch, which is what the edited model computes: the worker edits the two output rows, re-runs the model, and checks the two agree. Qwen2.5-0.5B-Instruct is not listed: we had numbers for it, but they did not come from this worker and we could not reproduce them, so we do not quote them.


The case that motivates it: a video harness (an agent that renders short videos, like an MCP server wrapping ffmpeg) generates several candidate edits of the same brief, a small patched model scores each one against a written brandguide, and the harness renders the winner at full quality. The labels are edits that follow the brandguide versus edits that break it; the patch learns the guide's taste once and scores new cuts with it. See [docs/video-harness.md](docs/video-harness.md) for that walkthrough.

## The example, measured on real renders

The harness was run end to end on 146 rendered edits of public-domain footage, each one measured from the finished file against a ten-rule brandguide and labelled by an LLM judge. Same patch, three ways of describing the same render:

| input to the model | base AUC | patched AUC |
| --- | --- | --- |
| explicit measurable criteria | 0.945 +/- 0.035 | 0.946 +/- 0.054 |
| numeric summary of the render | 0.840 +/- 0.067 | 0.840 +/- 0.080 |
| natural-language description | 0.413 +/- 0.076 | 0.896 +/- 0.046 |

The first two rows are the honest limit: where the criterion is already a number, OHP adds nothing. The third row is where it pays off, and even there part of the gain is that natural language is harder for the base model than numbers, not that the patch learned to see. Full write-up, limits included: [docs/real-renders-example.md](docs/real-renders-example.md). The patch and both 720p renders are in `examples/`.

### Before and after, same brief

Twenty-four versions of one brief were rendered from public-domain footage, measured from the finished files and scored against a written brand guide. These are the two that the base model and the patched model each ranked first. Both are real renders of the same brief, 720x1280, twelve seconds.

| | base model | with the OHP patch |
| --- | --- | --- |
| pick | v01 | v04 |
| judged aesthetic (1-5) | 1 | 3 |
| measured compliance with the guide | 0.30 | 0.70 |
| mean judged aesthetic of the top 3 | 2.00 | 2.67 |
| what you see | 9-word captions in full caps, clipped by the bottom edge, four shots of three seconds | 6-word captions inside the safe area, seven shots of 1.75 seconds, 83% of cuts on the beat |

- [the base model's pick](https://franprzdev.github.io/ohp-brand-agent/media/ohp-base-720p.mp4) (`examples/ohp-base-720p.mp4`)
- [the patched model's pick](https://franprzdev.github.io/ohp-brand-agent/media/ohp-patched-720p.mp4) (`examples/ohp-final-720p.mp4`)

The clipping in the first one is a real defect of that render, not a staged edit. The base model scored it first anyway, which is the problem the patch fixes. On this run the patched judge's top 3 average 2.67 against the base judge's 2.00; one run of 24 variants is a data point, not a guarantee.

## The feedback loop

![The feedback loop: brief, candidates, patched judge, plain-language review, refit](docs/media/ohp-loop.svg)

`feedback_loop` closes the cycle with a person instead of a dataset. The agent shows a batch of candidates scored by the current patch, the user says which ones are wrong and why in plain language, and the agent turns that into labels, refits the patch on top of the bundled dataset and shows the new order.

What makes it a loop and not a script: it decides when there is enough signal to refit, it asks for the reason when a rejection has none, and it stops when the labels are already ordered.

    OHP_MODEL=unsloth/gemma-3-270m-it .venv/bin/python worker/ohp_loop.py start --state .ohp-loop/state.json --n 8
    OHP_MODEL=unsloth/gemma-3-270m-it .venv/bin/python worker/ohp_loop.py feedback --state .ohp-loop/state.json --json feedback.json --out .ohp-loop/patch.npz

Each round reports the human AUC before and after, a leave-one-out AUC over the human labels, and the cross-validated AUC on the bundled dataset. The last one matters: once the human labels outweigh the dataset, the patch follows the person and the dataset number drops. That trade is printed with every round, not hidden.

## Tools

- `fit_patch`: fits the patch, reports cross-validated base vs patched AUC, edits the model, verifies the edit, saves the patch.
- `judge_tagline`: scores new taglines with the base and the patched model side by side.

## MCP server

`agent/channels/mcp.ts` publishes the agent as an MCP server at `/eve/v1/mcp` (auth: `localDev()`, development only).

## Run

Needs Node 24+ and Python 3.10+.

    npm install
    python3 -m venv .venv
    .venv/bin/pip install -r worker/requirements.txt
    npx eve dev

Then ask: "Fit the patch and tell me what changed", or "Judge these taglines: ...".

The model (SmolLM2-135M-Instruct, ~270 MB) downloads from Hugging Face on the first fit. Set `OHP_MODEL` to fit a different base model (for example `unsloth/gemma-3-270m-it`).

By default the agent runs on the Vercel AI Gateway model `openai/gpt-6-luna-fast` (connect with `/login`). For a fully free local run, set `TOKENHARBOR_API_KEY` ([tokenharbor.ai](https://tokenharbor.ai), free account, no card) and the agent switches to `deepseek-v4.1-flash:free` automatically. Free routes may use what you send for their own training; everything this agent sends is public data anyway.

## Reproduce the patch

The committed `worker/artifacts/patch.npz` comes from the worker in this repo, not from a notebook:

    .venv/bin/python worker/ohp_worker.py fit --data data/taglines.jsonl

It prints the cross-validated base and patched AUC (0.406 +/- 0.106 and 0.727 +/- 0.113 on SmolLM2-135M, the default model) and rewrites `worker/artifacts/patch.npz` and `meta.json`, which records the model it was fitted on. Set `OHP_MODEL` to fit a different base model, for example `OHP_MODEL=unsloth/gemma-3-270m-it` for 0.582 +/- 0.087 to 0.704 +/- 0.080; the judge then loads that model from the patch. On CPU it takes a few minutes: 114 forward passes plus the folds. If the number you get differs, the artifact is stale, not the claim.

## Demo

`demo/ohp_demo.py` serves a local page where the base model and the patched model rank the same taglines side by side, with the rated label on each. See `demo/README.md`.

## Data and limits


`data/taglines.jsonl` is a copy of Hanno-Labs/saas-taglines-rated (CC-BY-4.0): 158 SaaS taglines with quality labels 1-5 assigned by one LLM judge, not by people. Good = 4-5, bad = 1-2, 3s dropped (n=114). The patch partly learns that judge's taste. Fold spread is about +/-0.08 AUC; there is no independent test set; the evaluation classifies, it does not generate. To teach the patch your own taste, fit it on 60-100 examples you labeled yourself.

Built for the eve Builder Challenge.
