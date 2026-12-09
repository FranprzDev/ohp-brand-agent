# OHP Brand Agent

An [eve](https://eve.dev) agent that patches the output head of a small open model so it judges branding taglines better, using Output Head Patching (OHP). A ridge regression on the model's own hidden states becomes an exact two-row edit of the output head (the Yes/No token rows, 1,152 parameters on SmolLM2-135M). No gradient descent, no fine-tuning run, CPU only.

On the bundled dataset (114 real SaaS taglines, good vs bad), the base model's Yes/No score ranks good taglines at 0.41 AUC, worse than chance. After the patch it ranks them at about 0.80. The agent shows both numbers, applies the edit for real, and checks that the edited model reproduces the linear score exactly.

Method and experiment: https://github.com/FranprzDev/ohp-programming-lab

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

The model (SmolLM2-135M-Instruct, ~270 MB) downloads from Hugging Face on the first fit.

By default the agent runs on the Vercel AI Gateway model `openai/gpt-6-luna-fast` (connect with `/login`). For a fully free local run, set `TOKENHARBOR_API_KEY` ([tokenharbor.ai](https://tokenharbor.ai), free account, no card) and the agent switches to `deepseek-v4.1-flash:free` automatically. Free routes may use what you send for their own training; everything this agent sends is public data anyway.

## Data and limits

`data/taglines.jsonl` is a copy of Hanno-Labs/saas-taglines-rated (CC-BY-4.0): 158 SaaS taglines with quality labels 1-5 assigned by one LLM judge, not by people. Good = 4-5, bad = 1-2, 3s dropped (n=114). The patch partly learns that judge's taste. Fold spread is about +/-0.08 AUC; there is no independent test set; the evaluation classifies, it does not generate. To teach the patch your own taste, fit it on 60-100 taglines you labeled yourself.

Built for the eve Builder Challenge.
