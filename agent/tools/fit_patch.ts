import { defineTool } from "eve/tools";
import { z } from "zod";
import { parseLastJson, pythonBin } from "../../lib/worker";

export default defineTool({
  description:
    "Fit the OHP patch on the bundled SaaS taglines dataset: loads SmolLM2-135M-Instruct, runs cross-validation (base vs patched AUC), edits the two output rows (Yes/No) of the model head, verifies the edit reproduces the linear score exactly, and saves the patch for judge_tagline. Takes about 1-3 minutes (longer the first time, while the model downloads). Run it once before judging new taglines.",
  inputSchema: z.object({}),
  async execute(_input, ctx) {
    const sandbox = await ctx.getSandbox();
    const r = await sandbox.run({
      command: `${pythonBin()} worker/ohp_worker.py fit --data data/taglines.jsonl`,
    });
    if (r.exitCode !== 0) throw new Error(`fit failed (exit ${r.exitCode}): ${r.stderr.slice(-600)}`);
    return parseLastJson(r.stdout);
  },
});
