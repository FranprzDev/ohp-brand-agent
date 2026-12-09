import { defineTool } from "eve/tools";
import { z } from "zod";
import { parseLastJson, pythonBin, shq } from "../../lib/worker";

export default defineTool({
  description:
    "Judge one to five new taglines with the base model and with the OHP-patched model. Returns for each tagline the raw Yes-minus-No score of both models, the ranking under each model, and the median scores of good and bad taglines for context. Requires a fitted patch (run fit_patch first).",
  inputSchema: z.object({ taglines: z.array(z.string()).min(1).max(5) }),
  async execute({ taglines }, ctx) {
    const sandbox = await ctx.getSandbox();
    const args = taglines.map(shq).join(" ");
    const r = await sandbox.run({ command: `${pythonBin()} worker/ohp_worker.py judge ${args}` });
    if (r.exitCode !== 0) throw new Error(`judge failed (exit ${r.exitCode}): ${r.stderr.slice(-600)}`);
    return parseLastJson(r.stdout);
  },
});
