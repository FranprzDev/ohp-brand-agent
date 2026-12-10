import { defineTool } from "eve/tools";
import { z } from "zod";
import { parseLastJson, pythonBin, shq } from "../../lib/worker";

const STATE = ".ohp-loop/state.json";

export default defineTool({
  description:
    "Run the human-in-the-loop round: action=start scores a fresh batch of candidates with the current patch and returns them for the user to review; action=feedback takes the user's plain-language verdicts on that batch, turns them into labels, refits the patch on top of the bundled dataset and returns the new order with the measured movement (human AUC before/after, leave-one-out, dataset CV) and a decision to continue, ask a question or stop. Use start once, then feedback for every round.",
  inputSchema: z.object({
    action: z.enum(["start", "feedback"]),
    n: z.number().int().min(2).max(12).optional(),
    feedback: z
      .array(
        z.object({
          tagline: z.string(),
          verdict: z.enum(["reject", "accept"]),
          reason: z.string().describe("The user's own words for why"),
        }),
      )
      .optional(),
  }),
  async execute({ action, n, feedback }, ctx) {
    const sandbox = await ctx.getSandbox();
    await sandbox.run({ command: `mkdir -p .ohp-loop` });
    let cmd: string;
    if (action === "start") {
      const carry = `--carry ${STATE}`;
      cmd = `${pythonBin()} worker/ohp_loop.py start --state ${STATE} --n ${n ?? 8} ${carry}`;
    } else {
      if (!feedback?.length) throw new Error("feedback needs at least one verdict");
      const file = `.ohp-loop/feedback.json`;
      await sandbox.run({ command: `cat > ${file} <<'JSON'\n${JSON.stringify(feedback)}\nJSON` });
      cmd = `${pythonBin()} worker/ohp_loop.py feedback --state ${STATE} --json ${file} --out .ohp-loop/patch.npz`;
    }
    const r = await sandbox.run({ command: cmd });
    if (r.exitCode !== 0) throw new Error(`loop ${action} failed (exit ${r.exitCode}): ${r.stderr.slice(-600)}`);
    return parseLastJson(r.stdout);
  },
});
