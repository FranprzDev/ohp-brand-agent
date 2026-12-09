import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { defineAgent } from "eve";

const zen = createOpenAICompatible({
  name: "opencode-zen",
  baseURL: "https://opencode.ai/zen/v1",
  apiKey: process.env.OPENCODE_API_KEY,
  includeUsage: true,
});

const tokenharbor = createOpenAICompatible({
  name: "tokenharbor",
  baseURL: "https://tokenharbor.ai/v1",
  apiKey: process.env.TOKENHARBOR_API_KEY,
  includeUsage: true,
});

export default defineAgent({
  model: process.env.OPENCODE_API_KEY
    ? zen("muse-ember-1.1-free")
    : process.env.TOKENHARBOR_API_KEY
      ? tokenharbor("deepseek-v4.1-flash:free")
      : "openai/gpt-6-luna-fast",
  reasoning: "high",
  modelContextWindowTokens: 128_000,
});
