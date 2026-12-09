export function shq(s: string): string {
  return `'${s.replace(/'/g, `'\\''`)}'`;
}

export function parseLastJson(stdout: string): any {
  const line = stdout.trim().split("\n").filter((l) => l.startsWith("{")).pop();
  if (!line) throw new Error(`worker returned no JSON: ${stdout.slice(-400)}`);
  try { return JSON.parse(line); } catch { throw new Error(`bad worker JSON: ${line.slice(0, 300)}`); }
}

export function pythonBin(): string {
  return process.env.OHP_PYTHON ?? ".venv/bin/python";
}
