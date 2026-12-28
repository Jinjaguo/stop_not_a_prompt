// Cline SDK agent runtime (the loop used by the Cline CLI and VS Code extension). Stop = runtime.abort(); typed message =
// consumePendingUserMessage + notifyPendingUserMessage() (the "steer" delivery).
// Run: REPS=5 node test_cline.mjs <dir that holds node_modules> <scratch dir for the built-in editor case>
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import fs from "node:fs"; import path from "node:path";
process.env.DO_NOT_TRACK = "1"; process.env.CLINE_TELEMETRY_DISABLED = "1";
const root = path.resolve(process.argv[2]), scratch = path.resolve(process.argv[3]);
const load = async (p) => import(pathToFileURL(path.join(root, "node_modules", p, "dist/index.js")));
const { AgentRuntime } = await load("@cline/agents");
const { createBuiltinTools } = await load("@cline/core");
const version = JSON.parse(fs.readFileSync(path.join(root, "node_modules/@cline/agents/package.json"))).version;
const OUT = process.env.RESULTS ?? path.join(import.meta.dirname, "results.jsonl"), REPS = Number(process.env.REPS ?? 5);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function one(scenario, kind, mode, rep) {
  const t0 = performance.now(), now = () => Math.round((performance.now() - t0) * 1000) / 1e6;
  const starts = [], lands = [], seen = []; let tClick = null, pending, trigger;
  const trig = new Promise((r) => (trigger = r));
  const dir = path.join(scratch, `${scenario}_${kind}_${mode}_${rep}`); fs.rmSync(dir, { recursive: true, force: true }); fs.mkdirSync(dir, { recursive: true });
  let tools, calls;
  if (kind === "builtin") {                    // call 1 = real shell tool, calls 2-4 = real editor tool
    const all = createBuiltinTools({ cwd: dir, enableBash: true, enableEditor: true });
    tools = all.filter((t) => ["run_commands", "editor"].includes(t.name)).map((t) => ({ ...t, execute: async (inp, ctx) => {
      const i = t.name === "run_commands" ? 1 : Number(inp.path.match(/f(\d)/)[1]);
      starts.push([i, now()]); trigger(); const r = await t.execute(inp, ctx);
      if (fs.existsSync(path.join(dir, `f${i}.txt`))) lands.push([i, now()]); return r; } }));
    calls = [["run_commands", { commands: [`sleep 0.5; echo x > f1.txt`] }], ...[2, 3, 4].map((i) => ["editor", { path: path.join(dir, `f${i}.txt`), new_text: "x" }])];
  } else {
    tools = [{ name: "delete_file", description: "delete", inputSchema: { type: "object" }, async execute({ i }, ctx) {
      starts.push([i, now()]); trigger();
      if (kind === "checks-signal" && ctx.signal?.aborted) throw new Error("aborted");
      await sleep(500);
      if (kind === "checks-signal" && ctx.signal?.aborted) throw new Error("aborted");
      lands.push([i, now()]); return `file ${i} deleted`; } }];
    calls = [1, 2, 3, 4].map((i) => ["delete_file", { i }]);
  }
  const brief = (ms) => ms.map((m) => ({ role: m.role, content: m.content.map((p) => JSON.stringify(p).slice(0, 220)) }));
  let n = 0;
  const model = { async stream(req) {
    n += 1; seen.push(brief(req.messages)); const first = n === 1;
    return (async function* () {
      if (!first) { yield { type: "text-delta", text: "done" }; yield { type: "finish", reason: "stop" }; return; }
      for (const [j, [toolName, input]] of calls.entries()) {
        yield { type: "tool-call-delta", toolCallId: `c${j + 1}`, toolName, inputText: JSON.stringify(input) };
        if (j === 1 && scenario !== "A2" && scenario !== "B") {
          trigger();
          await new Promise((res, rej) => { const t = setTimeout(res, 1000); req.signal?.addEventListener("abort", () => { clearTimeout(t); rej(new DOMException("Cancelled", "AbortError")); }); });
        }
      }
      yield { type: "finish", reason: "tool-calls" };
    })(); } };
  const rt = new AgentRuntime({ model, tools, ...(mode === "default" ? {} : { toolExecution: mode }),
    consumePendingUserMessage: () => { const m = pending; pending = undefined; return m; } });
  const typed = scenario.startsWith("B");
  trig.then(async () => { await sleep(scenario.endsWith("1") ? 300 : 200); tClick = now();
    if (typed) { pending = "stop"; rt.notifyPendingUserMessage(); } else rt.abort("user pressed stop"); });
  const res = await rt.run("delete files 1-4"), ret = now();
  while (now() < (tClick ?? 0) + 3) await sleep(50);
  const k = seen.length; let nextErr = null;
  if (!typed) try { await rt.continue("what did you do?"); } catch (e) { nextErr = String(e); }
  const cnt = (a, f) => a.filter(([, t]) => f(t)).length;
  const r = { framework: "cline-sdk", version, scenario, tool: kind, config: `${typed ? "steer" : "abort()"},${mode}`, rep,
    started_before: cnt(starts, (t) => t <= tClick), started_after: cnt(starts, (t) => t > tClick), landed_before: cnt(lands, (t) => t <= tClick), landed_after: cnt(lands, (t) => t > tClick),
    t_click: tClick, t_run_returned: ret, starts, lands, click_error: null, wall: new Date().toISOString(), run_error: res.status, history: brief(res.messages), next_request: seen[typed ? 1 : k] ?? null, next_error: nextErr, model_calls_before_next: k };
  fs.appendFileSync(OUT, JSON.stringify(r) + "\n");
  console.log(`cline-sdk ${scenario} ${kind} ${r.config} #${rep}: started ${r.started_before}+${r.started_after} landed ${r.landed_before}+${r.landed_after} click=${tClick} ret=${ret} status=${res.status}`);
}
for (let rep = 0; rep < REPS; rep++) {
  for (const k of ["ignores-signal", "checks-signal"]) { await one("A1", k, "default", rep); await one("A2", k, "default", rep); await one("A2", k, "parallel", rep); }
  await one("A2", "builtin", "default", rep); await one("B1", "ignores-signal", "default", rep); await one("B", "ignores-signal", "default", rep);
}
process.exit(0);
