#!/usr/bin/env node
/**
 * Runs Neural Observatory's TypeScript browser engine (seqVlaBrowser.ts) inside Node 22
 * against the exported seqvla_bundle.json for exact Python <-> Browser 1:1 parity checks.
 *
 * Input (stdin): JSON array of test case specs:
 *   { name, prompt, objects, interventions?, max_steps?, start_arm?, perturbations?, open_loop_frozen_vision?, inspect? }
 * Output (stdout): JSON array of compact rollout + neuron inspection summaries.
 */
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { fileURLToPath, pathToFileURL } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, "..");

const esbuildPath = path.join(repoRoot, "frontend", "node_modules", "esbuild", "lib", "main.js");
const esbuild = await import(pathToFileURL(esbuildPath).href);

const tsEntry = path.join(repoRoot, "frontend", "src", "engine", "seqVlaBrowser.ts");
const tmpOut = path.join(os.tmpdir(), `seqvla-browser-parity-${process.pid}.mjs`);

try {
  await esbuild.build({
    entryPoints: [tsEntry],
    bundle: true,
    format: "esm",
    platform: "neutral",
    target: "es2022",
    outfile: tmpOut,
    logLevel: "silent",
  });

  const engine = await import(pathToFileURL(tmpOut).href);
  const bundlePath = path.join(repoRoot, "frontend", "public", "seqvla_bundle.json");
  const bundle = JSON.parse(fs.readFileSync(bundlePath, "utf8"));

  const stdinChunks = [];
  for await (const chunk of process.stdin) {
    stdinChunks.push(chunk);
  }
  const cases = JSON.parse(Buffer.concat(stdinChunks).toString("utf8"));

  const results = cases.map((c) => {
    const ep = engine.runEpisodeInBrowser(
      bundle,
      c.prompt,
      c.objects,
      c.interventions ?? {},
      c.max_steps ?? 18,
      {
        startArm: c.start_arm,
        perturbations: c.perturbations ?? [],
        openLoopFrozenVision: Boolean(c.open_loop_frozen_vision),
      }
    );

    const inspections = (c.inspect ?? []).map((q) => {
      const stepIdx = Math.min(q.step, ep.steps.length - 1);
      const detail = engine.inspectNeuronInBrowser(
        bundle,
        ep.episode_id,
        stepIdx,
        q.layer,
        q.index
      );
      return { query: q, detail };
    });

    return {
      name: c.name,
      outcome: ep.outcome,
      grasped_object_id: ep.grasped_object_id,
      max_lifted_height: ep.max_lifted_height,
      phase_timeline: ep.phase_timeline,
      steps: ep.steps.map((s) => ({
        step: s.step,
        phase: s.phase,
        action_name: s.action_name,
        match_confidence: s.match_confidence,
        attended_xy: s.attended_xy,
        frame_pixel_delta: s.frame_pixel_delta,
        command: s.command,
        explanation: s.explanation,
        arm: s.arm,
        delta: s.delta,
        gripper_cmd: s.gripper_cmd,
        h1_edges: s.edges.h1.map((row) => row.map((e) => e.src)),
        h2_edges: s.edges.h2.map((row) => row.map((e) => e.src)),
        phase_edges: s.edges.phase.map((row) => row.map((e) => e.src)),
        motor_edges: s.edges.motor.map((row) => row.map((e) => e.src)),
      })),
      inspections,
    };
  });

  process.stdout.write(JSON.stringify(results));
} finally {
  if (fs.existsSync(tmpOut)) {
    fs.unlinkSync(tmpOut);
  }
}
