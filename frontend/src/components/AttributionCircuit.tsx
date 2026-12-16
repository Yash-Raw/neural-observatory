import React, { useMemo, useState } from "react";
import { linkHorizontal } from "d3-shape";
import { Ban, GitBranch, X } from "lucide-react";
import type {
  AttentionSource,
  EpisodeResponse,
  EpisodeStep,
  NeuronLayer,
  PhaseName,
  SelectedNeuron,
  TraceTarget,
} from "../types";

const W = 760;
const H = 430;

const PHASE_SHORT: Record<PhaseName, string> = {
  HOLD: "HOLD",
  NAVIGATE: "NAVIGATE",
  DESCEND: "DESCEND",
  GRASP: "GRASP",
  LIFT: "LIFT",
  PUSH_SLIDE: "PUSH",
  DONE: "DONE",
};

const PHASE_INK: Record<PhaseName, string> = {
  HOLD: "#B8333D",
  NAVIGATE: "#28598A",
  DESCEND: "#B47412",
  GRASP: "#1A6B5C",
  LIFT: "#6B428A",
  PUSH_SLIDE: "#28598A",
  DONE: "#1A6B5C",
};

const MOTOR_LABELS = ["ΔX", "ΔY", "ΔZ", "GRIP"];

const bezierLink = linkHorizontal<{ source: [number, number]; target: [number, number] }, [number, number]>()
  .x((d) => d[0])
  .y((d) => d[1]);

function curvePath(x1: number, y1: number, x2: number, y2: number): string {
  return bezierLink({ source: [x1, y1], target: [x2, y2] }) ?? "";
}

function yPositions(count: number, yTop: number, yBot: number): number[] {
  if (count <= 1) return [(yTop + yBot) / 2];
  return Array.from({ length: count }, (_, i) => yTop + (i / (count - 1)) * (yBot - yTop));
}

type HoverInfo = {
  code: string;
  role: string;
  value: string;
};

type Props = {
  episode: EpisodeResponse | null;
  step: EpisodeStep | null;
  selectedNeuron: SelectedNeuron | null;
  onSelectNeuron: (layer: NeuronLayer, index: number) => void;
  tracedTarget: TraceTarget;
  onTraceTarget: (target: TraceTarget) => void;
  autoTrace: boolean;
  onToggleAutoTrace: () => void;
  interventions: Record<string, number>;
  onSelectWordAttention: (src: AttentionSource) => void;
};

export default function AttributionCircuit({
  episode,
  step,
  selectedNeuron,
  onSelectNeuron,
  tracedTarget,
  onTraceTarget,
  autoTrace,
  onToggleAutoTrace,
  interventions,
  onSelectWordAttention,
}: Props) {
  const [hovered, setHovered] = useState<HoverInfo | null>(null);

  const effectiveTrace: TraceTarget = useMemo(() => {
    if (tracedTarget) return tracedTarget;
    if (autoTrace && step) return { kind: "phase", index: step.phase_index };
    return null;
  }, [tracedTarget, autoTrace, step]);

  const layout = useMemo(() => {
    const imgYs = yPositions(8, 52, 212);
    const wordCount = Math.max(1, Math.min(4, step?.tokens.length ?? 3));
    const wordYs = yPositions(wordCount, 248, 344);

    const fusionYs: number[] = [
      ...yPositions(15, 44, 214),
      ...yPositions(5, 238, 294),
      ...yPositions(5, 318, 396),
    ];

    const h1Ys = yPositions(24, 44, 396);
    const h2Ys = yPositions(16, 56, 384);
    const phaseYs = yPositions(7, 48, 250);
    const motorYs = yPositions(4, 286, 392);

    return {
      xImg: 56,
      xFus: 196,
      xH1: 356,
      xH2: 500,
      xOut: 642,
      imgYs,
      wordYs,
      fusionYs,
      h1Ys,
      h2Ys,
      phaseYs,
      motorYs,
    };
  }, [step?.tokens.length]);

  const trace = useMemo(() => {
    if (!effectiveTrace || !step) return null;
    const h2Set = new Set<number>();
    const h1Set = new Set<number>();
    const fusSet = new Set<number>();
    const activeEdgeKeys = new Set<string>();

    const outLinks =
      effectiveTrace.kind === "phase"
        ? step.edges.phase[effectiveTrace.index] ?? []
        : step.edges.motor[effectiveTrace.index] ?? [];
    const prefix = effectiveTrace.kind === "phase" ? "ph" : "mt";

    for (const edge of outLinks.slice(0, 3)) {
      if (Math.abs(edge.contribution) < 0.04) continue;
      h2Set.add(edge.src);
      activeEdgeKeys.add(`${prefix}-${effectiveTrace.index}-${edge.src}`);
    }

    for (const h2Idx of h2Set) {
      const links = step.edges.h2[h2Idx] ?? [];
      for (const edge of links.slice(0, 3)) {
        if (Math.abs(edge.contribution) < 0.04) continue;
        h1Set.add(edge.src);
        activeEdgeKeys.add(`h2-${h2Idx}-${edge.src}`);
      }
    }

    for (const h1Idx of h1Set) {
      const links = step.edges.h1[h1Idx] ?? [];
      for (const edge of links.slice(0, 3)) {
        if (Math.abs(edge.contribution) < 0.04) continue;
        fusSet.add(edge.src);
        activeEdgeKeys.add(`h1-${h1Idx}-${edge.src}`);
      }
    }

    return { h2Set, h1Set, fusSet, activeEdgeKeys };
  }, [effectiveTrace, step]);

  const vEnergies = (step?.vision_maps ?? Array.from({ length: 8 }, () => [[0]])).map((ch) => {
    let s = 0;
    let n = 0;
    for (const r of ch) {
      for (const v of r) {
        s += Math.abs(v);
        n += 1;
      }
    }
    return n ? s / n : 0;
  });
  const vMax = Math.max(0.001, ...vEnergies);

  const fusItems = step?.fusion ?? [];
  const fusVals = fusItems.map((f) => f.value);
  const fusMax = Math.max(0.001, ...fusVals.map(Math.abs));
  const h1Vals = step?.activations.hidden_1 ?? Array(24).fill(0);
  const h1Max = Math.max(0.001, ...h1Vals);
  const h2Vals = step?.activations.hidden_2 ?? Array(16).fill(0);
  const h2Max = Math.max(0.001, ...h2Vals);

  const phaseNames = episode?.phase_names ?? ["HOLD", "NAVIGATE", "DESCEND", "GRASP", "LIFT", "PUSH_SLIDE", "DONE"];
  const phaseProbs = step?.phase_probabilities ?? Array(7).fill(0);
  const motorVals = step ? [step.delta.dx, step.delta.dy, step.delta.dz, step.gripper_cmd] : [0, 0, 0, 0];

  const ablatedCount = Object.keys(interventions).length;
  const fusionInk = (cat: string) =>
    cat === "state" ? "#B47412" : cat === "lang" ? "#1A6B5C" : "#28598A";

  return (
    <div className="pane-inner">
      <div className="pane-header">
        <div className="pane-title-block">
          <span className="pane-index">02</span>
          <h2>VLM Attribution Circuit</h2>
        </div>

        <div className="circuit-actions">
          <button
            type="button"
            className={`tool-btn ${autoTrace && !tracedTarget ? "active" : ""}`}
            onClick={() => {
              onTraceTarget(null);
              onToggleAutoTrace();
            }}
            disabled={!step}
          >
            <GitBranch size={12} /> {autoTrace && !tracedTarget ? "Tracing active phase" : "Auto-trace"}
          </button>

          {tracedTarget && (
            <button type="button" className="tool-btn active" onClick={() => onTraceTarget(null)}>
              <X size={12} /> Unpin{" "}
              {tracedTarget.kind === "phase"
                ? PHASE_SHORT[phaseNames[tracedTarget.index] as PhaseName]
                : MOTOR_LABELS[tracedTarget.index]}
            </button>
          )}

          {ablatedCount > 0 && (
            <span className="status-tag danger">
              <Ban size={11} /> {ablatedCount} intervened
            </span>
          )}
        </div>
      </div>

      {/* Inline Hover / Specimen Readout Strip */}
      <div className="circuit-readout">
        {hovered ? (
          <span>
            <strong className="mono">{hovered.code}</strong> — {hovered.role}{" "}
            <code className="readout-val">{hovered.value}</code>
          </span>
        ) : (
          <span className="muted">
            Curves encode exact PyTorch attribution <code>wᵢ·xᵢ</code>. Click any neuron for math &amp; knockout; click any output head to trace backwards.
          </span>
        )}
        <div className="legend-inline">
          <span><i style={{ background: "#1A6B5C" }} /> Excitatory (+)</span>
          <span><i style={{ background: "#B8333D" }} /> Inhibitory (−)</span>
          <span><i style={{ background: "#B47412" }} /> Arm State</span>
        </div>
      </div>

      {/* Clean White Drafting Canvas */}
      <div className="circuit-canvas">
        <svg viewBox={`0 0 ${W} ${H}`} className="circuit-svg" role="img" aria-label="VLM Attribution Graph">
          {/* Architectural vertical column guidelines */}
          <g className="draft-guides">
            {[layout.xImg, layout.xFus, layout.xH1, layout.xH2].map((x) => (
              <line key={x} x1={x} y1={32} x2={x} y2={H - 16} stroke="#EFECE5" strokeWidth="1" />
            ))}
            <line x1={layout.xOut - 40} y1={268} x2={W - 14} y2={268} stroke="#E5E1D8" strokeDasharray="3 3" />
          </g>

          {/* Column Headers */}
          <g className="draft-headers">
            <text x={layout.xImg} y={20} textAnchor="middle">INPUT TOKENS</text>
            <text x={layout.xFus} y={20} textAnchor="middle">FUSION &amp; STATE (25)</text>
            <text x={layout.xH1} y={20} textAnchor="middle">LAYER 1 (24)</text>
            <text x={layout.xH2} y={20} textAnchor="middle">LAYER 2 (16)</text>
            <text x={layout.xOut + 24} y={20} textAnchor="middle">DECISION &amp; MOTOR</text>
          </g>

          {/* Fusion Group Annotations */}
          <g className="draft-sub">
            <text x={layout.xFus - 14} y={130} textAnchor="end" fill="#28598A">VISION</text>
            <text x={layout.xFus - 14} y={268} textAnchor="end" fill="#1A6B5C">LANG</text>
            <text x={layout.xFus - 14} y={358} textAnchor="end" fill="#B47412">ARM</text>
          </g>

          {/* Input -> Fusion D3 Bézier curves */}
          {step &&
            layout.imgYs.map((iy, i) => {
              const eNorm = vEnergies[i] / vMax;
              if (eNorm < 0.22) return null;
              const fy = layout.fusionYs[(i * 2) % 14];
              return (
                <path
                  key={`iv-${i}`}
                  d={curvePath(layout.xImg + 8, iy, layout.xFus - 7, fy)}
                  fill="none"
                  stroke="#28598A"
                  strokeWidth={0.6 + eNorm * 1.1}
                  opacity={trace ? 0.08 : 0.14 + eNorm * 0.24}
                />
              );
            })}
          {step &&
            layout.wordYs.map((wy, i) => {
              const tw = step.tokens[i]?.weight ?? 0;
              if (tw < 0.08) return null;
              const fy = layout.fusionYs[15 + (i % 5)];
              return (
                <path
                  key={`wv-${i}`}
                  d={curvePath(layout.xImg + 44, wy, layout.xFus - 7, fy)}
                  fill="none"
                  stroke="#1A6B5C"
                  strokeWidth={0.8 + tw * 1.8}
                  opacity={trace ? 0.15 : 0.24 + tw * 0.45}
                />
              );
            })}

          {/* Fusion -> H1 Real Attribution Curves */}
          {step?.edges.h1.map((links, h1Idx) =>
            links.map((edge) => {
              const mag = Math.min(1, Math.abs(edge.contribution) / 2.2);
              if (mag < 0.05) return null;
              const inTrace = trace?.activeEdgeKeys.has(`h1-${h1Idx}-${edge.src}`) ?? false;
              const op = trace ? (inTrace ? 0.85 : 0.05) : 0.12 + mag * 0.42;
              return (
                <path
                  key={`h1e-${h1Idx}-${edge.src}`}
                  d={curvePath(layout.xFus + 6, layout.fusionYs[edge.src], layout.xH1 - 7, layout.h1Ys[h1Idx])}
                  fill="none"
                  stroke={edge.contribution >= 0 ? "#1A6B5C" : "#B8333D"}
                  strokeWidth={inTrace ? 1.2 + mag * 2.2 : 0.5 + mag * 1.4}
                  opacity={op}
                />
              );
            })
          )}

          {/* H1 -> H2 Real Attribution Curves */}
          {step?.edges.h2.map((links, h2Idx) =>
            links.map((edge) => {
              const mag = Math.min(1, Math.abs(edge.contribution) / 2.2);
              if (mag < 0.05) return null;
              const inTrace = trace?.activeEdgeKeys.has(`h2-${h2Idx}-${edge.src}`) ?? false;
              const op = trace ? (inTrace ? 0.88 : 0.05) : 0.14 + mag * 0.44;
              return (
                <path
                  key={`h2e-${h2Idx}-${edge.src}`}
                  d={curvePath(layout.xH1 + 7, layout.h1Ys[edge.src], layout.xH2 - 7, layout.h2Ys[h2Idx])}
                  fill="none"
                  stroke={edge.contribution >= 0 ? "#1A6B5C" : "#B8333D"}
                  strokeWidth={inTrace ? 1.3 + mag * 2.3 : 0.6 + mag * 1.5}
                  opacity={op}
                />
              );
            })
          )}

          {/* H2 -> Phase Head Curves */}
          {step?.edges.phase.map((links, phIdx) =>
            links.map((edge) => {
              const mag = Math.min(1, Math.abs(edge.contribution) / 2.4);
              if (mag < 0.06) return null;
              const inTrace = trace?.activeEdgeKeys.has(`ph-${phIdx}-${edge.src}`) ?? false;
              const op = trace ? (inTrace ? 0.92 : 0.04) : phIdx === step.phase_index ? 0.28 + mag * 0.52 : 0.07;
              return (
                <path
                  key={`phe-${phIdx}-${edge.src}`}
                  d={curvePath(layout.xH2 + 8, layout.h2Ys[edge.src], layout.xOut - 38, layout.phaseYs[phIdx])}
                  fill="none"
                  stroke={edge.contribution >= 0 ? "#1A6B5C" : "#B8333D"}
                  strokeWidth={inTrace ? 1.5 + mag * 2.4 : 0.6 + mag * 1.6}
                  opacity={op}
                />
              );
            })
          )}

          {/* H2 -> Motor Head Curves */}
          {step?.edges.motor.map((links, mIdx) =>
            links.map((edge) => {
              const mag = Math.min(1, Math.abs(edge.contribution) / 2.0);
              if (mag < 0.06) return null;
              const inTrace = trace?.activeEdgeKeys.has(`mt-${mIdx}-${edge.src}`) ?? false;
              const op = trace ? (inTrace ? 0.92 : 0.04) : 0.14 + mag * 0.38;
              return (
                <path
                  key={`mte-${mIdx}-${edge.src}`}
                  d={curvePath(layout.xH2 + 8, layout.h2Ys[edge.src], layout.xOut - 38, layout.motorYs[mIdx])}
                  fill="none"
                  stroke={edge.contribution >= 0 ? "#B47412" : "#B8333D"}
                  strokeWidth={inTrace ? 1.5 + mag * 2.3 : 0.6 + mag * 1.5}
                  opacity={op}
                />
              );
            })
          )}

          {/* Column 1: Vision Patch Filters */}
          {layout.imgYs.map((y, i) => {
            const norm = vEnergies[i] / vMax;
            return (
              <rect
                key={`img-${i}`}
                x={layout.xImg - 6}
                y={y - 5}
                width={12}
                height={10}
                rx={1.5}
                fill={norm > 0.22 ? "#28598A" : "#E5E2DA"}
                fillOpacity={norm > 0.22 ? 0.25 + norm * 0.75 : 1}
                stroke="#28598A"
                strokeOpacity={0.5}
                strokeWidth={0.9}
                onMouseEnter={() =>
                  setHovered({
                    code: `V1-${i + 1}`,
                    role: "Conv1 visual patch filter",
                    value: vEnergies[i].toFixed(2),
                  })
                }
                onMouseLeave={() => setHovered(null)}
              />
            );
          })}

          {/* Column 1 (bottom): Prompt Word Specimen Pills */}
          {layout.wordYs.map((y, i) => {
            const tok = step?.tokens[i];
            const w = tok?.weight ?? 0.25;
            return (
              <g
                key={`tok-${i}`}
                className="svg-clickable"
                onClick={() => tok && onSelectWordAttention({ kind: "token", index: i })}
                onMouseEnter={() =>
                  setHovered({
                    code: tok ? `"${tok.word}"` : "token",
                    role: "click to project attention onto 3D desk",
                    value: `${Math.round(w * 100)}% wt`,
                  })
                }
                onMouseLeave={() => setHovered(null)}
              >
                <rect
                  x={12}
                  y={y - 10}
                  width={88}
                  height={20}
                  rx={3}
                  fill="#F4F8F7"
                  stroke="#1A6B5C"
                  strokeWidth={0.8 + w * 1.2}
                />
                <text x={56} y={y + 3.5} textAnchor="middle" className="draft-token">
                  {tok?.word ?? "…"}
                </text>
              </g>
            );
          })}

          {/* Column 2: Fusion & Arm State (25) */}
          {layout.fusionYs.map((y, i) => {
            const item = fusItems[i];
            const val = item?.value ?? 0;
            const cat = item?.category ?? "vision";
            const norm = Math.abs(val) / fusMax;
            const inTrace = trace?.fusSet.has(i) ?? true;
            const ink = fusionInk(cat);
            return (
              <g
                key={`fus-${i}`}
                opacity={trace && !inTrace ? 0.22 : 1}
                onMouseEnter={() =>
                  setHovered({
                    code: `F-${i + 1}`,
                    role: item?.label ?? `Fusion ${i + 1}`,
                    value: val.toFixed(2),
                  })
                }
                onMouseLeave={() => setHovered(null)}
              >
                <rect
                  x={layout.xFus - 5}
                  y={y - 4.5}
                  width={10}
                  height={9}
                  rx={1.5}
                  fill={val < -0.15 ? "#B8333D" : ink}
                  fillOpacity={0.18 + norm * 0.82}
                  stroke={inTrace && trace ? ink : "#D2CEC4"}
                  strokeWidth={inTrace && trace ? 1.2 : 0.8}
                />
              </g>
            );
          })}

          {/* Column 3: VLM Policy Layer 1 (24) */}
          {layout.h1Ys.map((y, i) => {
            const val = h1Vals[i] ?? 0;
            const norm = val / h1Max;
            const inTrace = trace?.h1Set.has(i) ?? true;
            const label = episode?.neuron_labels.hidden_1[i] ?? `H1-${i + 1}`;
            const isSel = selectedNeuron?.layer === "hidden_1" && selectedNeuron.index === i;
            const isAblated = `hidden_1:${i}` in interventions;
            return (
              <g
                key={`h1-${i}`}
                className="svg-clickable"
                opacity={isAblated ? 1 : trace && !inTrace ? 0.22 : 1}
                onClick={() => onSelectNeuron("hidden_1", i)}
                onMouseEnter={() =>
                  setHovered({
                    code: `H1-${i + 1}`,
                    role: isAblated ? `${label} [INTERVENED]` : label,
                    value: val > 0.005 ? val.toFixed(2) : "0.00",
                  })
                }
                onMouseLeave={() => setHovered(null)}
              >
                <circle
                  cx={layout.xH1}
                  cy={y}
                  r={3.8 + norm * 4.2}
                  fill={isAblated ? "#FCEBED" : val > 0.01 ? "#141413" : "#F3F1EB"}
                  fillOpacity={isAblated ? 1 : val > 0.01 ? 0.22 + norm * 0.78 : 1}
                  stroke={isAblated ? "#B8333D" : isSel ? "#C84B24" : inTrace && trace ? "#141413" : "#C9C4B8"}
                  strokeWidth={isAblated || isSel ? 1.8 : 1}
                />
                {isAblated && (
                  <line
                    x1={layout.xH1 - 4}
                    y1={y - 4}
                    x2={layout.xH1 + 4}
                    y2={y + 4}
                    stroke="#B8333D"
                    strokeWidth={1.6}
                  />
                )}
              </g>
            );
          })}

          {/* Column 4: VLM Policy Layer 2 (16) */}
          {layout.h2Ys.map((y, i) => {
            const val = h2Vals[i] ?? 0;
            const norm = val / h2Max;
            const inTrace = trace?.h2Set.has(i) ?? true;
            const label = episode?.neuron_labels.hidden_2[i] ?? `H2-${i + 1}`;
            const isSel = selectedNeuron?.layer === "hidden_2" && selectedNeuron.index === i;
            const isAblated = `hidden_2:${i}` in interventions;
            return (
              <g
                key={`h2-${i}`}
                className="svg-clickable"
                opacity={isAblated ? 1 : trace && !inTrace ? 0.22 : 1}
                onClick={() => onSelectNeuron("hidden_2", i)}
                onMouseEnter={() =>
                  setHovered({
                    code: `H2-${i + 1}`,
                    role: isAblated ? `${label} [INTERVENED]` : label,
                    value: val > 0.005 ? val.toFixed(2) : "0.00",
                  })
                }
                onMouseLeave={() => setHovered(null)}
              >
                <rect
                  x={layout.xH2 - 6.5}
                  y={y - 6.5}
                  width={13}
                  height={13}
                  rx={2.5}
                  fill={isAblated ? "#FCEBED" : val > 0.01 ? "#C84B24" : "#F3F1EB"}
                  fillOpacity={isAblated ? 1 : val > 0.01 ? 0.16 + norm * 0.84 : 1}
                  stroke={isAblated ? "#B8333D" : isSel ? "#141413" : inTrace && trace ? "#C84B24" : "#C9C4B8"}
                  strokeWidth={isAblated || isSel ? 1.8 : 1}
                />
                {isAblated && (
                  <line
                    x1={layout.xH2 - 5}
                    y1={y - 5}
                    x2={layout.xH2 + 5}
                    y2={y + 5}
                    stroke="#B8333D"
                    strokeWidth={1.6}
                  />
                )}
              </g>
            );
          })}

          {/* Column 5 (top): Phase Decision Specimen Blocks */}
          {layout.phaseYs.map((y, i) => {
            const name = phaseNames[i] as PhaseName;
            const prob = phaseProbs[i] ?? 0;
            const isWinner = step?.phase_index === i;
            const isTraced = effectiveTrace?.kind === "phase" && effectiveTrace.index === i;
            const ink = PHASE_INK[name] ?? "#1A6B5C";
            const boxX = layout.xOut - 38;
            const boxW = 136;
            return (
              <g
                key={`ph-${i}`}
                className="svg-clickable"
                opacity={trace && !isTraced ? 0.35 : 1}
                onClick={() =>
                  onTraceTarget(
                    tracedTarget?.kind === "phase" && tracedTarget.index === i ? null : { kind: "phase", index: i }
                  )
                }
                onDoubleClick={() => onSelectNeuron("phase_head", i)}
                onMouseEnter={() =>
                  setHovered({
                    code: `Phase · ${name}`,
                    role: "click to trace circuit · double-click for exact weights",
                    value: `${(prob * 100).toFixed(1)}%`,
                  })
                }
                onMouseLeave={() => setHovered(null)}
              >
                <rect
                  x={boxX}
                  y={y - 12}
                  width={boxW}
                  height={24}
                  rx={3}
                  fill="#FFFFFF"
                  stroke={isTraced ? "#141413" : isWinner ? ink : "#DDD9CF"}
                  strokeWidth={isTraced ? 1.8 : isWinner ? 1.4 : 1}
                />
                {/* Inline proportional probability bar */}
                <rect
                  x={boxX + 1}
                  y={y - 11}
                  width={Math.max(0, (boxW - 2) * prob)}
                  height={22}
                  rx={2}
                  fill={ink}
                  fillOpacity={isWinner ? 0.16 : 0.08}
                />
                <text x={boxX + 8} y={y + 3.5} className="draft-head-name" fill={isWinner ? ink : "#3D3B37"}>
                  {PHASE_SHORT[name]}
                </text>
                <text x={boxX + boxW - 8} y={y + 3.5} textAnchor="end" className="draft-head-val">
                  {Math.round(prob * 100)}%
                </text>
              </g>
            );
          })}

          {/* Column 5 (bottom): Continuous Motor Head Blocks */}
          {layout.motorYs.map((y, i) => {
            const val = motorVals[i] ?? 0;
            const isTraced = effectiveTrace?.kind === "motor" && effectiveTrace.index === i;
            const formatted = i < 3 ? (val >= 0 ? `+${val.toFixed(2)}` : val.toFixed(2)) : val.toFixed(2);
            const boxX = layout.xOut - 38;
            const boxW = 136;
            const signed = i < 3;
            const barCenter = boxX + 76;
            const barSpan = 34;
            return (
              <g
                key={`mt-${i}`}
                className="svg-clickable"
                opacity={trace && !isTraced ? 0.35 : 1}
                onClick={() =>
                  onTraceTarget(
                    tracedTarget?.kind === "motor" && tracedTarget.index === i ? null : { kind: "motor", index: i }
                  )
                }
                onDoubleClick={() => onSelectNeuron("motor_head", i)}
                onMouseEnter={() =>
                  setHovered({
                    code: `Motor · ${MOTOR_LABELS[i]}`,
                    role: "click to trace circuit · double-click for exact weights",
                    value: formatted,
                  })
                }
                onMouseLeave={() => setHovered(null)}
              >
                <rect
                  x={boxX}
                  y={y - 11}
                  width={boxW}
                  height={22}
                  rx={3}
                  fill="#FFFFFF"
                  stroke={isTraced ? "#141413" : "#DDD9CF"}
                  strokeWidth={isTraced ? 1.8 : 1}
                />
                <text x={boxX + 8} y={y + 3.5} className="draft-head-name" fill="#3D3B37">
                  {MOTOR_LABELS[i]}
                </text>
                {/* Embedded precision micro-bar */}
                {signed ? (
                  <g>
                    <line x1={barCenter} y1={y - 5} x2={barCenter} y2={y + 5} stroke="#D5D1C7" strokeWidth={1} />
                    <rect
                      x={val >= 0 ? barCenter : barCenter - Math.min(barSpan / 2, Math.abs(val) * (barSpan / 2))}
                      y={y - 3}
                      width={Math.min(barSpan / 2, Math.abs(val) * (barSpan / 2))}
                      height={6}
                      rx={1}
                      fill={val >= 0 ? "#1A6B5C" : "#B8333D"}
                    />
                  </g>
                ) : (
                  <g>
                    <rect x={barCenter - barSpan / 2} y={y - 3} width={barSpan} height={6} rx={1} fill="#EFECE5" />
                    <rect
                      x={barCenter - barSpan / 2}
                      y={y - 3}
                      width={Math.max(0, Math.min(barSpan, val * barSpan))}
                      height={6}
                      rx={1}
                      fill="#B47412"
                    />
                  </g>
                )}
                <text
                  x={boxX + boxW - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  className="draft-head-val"
                  fill={i === 3 ? "#8A5608" : val >= 0 ? "#1A6B5C" : "#B8333D"}
                >
                  {formatted}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
