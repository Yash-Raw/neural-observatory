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
import { GlossaryTerm } from "./GlossaryTerm";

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

const bezierLink = linkHorizontal<
  { source: [number, number]; target: [number, number] },
  [number, number]
>()
  .x((d) => d[0])
  .y((d) => d[1]);

function curvePath(x1: number, y1: number, x2: number, y2: number): string {
  return bezierLink({ source: [x1, y1], target: [x2, y2] }) ?? "";
}

function yPositions(count: number, yTop: number, yBot: number): number[] {
  if (count <= 1) return [(yTop + yBot) / 2];
  return Array.from({ length: count }, (_, i) => yTop + (i / (count - 1)) * (yBot - yTop));
}

function handleSvgKey(e: React.KeyboardEvent, action: () => void) {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    action();
  }
}

type HoverInfo = {
  code: string;
  role: string;
  value: string;
  meta?: string;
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

  const h1Vals = step?.activations.hidden_1 ?? Array(24).fill(0);
  const h2Vals = step?.activations.hidden_2 ?? Array(16).fill(0);

  // Faithful sign-propagated backward trace that respects LeakyReLU suppression & severs across clamped gates!
  const trace = useMemo(() => {
    if (!effectiveTrace || !step) return null;
    const h2Signs = new Map<number, number>();
    const h1Signs = new Map<number, number>();
    const fusSigns = new Map<number, number>();
    const activeEdgeSign = new Map<string, number>();

    const outLinks =
      effectiveTrace.kind === "phase"
        ? step.edges.phase[effectiveTrace.index] ?? []
        : step.edges.motor[effectiveTrace.index] ?? [];
    const prefix = effectiveTrace.kind === "phase" ? "ph" : "mt";

    for (const edge of outLinks.slice(0, 3)) {
      if (Math.abs(edge.contribution) < 0.04) continue;
      const sgn = edge.contribution >= 0 ? 1 : -1;
      h2Signs.set(edge.src, sgn);
      activeEdgeSign.set(`${prefix}-${effectiveTrace.index}-${edge.src}`, sgn);
    }

    for (const [h2Idx, downstreamSign] of h2Signs.entries()) {
      // Do NOT trace upstream into a clamped H2 gate or a suppressed negative LeakyReLU neuron
      if (`hidden_2:${h2Idx}` in interventions) continue;
      if ((step.activations.hidden_2[h2Idx] ?? 0) <= 0.001) continue;
      const links = step.edges.h2[h2Idx] ?? [];
      for (const edge of links.slice(0, 3)) {
        if (Math.abs(edge.contribution) < 0.04) continue;
        const pathSign = downstreamSign * (edge.contribution >= 0 ? 1 : -1);
        if (!h1Signs.has(edge.src)) h1Signs.set(edge.src, pathSign);
        activeEdgeSign.set(`h2-${h2Idx}-${edge.src}`, pathSign);
      }
    }

    for (const [h1Idx, downstreamSign] of h1Signs.entries()) {
      // Do NOT trace upstream into a clamped H1 gate or suppressed negative LeakyReLU neuron
      if (`hidden_1:${h1Idx}` in interventions) continue;
      if ((step.activations.hidden_1[h1Idx] ?? 0) <= 0.001) continue;
      const links = step.edges.h1[h1Idx] ?? [];
      for (const edge of links.slice(0, 3)) {
        if (Math.abs(edge.contribution) < 0.04) continue;
        const pathSign = downstreamSign * (edge.contribution >= 0 ? 1 : -1);
        if (!fusSigns.has(edge.src)) fusSigns.set(edge.src, pathSign);
        activeEdgeSign.set(`h1-${h1Idx}-${edge.src}`, pathSign);
      }
    }

    return {
      h2Set: new Set(h2Signs.keys()),
      h1Set: new Set(h1Signs.keys()),
      fusSet: new Set(fusSigns.keys()),
      activeEdgeSign,
    };
  }, [effectiveTrace, step, interventions]);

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
  const h1Max = Math.max(0.001, ...h1Vals.map(Math.abs));
  const h2Max = Math.max(0.001, ...h2Vals.map(Math.abs));

  const phaseNames = episode?.phase_names ?? [
    "HOLD",
    "NAVIGATE",
    "DESCEND",
    "GRASP",
    "LIFT",
    "PUSH_SLIDE",
    "DONE",
  ];
  const phaseProbs = step?.phase_probabilities ?? Array(7).fill(0);
  const motorVals = step
    ? [step.delta.dx, step.delta.dy, step.delta.dz, step.gripper_cmd]
    : [0, 0, 0, 0];

  const ablatedCount = Object.keys(interventions).length;
  const fusionInk = (cat: string) =>
    cat === "state" ? "#B47412" : cat === "lang" ? "#1A6B5C" : "#28598A";

  const formatCorrMeta = (layer: "fusion" | "hidden_1" | "hidden_2", idx: number) => {
    const r = episode?.neuron_correlations?.[layer]?.[idx];
    if (r === null || r === undefined) {
      return layer === "fusion" && idx >= 20 ? "raw proprioception sensor" : undefined;
    }
    const qual = Math.abs(r) < 0.45 ? "polysemantic / weak" : "strong probe";
    return `r = ${r >= 0 ? "+" : ""}${r.toFixed(2)} (${qual})`;
  };

  const runtimeLabel = episode?.device === "browser-ts" ? "SeqVLA (In-Browser TS)" : "SeqVLA (PyTorch)";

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
            <GitBranch size={12} />{" "}
            {autoTrace && !tracedTarget ? "Tracing active phase" : "Auto-trace"}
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
            {hovered.meta && <span className="muted"> · {hovered.meta}</span>}
          </span>
        ) : (
          <span className="muted">
            Solid curves show exact {runtimeLabel} linear <code>wᵢ·xᵢ</code> terms (Tokens→Lang &amp; Fusion→Heads) with sign-propagated tracing &amp; <GlossaryTerm id="ablation">causal clamping</GlossaryTerm>. Click any fusion/policy node to inspect or clamp.
          </span>
        )}
        <div className="legend-inline">
          <span>
            <i style={{ background: "#1A6B5C" }} /> Excitatory (+)
          </span>
          <span>
            <i style={{ background: "#B8333D" }} /> Inhibitory (−)
          </span>
          <span>
            <i style={{ background: "#B47412" }} /> Arm State
          </span>
        </div>
      </div>

      {/* Clean White Drafting Canvas */}
      <div className="circuit-canvas">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="circuit-svg"
          role="img"
          aria-label="VLM Attribution Graph"
        >
          {/* Architectural vertical column guidelines */}
          <g className="draft-guides">
            {[layout.xImg, layout.xFus, layout.xH1, layout.xH2].map((x) => (
              <line key={x} x1={x} y1={32} x2={x} y2={H - 16} stroke="#EFECE5" strokeWidth="1" />
            ))}
            <line
              x1={layout.xOut - 40}
              y1={268}
              x2={W - 14}
              y2={268}
              stroke="#E5E1D8"
              strokeDasharray="3 3"
            />
          </g>

          {/* Column Headers */}
          <g className="draft-headers">
            <text x={layout.xImg} y={20} textAnchor="middle">
              INPUT TOKENS
            </text>
            <text x={layout.xFus} y={20} textAnchor="middle">
              FUSION &amp; STATE (25)
            </text>
            <text x={layout.xH1} y={20} textAnchor="middle">
              LAYER 1 (24)
            </text>
            <text x={layout.xH2} y={20} textAnchor="middle">
              LAYER 2 (16)
            </text>
            <text x={layout.xOut + 24} y={20} textAnchor="middle">
              DECISION &amp; MOTOR
            </text>
          </g>

          {/* Fusion Group Annotations */}
          <g className="draft-sub">
            <text x={layout.xFus - 14} y={130} textAnchor="end" fill="#28598A">
              VISION
            </text>
            <text x={layout.xFus - 14} y={268} textAnchor="end" fill="#1A6B5C">
              LANG
            </text>
            <text x={layout.xFus - 14} y={358} textAnchor="end" fill="#B47412">
              ARM
            </text>
          </g>

          {/* Honest Dashed Schematic Bus: Conv1 -> Conv2 + 2-Head Cross-Attn -> Visual Fusion (NO fabricated modulo wires!) */}
          {step && (
            <g opacity={trace ? 0.28 : 0.6}>
              <path
                d={`M ${layout.xImg + 10} 132 C ${layout.xImg + 50} 132, ${layout.xFus - 60} 129, ${layout.xFus - 12} 129`}
                fill="none"
                stroke="#28598A"
                strokeWidth="1.4"
                strokeDasharray="4 3"
              />
              <rect
                x={(layout.xImg + layout.xFus) / 2 - 42}
                y={114}
                width={84}
                height={30}
                rx={3}
                fill="#F4F7FA"
                stroke="#B7CCE0"
                strokeWidth={0.9}
              />
              <text
                x={(layout.xImg + layout.xFus) / 2}
                y={127}
                textAnchor="middle"
                className="draft-bus-label"
              >
                Conv2 + 2-Head
              </text>
              <text
                x={(layout.xImg + layout.xFus) / 2}
                y={138}
                textAnchor="middle"
                className="draft-bus-label"
              >
                PoE Cross-Attn
              </text>
            </g>
          )}

          {/* EXACT Additive Word -> Lang Fusion[15..19] Curves (w_t * (W_lp @ emb_t)) */}
          {step &&
            layout.wordYs.map((wy, wi) => {
              const tok = step.tokens[wi];
              const contribs = tok?.lang_fusion_contrib;
              if (!contribs) return null;
              return contribs.map((cVal, lj) => {
                const fusIdx = 15 + lj;
                if (`fusion:${fusIdx}` in interventions) return null;
                const mag = Math.min(1, Math.abs(cVal) / 1.2);
                if (mag < 0.08) return null;
                const fusActive = trace?.fusSet.has(fusIdx) ?? false;
                const op = trace ? (fusActive ? 0.72 : 0.05) : 0.16 + mag * 0.45;
                return (
                  <path
                    key={`wl-${wi}-${lj}`}
                    d={curvePath(layout.xImg + 44, wy, layout.xFus - 7, layout.fusionYs[fusIdx])}
                    fill="none"
                    stroke={cVal >= 0 ? "#1A6B5C" : "#B8333D"}
                    strokeWidth={0.6 + mag * 1.5}
                    opacity={op}
                  />
                );
              });
            })}

          {/* Fusion -> H1 Real Attribution Curves (suppressed when H1 is inactive <=0 or clamped!) */}
          {step?.edges.h1.map((links, h1Idx) => {
            if (`hidden_1:${h1Idx}` in interventions) return null;
            if ((h1Vals[h1Idx] ?? 0) <= 0.001) return null;
            return links.map((edge) => {
              const mag = Math.min(1, Math.abs(edge.contribution) / 2.2);
              if (mag < 0.05) return null;
              const traceSign = trace?.activeEdgeSign.get(`h1-${h1Idx}-${edge.src}`);
              const inTrace = traceSign !== undefined;
              const stroke = inTrace
                ? traceSign >= 0
                  ? "#1A6B5C"
                  : "#B8333D"
                : edge.contribution >= 0
                  ? "#1A6B5C"
                  : "#B8333D";
              const op = trace ? (inTrace ? 0.85 : 0.04) : 0.12 + mag * 0.42;
              return (
                <path
                  key={`h1e-${h1Idx}-${edge.src}`}
                  d={curvePath(
                    layout.xFus + 6,
                    layout.fusionYs[edge.src],
                    layout.xH1 - 7,
                    layout.h1Ys[h1Idx]
                  )}
                  fill="none"
                  stroke={stroke}
                  strokeWidth={inTrace ? 1.2 + mag * 2.2 : 0.5 + mag * 1.4}
                  opacity={op}
                />
              );
            });
          })}

          {/* H1 -> H2 Real Attribution Curves (suppressed when H2 is inactive <=0 or clamped!) */}
          {step?.edges.h2.map((links, h2Idx) => {
            if (`hidden_2:${h2Idx}` in interventions) return null;
            if ((h2Vals[h2Idx] ?? 0) <= 0.001) return null;
            return links.map((edge) => {
              const mag = Math.min(1, Math.abs(edge.contribution) / 2.2);
              if (mag < 0.05) return null;
              const traceSign = trace?.activeEdgeSign.get(`h2-${h2Idx}-${edge.src}`);
              const inTrace = traceSign !== undefined;
              const stroke = inTrace
                ? traceSign >= 0
                  ? "#1A6B5C"
                  : "#B8333D"
                : edge.contribution >= 0
                  ? "#1A6B5C"
                  : "#B8333D";
              const op = trace ? (inTrace ? 0.88 : 0.04) : 0.14 + mag * 0.44;
              return (
                <path
                  key={`h2e-${h2Idx}-${edge.src}`}
                  d={curvePath(
                    layout.xH1 + 7,
                    layout.h1Ys[edge.src],
                    layout.xH2 - 7,
                    layout.h2Ys[h2Idx]
                  )}
                  fill="none"
                  stroke={stroke}
                  strokeWidth={inTrace ? 1.3 + mag * 2.3 : 0.6 + mag * 1.5}
                  opacity={op}
                />
              );
            });
          })}

          {/* H2 -> Phase Head Curves */}
          {step?.edges.phase.map((links, phIdx) =>
            links.map((edge) => {
              const mag = Math.min(1, Math.abs(edge.contribution) / 2.4);
              if (mag < 0.06) return null;
              const traceSign = trace?.activeEdgeSign.get(`ph-${phIdx}-${edge.src}`);
              const inTrace = traceSign !== undefined;
              const op = trace
                ? inTrace
                  ? 0.92
                  : 0.04
                : phIdx === step.phase_index
                  ? 0.28 + mag * 0.52
                  : 0.07;
              return (
                <path
                  key={`phe-${phIdx}-${edge.src}`}
                  d={curvePath(
                    layout.xH2 + 8,
                    layout.h2Ys[edge.src],
                    layout.xOut - 38,
                    layout.phaseYs[phIdx]
                  )}
                  fill="none"
                  stroke={edge.contribution >= 0 ? "#1A6B5C" : "#B8333D"}
                  strokeWidth={inTrace ? 1.5 + mag * 2.4 : 0.6 + mag * 1.6}
                  opacity={op}
                />
              );
            })
          )}

          {/* H2 -> Motor Head Curves (Teal + / Crimson - unified with legend; ochre reserved for Arm State!) */}
          {step?.edges.motor.map((links, mIdx) =>
            links.map((edge) => {
              const mag = Math.min(1, Math.abs(edge.contribution) / 2.0);
              if (mag < 0.06) return null;
              const traceSign = trace?.activeEdgeSign.get(`mt-${mIdx}-${edge.src}`);
              const inTrace = traceSign !== undefined;
              const op = trace ? (inTrace ? 0.92 : 0.04) : 0.14 + mag * 0.38;
              return (
                <path
                  key={`mte-${mIdx}-${edge.src}`}
                  d={curvePath(
                    layout.xH2 + 8,
                    layout.h2Ys[edge.src],
                    layout.xOut - 38,
                    layout.motorYs[mIdx]
                  )}
                  fill="none"
                  stroke={edge.contribution >= 0 ? "#1A6B5C" : "#B8333D"}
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
                    role: "Conv1 visual feature map (mean |act|)",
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
                role="button"
                tabIndex={0}
                aria-label={tok ? `Project attention for word ${tok.word}` : "Prompt token"}
                onClick={() => tok && onSelectWordAttention({ kind: "token", index: i })}
                onKeyDown={(e) =>
                  handleSvgKey(e, () => tok && onSelectWordAttention({ kind: "token", index: i }))
                }
                onMouseEnter={() =>
                  setHovered({
                    code: tok ? `"${tok.word}"` : "token",
                    role: "click to project causal word attention onto 3D desk",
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

          {/* Column 2: Fusion & Arm State (25) — now clickable & clampable via fusion_gate! */}
          {layout.fusionYs.map((y, i) => {
            const item = fusItems[i];
            const val = item?.value ?? 0;
            const cat = item?.category ?? "vision";
            const norm = Math.abs(val) / fusMax;
            const inTrace = trace?.fusSet.has(i) ?? true;
            const ink = fusionInk(cat);
            const isSel = selectedNeuron?.layer === "fusion" && selectedNeuron.index === i;
            const isAblated = `fusion:${i}` in interventions;
            return (
              <g
                key={`fus-${i}`}
                className="svg-clickable"
                role="button"
                tabIndex={0}
                aria-label={`Fusion F-${i + 1}: ${item?.label ?? `Fusion ${i + 1}`}`}
                opacity={isAblated ? 1 : trace && !inTrace ? 0.22 : 1}
                onClick={() => onSelectNeuron("fusion", i)}
                onKeyDown={(e) => handleSvgKey(e, () => onSelectNeuron("fusion", i))}
                onMouseEnter={() =>
                  setHovered({
                    code: `F-${i + 1}`,
                    role: isAblated
                      ? `${item?.label ?? `Fusion ${i + 1}`} [CLAMPED]`
                      : item?.label ?? `Fusion ${i + 1}`,
                    value: val.toFixed(2),
                    meta: formatCorrMeta("fusion", i),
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
                  fill={isAblated ? "#FCEBED" : val < -0.15 ? "#B8333D" : ink}
                  fillOpacity={isAblated ? 1 : 0.18 + norm * 0.82}
                  stroke={
                    isAblated ? "#B8333D" : isSel ? "#C84B24" : inTrace && trace ? ink : "#D2CEC4"
                  }
                  strokeWidth={isAblated || isSel ? 1.8 : inTrace && trace ? 1.2 : 0.8}
                />
                {isAblated && (
                  <line
                    x1={layout.xFus - 4}
                    y1={y - 3.5}
                    x2={layout.xFus + 4}
                    y2={y + 3.5}
                    stroke="#B8333D"
                    strokeWidth={1.5}
                  />
                )}
              </g>
            );
          })}

          {/* Column 3: VLM Policy Layer 1 (24) */}
          {layout.h1Ys.map((y, i) => {
            const val = h1Vals[i] ?? 0;
            const active = val > 0.001;
            const norm = Math.max(0, val) / h1Max;
            const inTrace = trace?.h1Set.has(i) ?? true;
            const label = episode?.neuron_labels.hidden_1[i] ?? `H1-${i + 1}`;
            const isSel = selectedNeuron?.layer === "hidden_1" && selectedNeuron.index === i;
            const isAblated = `hidden_1:${i}` in interventions;
            return (
              <g
                key={`h1-${i}`}
                className="svg-clickable"
                role="button"
                tabIndex={0}
                aria-label={`Layer 1 neuron H1-${i + 1}: ${label}`}
                opacity={isAblated ? 1 : trace && !inTrace ? 0.22 : 1}
                onClick={() => onSelectNeuron("hidden_1", i)}
                onKeyDown={(e) => handleSvgKey(e, () => onSelectNeuron("hidden_1", i))}
                onMouseEnter={() =>
                  setHovered({
                    code: `H1-${i + 1}`,
                    role: isAblated ? `${label} [INTERVENED]` : label,
                    value: val.toFixed(2),
                    meta: formatCorrMeta("hidden_1", i),
                  })
                }
                onMouseLeave={() => setHovered(null)}
              >
                <circle
                  cx={layout.xH1}
                  cy={y}
                  r={3.8 + norm * 4.2}
                  fill={isAblated ? "#FCEBED" : active ? "#141413" : "#F3F1EB"}
                  fillOpacity={isAblated ? 1 : active ? 0.22 + norm * 0.78 : 1}
                  stroke={
                    isAblated
                      ? "#B8333D"
                      : isSel
                        ? "#C84B24"
                        : inTrace && trace
                          ? "#141413"
                          : "#C9C4B8"
                  }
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
            const active = val > 0.001;
            const norm = Math.max(0, val) / h2Max;
            const inTrace = trace?.h2Set.has(i) ?? true;
            const label = episode?.neuron_labels.hidden_2[i] ?? `H2-${i + 1}`;
            const isSel = selectedNeuron?.layer === "hidden_2" && selectedNeuron.index === i;
            const isAblated = `hidden_2:${i}` in interventions;
            return (
              <g
                key={`h2-${i}`}
                className="svg-clickable"
                role="button"
                tabIndex={0}
                aria-label={`Layer 2 neuron H2-${i + 1}: ${label}`}
                opacity={isAblated ? 1 : trace && !inTrace ? 0.22 : 1}
                onClick={() => onSelectNeuron("hidden_2", i)}
                onKeyDown={(e) => handleSvgKey(e, () => onSelectNeuron("hidden_2", i))}
                onMouseEnter={() =>
                  setHovered({
                    code: `H2-${i + 1}`,
                    role: isAblated ? `${label} [INTERVENED]` : label,
                    value: val.toFixed(2),
                    meta: formatCorrMeta("hidden_2", i),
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
                  fill={isAblated ? "#FCEBED" : active ? "#C84B24" : "#F3F1EB"}
                  fillOpacity={isAblated ? 1 : active ? 0.16 + norm * 0.84 : 1}
                  stroke={
                    isAblated
                      ? "#B8333D"
                      : isSel
                        ? "#141413"
                        : inTrace && trace
                          ? "#C84B24"
                          : "#C9C4B8"
                  }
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
            const toggleTrace = () =>
              onTraceTarget(
                tracedTarget?.kind === "phase" && tracedTarget.index === i
                  ? null
                  : { kind: "phase", index: i }
              );
            return (
              <g
                key={`ph-${i}`}
                className="svg-clickable"
                role="button"
                tabIndex={0}
                aria-label={`Phase ${name}: ${Math.round(prob * 100)}%. Activate to trace backward.`}
                opacity={trace && !isTraced ? 0.35 : 1}
                onClick={toggleTrace}
                onKeyDown={(e) => handleSvgKey(e, toggleTrace)}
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
                <rect
                  x={boxX + 1}
                  y={y - 11}
                  width={Math.max(0, (boxW - 2) * prob)}
                  height={22}
                  rx={2}
                  fill={ink}
                  fillOpacity={isWinner ? 0.16 : 0.08}
                />
                <text
                  x={boxX + 8}
                  y={y + 3.5}
                  className="draft-head-name"
                  fill={isWinner ? ink : "#3D3B37"}
                >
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
            const formatted =
              i < 3 ? (val >= 0 ? `+${val.toFixed(2)}` : val.toFixed(2)) : val.toFixed(2);
            const boxX = layout.xOut - 38;
            const boxW = 136;
            const signed = i < 3;
            const barCenter = boxX + 76;
            const barSpan = 34;
            const toggleTrace = () =>
              onTraceTarget(
                tracedTarget?.kind === "motor" && tracedTarget.index === i
                  ? null
                  : { kind: "motor", index: i }
              );
            return (
              <g
                key={`mt-${i}`}
                className="svg-clickable"
                role="button"
                tabIndex={0}
                aria-label={`Motor ${MOTOR_LABELS[i]}: ${formatted}. Activate to trace backward.`}
                opacity={trace && !isTraced ? 0.35 : 1}
                onClick={toggleTrace}
                onKeyDown={(e) => handleSvgKey(e, toggleTrace)}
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
                {signed ? (
                  <g>
                    <line
                      x1={barCenter}
                      y1={y - 5}
                      x2={barCenter}
                      y2={y + 5}
                      stroke="#D5D1C7"
                      strokeWidth={1}
                    />
                    <rect
                      x={
                        val >= 0
                          ? barCenter
                          : barCenter - Math.min(barSpan / 2, Math.abs(val) * (barSpan / 2))
                      }
                      y={y - 3}
                      width={Math.min(barSpan / 2, Math.abs(val) * (barSpan / 2))}
                      height={6}
                      rx={1}
                      fill={val >= 0 ? "#1A6B5C" : "#B8333D"}
                    />
                  </g>
                ) : (
                  <g>
                    <rect
                      x={barCenter - barSpan / 2}
                      y={y - 3}
                      width={barSpan}
                      height={6}
                      rx={1}
                      fill="#EFECE5"
                    />
                    <rect
                      x={barCenter - barSpan / 2}
                      y={y - 3}
                      width={Math.max(0, Math.min(barSpan, val * barSpan))}
                      height={6}
                      rx={1}
                      fill="#1A6B5C"
                    />
                  </g>
                )}
                <text
                  x={boxX + boxW - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  className="draft-head-val"
                  fill={i === 3 ? "#1A6B5C" : val >= 0 ? "#1A6B5C" : "#B8333D"}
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
