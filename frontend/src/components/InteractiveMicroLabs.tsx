import React, { useEffect, useMemo, useState } from "react";
import { Check, Maximize2, Minimize2, MoveRight, Play, RotateCcw, Sparkles } from "lucide-react";
import {
  loadSeqVlaBundle,
  runEpisodeInBrowser,
  runSingleStepInBrowser,
  type SeqVlaBundle,
} from "../engine/seqVlaBrowser";
import type { EpisodeResponse, SceneObject, TokenInfo } from "../types";
import { GlossaryTerm } from "./GlossaryTerm";

const DEMO_CLUTTER: SceneObject[] = [
  { id: "cup-red", color: "red", shape: "cup", x: 0.27, y: 0.5, scale: 0.145 },
  { id: "blk-red", color: "red", shape: "block", x: 0.73, y: 0.44, scale: 0.145 },
  { id: "blk-blue", color: "blue", shape: "block", x: 0.52, y: 0.68, scale: 0.14 },
];

const CH1_PROMPTS = [
  "Pick up the red cup",
  "Pick up the red block",
  "Push the blue block",
];

type SingleStepResult = ReturnType<typeof runSingleStepInBrowser>;
type FocusView =
  | { kind: "combined" }
  | { kind: "head"; index: number }
  | { kind: "token"; index: number };

/* ============================================================================
 * Chapter 01 · Live SeqVLA Cross-Attention Sandbox + Visual Token Scale Shock
 * ========================================================================== */
export function LiveCrossAttentionLab({ onInteract }: { onInteract?: () => void }) {
  const [promptIdx, setPromptIdx] = useState(0);
  const [focusView, setFocusView] = useState<FocusView>({ kind: "token", index: 1 });
  const [zoomScale, setZoomScale] = useState(false);
  const [contrastGamma, setContrastGamma] = useState(false);
  const [result, setResult] = useState<SingleStepResult | null>(null);
  const [hoveredPatch, setHoveredPatch] = useState<{ r: number; c: number; p: number } | null>(null);

  const activePrompt = CH1_PROMPTS[promptIdx];

  useEffect(() => {
    let cancelled = false;
    loadSeqVlaBundle()
      .then((bundle) => {
        if (cancelled) return;
        // Fast 1-step forward pass (no 18-step rollout overhead!)
        const res = runSingleStepInBrowser(bundle, activePrompt, DEMO_CLUTTER);
        if (!cancelled) {
          setResult(res);
          setFocusView((prev) =>
            prev.kind === "token"
              ? { kind: "token", index: Math.min(prev.index, Math.max(0, res.tokens.length - 1)) }
              : prev
          );
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [activePrompt]);

  const tokens: TokenInfo[] = result?.tokens ?? [
    {
      word: "pick",
      canonical: "pick",
      weight: 0.14,
      attention_map: Array.from({ length: 8 }, () => Array(8).fill(0.0156)),
    },
    {
      word: "red",
      canonical: "red",
      weight: 0.43,
      attention_map: Array.from({ length: 8 }, () => Array(8).fill(0.0156)),
    },
    {
      word: "cup",
      canonical: "cup",
      weight: 0.43,
      attention_map: Array.from({ length: 8 }, () => Array(8).fill(0.0156)),
    },
  ];

  const activeGrid: number[][] = useMemo(() => {
    if (!result) return tokens[0].attention_map;
    if (focusView.kind === "combined") return result.attention_map;
    if (focusView.kind === "head") {
      return result.head_attention_maps[focusView.index] ?? result.attention_map;
    }
    return result.tokens[focusView.index]?.attention_map ?? result.attention_map;
  }, [result, focusView, tokens]);

  const activeLabel =
    focusView.kind === "combined"
      ? "Combined (PoE)"
      : focusView.kind === "head"
        ? focusView.index === 0
          ? "Head 1 · Color"
          : "Head 2 · Shape"
        : `"${tokens[focusView.index]?.word ?? "…"}"`;

  const { maxP, peakCell, topPatches } = useMemo(() => {
    const flat: { r: number; c: number; p: number }[] = [];
    let best = { r: 0, c: 0, p: 0 };
    for (let r = 0; r < activeGrid.length; r++) {
      for (let c = 0; c < activeGrid[r].length; c++) {
        const p = activeGrid[r][c] ?? 0;
        flat.push({ r, c, p });
        if (p > best.p) best = { r, c, p };
      }
    }
    flat.sort((a, b) => b.p - a.p);
    return {
      maxP: Math.max(0.001, best.p),
      peakCell: best,
      topPatches: flat.slice(0, 6),
    };
  }, [activeGrid]);

  const readoutCell = hoveredPatch ?? peakCell;

  const gridLeft = 408;
  const gridTop = 26;
  const cellSize = 27;
  const arcStartY =
    focusView.kind === "token"
      ? 44 + Math.min(focusView.index, tokens.length - 1) * 48 + 18
      : 44 + tokens.length * 48 + 14;

  return (
    <section className="microlab-card">
      <div className="microlab-head">
        <div>
          <div className="provenance-row">
            <span className="provenance-badge live">LIVE IN-BROWSER WEIGHTS</span>
            <span className="eyebrow">SEQVLA · 5,797 PARAMS · 2-HEAD CAUSAL PoE</span>
          </div>
          <h4>Watch Words &amp; Heads Intersect Over Visual Patches</h4>
        </div>
        <div className="microlab-actions">
          <div className="seg-group" role="group" aria-label="Sample prompt">
            {CH1_PROMPTS.map((p, idx) => (
              <button
                type="button"
                key={p}
                className={promptIdx === idx ? "active" : ""}
                onClick={() => {
                  setPromptIdx(idx);
                  setZoomScale(false);
                  onInteract?.();
                }}
              >
                {idx === 0 ? "Red Cup" : idx === 1 ? "Red Block" : "Blue Block"}
              </button>
            ))}
          </div>
          <button
            type="button"
            className={`tool-btn ${zoomScale ? "active" : ""}`}
            onClick={() => {
              setZoomScale((z) => !z);
              onInteract?.();
            }}
          >
            {zoomScale ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
            {zoomScale ? "Back to 8×8 SeqVLA" : "Zoom out to 7B VLA scale"}
          </button>
        </div>
      </div>

      {!zoomScale ? (
        <div className="drafting-surface">
          <div className="xattn-top-strip">
            <span className="mono-label">
              CLICK A WORD OR HEAD TO TRACE ITS CAUSAL{" "}
              <GlossaryTerm id="cross_attention">CROSS-ATTENTION</GlossaryTerm>
            </span>
            <div className="xattn-right-controls">
              <button
                type="button"
                className="tool-btn compact"
                onClick={() => setContrastGamma((g) => !g)}
                title="Switch between exact linear softmax opacity and γ=1.15 contrast"
              >
                {contrastGamma ? "Scale: γ=1.15" : "Scale: Linear"}
              </button>
              <span className="xattn-readout mono">
                P[{activeLabel}, ({readoutCell.c},{readoutCell.r})] ={" "}
                <strong>{readoutCell.p.toFixed(3)}</strong>
              </span>
            </div>
          </div>

          <svg
            viewBox="0 0 720 278"
            className="microlab-svg"
            role="img"
            aria-label="Interactive word to image patch cross-attention"
          >
            <defs>
              <marker
                id="qkv-arr"
                viewBox="0 0 10 10"
                refX="7"
                refY="5"
                markerWidth="5"
                markerHeight="5"
                orient="auto"
              >
                <path d="M 1 2 L 8 5 L 1 8 z" fill="#C84B24" />
              </marker>
            </defs>

            {/* Left Column: Clickable Prompt Token Pills + Combined/Head pills */}
            <text x="32" y="20" className="draft-hdr">
              01 · CAUSAL WORD QUERIES (Q) &amp; INTERSECTION
            </text>
            {tokens.map((tok, i) => {
              const y = 38 + i * 48;
              const isSel = focusView.kind === "token" && focusView.index === i;
              return (
                <g
                  key={`${tok.word}-${i}`}
                  className="svg-clickable"
                  role="button"
                  tabIndex={0}
                  onClick={() => {
                    setFocusView({ kind: "token", index: i });
                    setHoveredPatch(null);
                    onInteract?.();
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setFocusView({ kind: "token", index: i });
                    }
                  }}
                >
                  <rect
                    x="32"
                    y={y}
                    width="180"
                    height="36"
                    rx="4"
                    fill={isSel ? "#141413" : "#FFFFFF"}
                    stroke={isSel ? "#141413" : "#CCC8BD"}
                    strokeWidth={isSel ? 1.6 : 1}
                  />
                  <text
                    x="46"
                    y={y + 22}
                    className="ml-tok-word"
                    style={{ fill: isSel ? "#FFFFFF" : "#141413" }}
                  >
                    &ldquo;{tok.word}&rdquo;
                  </text>
                  <text
                    x="198"
                    y={y + 22}
                    textAnchor="end"
                    className="ml-tok-wt"
                    style={{ fill: isSel ? "#F3B69E" : "#84817A" }}
                  >
                    {Math.round(tok.weight * 100)}% wt
                  </text>
                </g>
              );
            })}

            {/* Combined PoE + Specialized Heads Row */}
            {(
              [
                { view: { kind: "combined" } as FocusView, label: "Combined PoE", x: 32, w: 112 },
                { view: { kind: "head", index: 0 } as FocusView, label: "H1 Color", x: 150, w: 94 },
                { view: { kind: "head", index: 1 } as FocusView, label: "H2 Shape", x: 250, w: 94 },
              ] as const
            ).map((btn) => {
              const isSel =
                (btn.view.kind === "combined" && focusView.kind === "combined") ||
                (btn.view.kind === "head" &&
                  focusView.kind === "head" &&
                  btn.view.index === focusView.index);
              const y = 186;
              return (
                <g
                  key={btn.label}
                  className="svg-clickable"
                  role="button"
                  tabIndex={0}
                  onClick={() => {
                    setFocusView(btn.view);
                    setHoveredPatch(null);
                    onInteract?.();
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setFocusView(btn.view);
                    }
                  }}
                >
                  <rect
                    x={btn.x}
                    y={y}
                    width={btn.w}
                    height="26"
                    rx="3"
                    fill={isSel ? "#1A6B5C" : "#FFFFFF"}
                    stroke={isSel ? "#1A6B5C" : "#CCC8BD"}
                  />
                  <text
                    x={btn.x + btn.w / 2}
                    y={y + 17}
                    textAnchor="middle"
                    className="bp-micro"
                    style={{ fill: isSel ? "#FFFFFF" : "#141413", fontWeight: 600 }}
                  >
                    {btn.label}
                  </text>
                </g>
              );
            })}

            {/* Mathematically Exact Formula Badge */}
            <g transform="translate(32, 222)">
              <rect x="0" y="0" width="340" height="44" rx="3" fill="#FFFFFF" stroke="#E2DFD7" />
              <text x="12" y="16" className="bp-micro">
                PER-WORD HEADS (d=8) → PRODUCT-OF-EXPERTS INTERSECTION
              </text>
              <text x="12" y="34" className="bp-mono-warm">
                softmax(Q_w·K / √8) → PoE match: {Math.round((result?.match_confidence ?? 0.9) * 100)}%
              </text>
            </g>

            {/* Curved Cross-Attention Arcs */}
            {topPatches.map((pt, rank) => {
              const startX = focusView.kind === "token" ? 214 : 346;
              const startY = focusView.kind === "token" ? arcStartY : 199;
              const endX = gridLeft + pt.c * cellSize + cellSize / 2;
              const endY = gridTop + pt.r * cellSize + cellSize / 2;
              const norm = Math.max(0.15, pt.p / maxP);
              const midX = (startX + endX) / 2;
              const bend = (rank % 2 === 0 ? -1 : 1) * (16 + rank * 5);
              return (
                <path
                  key={`${pt.r}-${pt.c}`}
                  d={`M ${startX} ${startY} Q ${midX} ${(startY + endY) / 2 + bend} ${endX - 6} ${endY}`}
                  fill="none"
                  stroke={rank === 0 ? "#C84B24" : "#28598A"}
                  strokeWidth={1 + norm * 2.8}
                  strokeOpacity={0.22 + norm * 0.72}
                  markerEnd={rank === 0 ? "url(#qkv-arr)" : undefined}
                />
              );
            })}

            {/* Right Column: 8x8 Spatial Desk Patch Grid */}
            <text x={gridLeft} y="18" className="draft-hdr">
              02 · 8×8 DESK PATCH KEYS (K, V) · HOVER ANY CELL
            </text>
            <rect
              x={gridLeft - 4}
              y={gridTop - 4}
              width={cellSize * 8 + 8}
              height={cellSize * 8 + 8}
              rx="4"
              fill="#EFECE5"
              stroke="#CCC8BD"
            />
            {activeGrid.map((row, r) =>
              row.map((p, c) => {
                const lin = p / maxP;
                const norm = contrastGamma ? Math.pow(lin, 1.15) : lin;
                const x = gridLeft + c * cellSize;
                const y = gridTop + r * cellSize;
                const isPeak = r === peakCell.r && c === peakCell.c;
                return (
                  <rect
                    key={`${r}-${c}`}
                    x={x + 1}
                    y={y + 1}
                    width={cellSize - 2}
                    height={cellSize - 2}
                    rx="2"
                    fill={focusView.kind === "combined" ? "#1A6B5C" : "#C84B24"}
                    fillOpacity={0.04 + norm * 0.86}
                    stroke={isPeak ? "#141413" : "#FFFFFF"}
                    strokeWidth={isPeak ? 1.8 : 0.8}
                    className="svg-clickable"
                    onMouseEnter={() => setHoveredPatch({ r, c, p })}
                    onMouseLeave={() => setHoveredPatch(null)}
                  />
                );
              })
            )}

            {/* Physical Object Landmarks */}
            {DEMO_CLUTTER.map((obj) => {
              const cx = gridLeft + obj.x * cellSize * 8;
              const cy = gridTop + obj.y * cellSize * 8;
              const strokeCol = obj.color === "red" ? "#B8333D" : "#28598A";
              return (
                <g key={obj.id} style={{ pointerEvents: "none" }}>
                  {obj.shape === "cup" ? (
                    <circle
                      cx={cx}
                      cy={cy}
                      r="13"
                      fill="rgba(255,255,255,0.74)"
                      stroke={strokeCol}
                      strokeWidth="2.2"
                    />
                  ) : (
                    <rect
                      x={cx - 12}
                      y={cy - 12}
                      width="24"
                      height="24"
                      rx="2.5"
                      fill="rgba(255,255,255,0.74)"
                      stroke={strokeCol}
                      strokeWidth="2.2"
                    />
                  )}
                  <text x={cx} y={cy + 3.5} textAnchor="middle" className="ml-obj-tag" fill={strokeCol}>
                    {obj.shape === "cup" ? "CUP" : "BLK"}
                  </text>
                </g>
              );
            })}

            {/* Combined Attended Softmax Crosshair */}
            {result && (
              <g style={{ pointerEvents: "none" }}>
                <circle
                  cx={gridLeft + result.attended_xy[0] * cellSize * 8}
                  cy={gridTop + result.attended_xy[1] * cellSize * 8}
                  r="18"
                  fill="none"
                  stroke="#1A6B5C"
                  strokeWidth="1.6"
                  strokeDasharray="3 2"
                />
                <text x={gridLeft + 4} y={gridTop + cellSize * 8 + 18} className="bp-mono-teal">
                  COMBINED PoE FOCUS: ({result.attended_xy[0].toFixed(2)},{" "}
                  {result.attended_xy[1].toFixed(2)})
                </text>
              </g>
            )}
          </svg>

          <div className="qkv-triad">
            <div className="qkv-card">
              <span className="eyebrow">QUERY · Q (PER-WORD)</span>
              <p>
                Color words query <strong>Head 1</strong> (all matching colors); shape words query{" "}
                <strong>Head 2</strong> (all matching shapes).
              </p>
            </div>
            <div className="qkv-card">
              <span className="eyebrow">INTERSECTION · PoE</span>
              <p>
                Multiplying word maps (<code>softmax(Σ wₜ log pₜ)</code>) cancels distractors and locks onto the exact target.
              </p>
            </div>
            <div className="qkv-card">
              <span className="eyebrow">VALUE · V (FEATURE)</span>
              <p>
                Attended visual values plus target <code>(x, y)</code> and match confidence enter the 25-dim policy fusion layer.
              </p>
            </div>
          </div>
        </div>
      ) : (
        /* Corrected Scale Shock View: 2 × floor(384/14)² = 2 × 27² = 1,458 visual tokens! */
        <div className="scale-shock-panel">
          <div className="scale-compare">
            <div className="scale-mini">
              <span className="eyebrow">SEQVLA GLASS-BOX</span>
              <div className="scale-grid-tiny" aria-hidden="true" />
              <strong>64 patches</strong>
              <small className="mono">1 cam · 32×32 → 8×8 · ~0.4 ms</small>
            </div>
            <div className="scale-arrow">
              <MoveRight size={20} />
              <span className="mono">22.8× tokens</span>
            </div>
            <div className="scale-giant">
              <span className="eyebrow">PRODUCTION DUAL-CAM VLA (SigLIP-384 / 14px)</span>
              <div className="scale-block-huge">
                <strong>1,458 × 1,458</strong>
                <span>2 × 27² VISUAL TOKENS · 2,125,764 ATTENTION PAIRS / HEAD / LAYER</span>
              </div>
              <p>
                Two 384×384 cameras split into non-overlapping 14×14 patches produce{" "}
                <code>2 × ⌊384/14⌋² = 2 × 729 = 1,458</code>{" "}
                <GlossaryTerm id="visual_tokens">visual tokens</GlossaryTerm> every frame—pushing naive
                7B Transformer prefill to ~160 ms (6 Hz) unless tokens are pruned or routed to a fast action expert.
              </p>
            </div>
          </div>
        </div>
      )}

      <div className="microlab-takeaway">
        <Check size={13} />
        <span>
          {zoomScale
            ? "VISUAL TOKEN SELF-ATTENTION SCALES AS O(N²)—1,458 DUAL-CAM PATCHES CREATE >2.1M PAIRS PER HEAD."
            : `TRY "RED BLOCK": "RED" LIGHTS BOTH RED OBJECTS, "BLOCK" LIGHTS BOTH BLOCKS, AND COMBINED PoE ISOLATES THE RED BLOCK.`}
        </span>
      </div>
    </section>
  );
}

/* ============================================================================
 * Chapter 02 · Real 2D Bimodal Flow-Matching ODE & Exact Action Chunking Math
 * ========================================================================== */

// Two clean 3-waypoint interior modes in normalized SVG coords [x1,y1, x2,y2, x3,y3]
const MODE_A = [190, 56, 325, 42, 455, 62];
const MODE_B = [190, 184, 325, 198, 455, 178];

function sampleGaussian(): number {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Exact 10-step forward-Euler Conditional Flow Matching ODE on a 2-component Gaussian mixture
 * centered at MODE_A and MODE_B (τ: 0 [noise ε ~ N(μ_mid, σ²I)] -> 1 [clean mode]).
 */
function integrateBimodalFlowODE(seedVec: number[]): {
  states: number[][];
  chosenMode: "A" | "B";
} {
  const sigma = 46.0;
  const steps = 10;
  const dt = 1 / steps;
  // Center initial Gaussian around the midline between A and B so samples split naturally
  const mid = MODE_A.map((a, i) => 0.5 * (a + MODE_B[i]));
  let x = mid.map((m, i) => m + seedVec[i] * sigma);
  const states: number[][] = [x.slice()];

  for (let s = 0; s < steps; s++) {
    const tau = s * dt;
    const oneMinusTau = Math.max(0.05, 1 - tau);
    const varT = (oneMinusTau * sigma) ** 2 + 12.0; // tiny data-mode variance for numerical stability

    let d2A = 0;
    let d2B = 0;
    for (let i = 0; i < 6; i++) {
      // Exact conditional marginal mean under straight-line path x_τ = τ·μ + (1-τ)·ε where ε ~ N(mid, σ²I)
      const meanA = tau * MODE_A[i] + (1 - tau) * mid[i];
      const meanB = tau * MODE_B[i] + (1 - tau) * mid[i];
      d2A += (x[i] - meanA) ** 2;
      d2B += (x[i] - meanB) ** 2;
    }

    const logA = -d2A / (2 * varT);
    const logB = -d2B / (2 * varT);
    const mLog = Math.max(logA, logB);
    const wA = Math.exp(logA - mLog);
    const wB = Math.exp(logB - mLog);
    const pA = wA / (wA + wB);
    const pB = 1 - pA;

    // Exact marginal velocity v*(x_τ, τ) = E[ (μ - x_τ) / (1 - τ) | x_τ ]
    const nextX = x.map((xi, i) => {
      const targetBar = pA * MODE_A[i] + pB * MODE_B[i];
      const v = (targetBar - xi) / oneMinusTau;
      return xi + dt * v;
    });
    x = nextX;
    states.push(x.slice());
  }

  const final = states[states.length - 1];
  const distA = final.reduce((acc, v, i) => acc + (v - MODE_A[i]) ** 2, 0);
  const distB = final.reduce((acc, v, i) => acc + (v - MODE_B[i]) ** 2, 0);
  return { states, chosenMode: distA <= distB ? "A" : "B" };
}

export function ActionControlMicroLab({ onInteract }: { onInteract?: () => void }) {
  const [subMode, setSubMode] = useState<"modes" | "chunks">("modes");
  const [policyType, setPolicyType] = useState<"mse" | "flow">("mse");
  const [denoiseStep, setDenoiseStep] = useState(10);
  const [noiseVec, setNoiseVec] = useState<number[]>(() => [0.35, -0.78, -0.25, -0.62, 0.22, -0.45]);

  const [latencyMs, setLatencyMs] = useState(160);
  const [chunkK, setChunkK] = useState(16);
  const [chunkMode, setChunkMode] = useState<"sync" | "rtc">("sync");

  const ode = useMemo(() => integrateBimodalFlowODE(noiseVec), [noiseVec]);
  const curState = ode.states[Math.min(denoiseStep, ode.states.length - 1)];
  const tau = denoiseStep / 10;

  const flowPts: [number, number][] = [
    [72, 120],
    [curState[0], curState[1]],
    [curState[2], curState[3]],
    [curState[4], curState[5]],
    [565, ode.chosenMode === "A" ? 118 : 122],
  ];
  const flowPathD = `M ${flowPts[0][0]} ${flowPts[0][1]} C ${flowPts[1][0]} ${flowPts[1][1]}, ${flowPts[2][0]} ${flowPts[2][1]}, ${flowPts[3][0]} ${flowPts[3][1]} L ${flowPts[4][0]} ${flowPts[4][1]}`;

  // Exact synchronous vs asynchronous/RTC Action Chunking kinematics (native robot tick Δt = 20 ms -> 50 Hz)
  const dtMs = 20;
  const execMs = chunkK * dtMs;
  const syncCycleMs = execMs + latencyMs;
  const syncHz = (chunkK * 1000) / syncCycleMs;
  const syncWaitRatio = latencyMs / syncCycleMs;

  // In Async/RTC: inference runs in parallel while executing the current chunk;
  // zero wait whenever inference latency fits inside the chunk execution window (L <= execMs).
  const rtcOverflowMs = Math.max(0, latencyMs - execMs);
  const rtcCycleMs = execMs + rtcOverflowMs;
  const rtcHz = (chunkK * 1000) / rtcCycleMs;
  const rtcWaitRatio = rtcOverflowMs / rtcCycleMs;

  const effectiveHz = chunkMode === "sync" ? syncHz : rtcHz;
  const waitRatio = chunkMode === "sync" ? syncWaitRatio : rtcWaitRatio;

  // True open-loop reactivity / disturbance lag (grows monotonically with k * Δt!)
  const reactivityLagMs = chunkMode === "sync" ? execMs + latencyMs : Math.round(execMs * 0.5) + latencyMs;
  const lagHigh = reactivityLagMs > 480;

  // Unified reference & executed curve over a fixed 1,000 ms horizon (showing true horizontal wait plateaus!)
  const { refPathD, execPathD, chunkBrackets } = useMemo(() => {
    const refY = (tNorm: number) => 92 - Math.sin(tNorm * Math.PI * 1.15) * 44 - tNorm * 30;
    const totalMs = 1000;
    const refPts: string[] = [];
    for (let i = 0; i <= 50; i++) {
      const u = i / 50;
      refPts.push(`${i === 0 ? "M" : "L"} ${(40 + u * 560).toFixed(1)} ${refY(u).toFixed(1)}`);
    }

    // Build exact piece-wise execution timeline with real wait plateaus when synchronous or RTC overflows
    const execPts: string[] = [];
    const brackets: { x: number; w: number; idx: number }[] = [];
    let wallMs = 0;
    let planMs = 0;
    const waitMs = chunkMode === "sync" ? latencyMs : rtcOverflowMs;
    let cIdx = 0;

    const toX = (ms: number) => 40 + (Math.min(ms, totalMs) / totalMs) * 560;
    execPts.push(`M ${toX(0).toFixed(1)} ${refY(0).toFixed(1)}`);

    while (wallMs < totalMs && cIdx < 32) {
      // Wait plateau (arm frozen waiting for next VLM chunk)
      if (waitMs > 0) {
        const waitEnd = Math.min(totalMs, wallMs + waitMs);
        execPts.push(`L ${toX(waitEnd).toFixed(1)} ${refY(Math.min(1, planMs / totalMs)).toFixed(1)}`);
        wallMs = waitEnd;
        if (wallMs >= totalMs) break;
      }

      // Execute chunk smoothly over execMs
      const startWall = wallMs;
      const runDur = Math.min(execMs, totalMs - wallMs);
      const subSteps = Math.max(2, Math.round(runDur / 20));
      for (let s = 1; s <= subSteps; s++) {
        const wNow = startWall + (runDur * s) / subSteps;
        const pNow = Math.min(totalMs, planMs + (runDur * s) / subSteps);
        execPts.push(`L ${toX(wNow).toFixed(1)} ${refY(pNow / totalMs).toFixed(1)}`);
      }
      brackets.push({
        x: toX(startWall),
        w: Math.max(12, toX(startWall + runDur) - toX(startWall)),
        idx: cIdx,
      });
      wallMs += runDur;
      planMs += runDur;
      cIdx += 1;
    }

    return {
      refPathD: refPts.join(" "),
      execPathD: execPts.join(" "),
      chunkBrackets: brackets,
    };
  }, [chunkK, latencyMs, chunkMode, execMs, rtcOverflowMs]);

  return (
    <section className="microlab-card">
      <div className="microlab-head">
        <div>
          <div className="provenance-row">
            <span className="provenance-badge model">ILLUSTRATIVE MODEL</span>
            <span className="eyebrow">EXACT 2D FLOW-MATCHING ODE &amp; CHUNKING KINEMATICS</span>
          </div>
          <h4>Why Continuous Flow &amp; Chunking Beat Naive Regression</h4>
        </div>
        <div className="seg-group" role="group" aria-label="Control experiment">
          <button
            type="button"
            className={subMode === "modes" ? "active" : ""}
            onClick={() => {
              setSubMode("modes");
              onInteract?.();
            }}
          >
            1 · Obstacle Modes (ODE)
          </button>
          <button
            type="button"
            className={subMode === "chunks" ? "active" : ""}
            onClick={() => {
              setSubMode("chunks");
              onInteract?.();
            }}
          >
            2 · Action Chunking
          </button>
        </div>
      </div>

      {subMode === "modes" ? (
        <div className="drafting-surface">
          <div className="lab-control-row">
            <div className="seg-group" role="group" aria-label="Action decoder">
              <button
                type="button"
                className={policyType === "mse" ? "active" : ""}
                onClick={() => {
                  setPolicyType("mse");
                  onInteract?.();
                }}
              >
                Naive MSE Regression
              </button>
              <button
                type="button"
                className={policyType === "flow" ? "active" : ""}
                onClick={() => {
                  setPolicyType("flow");
                  onInteract?.();
                }}
              >
                Flow Matching (10-Step Euler ODE)
              </button>
            </div>

            {policyType === "mse" && (
              <span className="mono-label">
                Switch to <GlossaryTerm id="flow_matching">Flow Matching</GlossaryTerm> to integrate a real bimodal ODE
              </span>
            )}

            {policyType === "flow" && (
              <div className="slider-inline">
                <label>
                  <span>Euler step τ</span>
                  <input
                    type="range"
                    min={0}
                    max={10}
                    value={denoiseStep}
                    onChange={(e) => {
                      setDenoiseStep(Number(e.target.value));
                      onInteract?.();
                    }}
                  />
                  <code className="mono">{denoiseStep}/10</code>
                </label>
                <button
                  type="button"
                  className="tool-btn"
                  onClick={() => {
                    setNoiseVec(Array.from({ length: 6 }, sampleGaussian));
                    setDenoiseStep(10);
                    onInteract?.();
                  }}
                >
                  <Sparkles size={12} /> Resample ε ~ N(0, I)
                </button>
              </div>
            )}
          </div>

          <svg
            viewBox="0 0 640 232"
            className="microlab-svg"
            role="img"
            aria-label="Obstacle avoidance mode averaging vs real flow matching ODE"
          >
            <path
              d="M 72 120 C 190 56, 325 42, 455 62 L 565 118"
              fill="none"
              stroke="#84817A"
              strokeWidth="1.4"
              strokeDasharray="4 4"
            />
            <path
              d="M 72 120 C 190 184, 325 198, 455 178 L 565 122"
              fill="none"
              stroke="#84817A"
              strokeWidth="1.4"
              strokeDasharray="4 4"
            />
            <text x="325" y="28" textAnchor="middle" className="bp-micro">
              DEMO MODE A (GO ABOVE)
            </text>
            <text x="325" y="218" textAnchor="middle" className="bp-micro">
              DEMO MODE B (GO BELOW)
            </text>

            <circle cx="72" cy="120" r="14" fill="#FFFFFF" stroke="#141413" strokeWidth="1.6" />
            <text x="72" y="124" textAnchor="middle" className="bp-micro" style={{ fill: "#141413", fontWeight: 600 }}>
              ARM
            </text>

            <circle cx="568" cy="120" r="16" fill="#FCF1ED" stroke="#C84B24" strokeWidth="1.8" />
            <text x="568" y="124" textAnchor="middle" className="bp-mono-warm">
              CUP
            </text>

            <rect x="286" y="88" width="76" height="64" rx="4" fill="#FDF2F2" stroke="#B8333D" strokeWidth="1.5" />
            <text x="324" y="118" textAnchor="middle" className="bp-mono-crimson">
              OBSTACLE
            </text>
            <text x="324" y="133" textAnchor="middle" className="bp-micro">
              keep clear
            </text>

            {policyType === "mse" ? (
              <g>
                <line x1="86" y1="120" x2="294" y2="120" stroke="#B8333D" strokeWidth="3.2" />
                <line
                  x1="294"
                  y1="120"
                  x2="552"
                  y2="120"
                  stroke="#B8333D"
                  strokeWidth="2"
                  strokeDasharray="3 3"
                  opacity="0.45"
                />
                <circle cx="294" cy="120" r="9" fill="#B8333D" />
                <text x="294" y="124" textAnchor="middle" style={{ fill: "#FFF", fontSize: 11, fontWeight: 700 }}>
                  ✕
                </text>
                <rect x="128" y="70" width="144" height="24" rx="3" fill="#B8333D" />
                <text x="200" y="86" textAnchor="middle" className="bp-micro" style={{ fill: "#FFFFFF", fontWeight: 600 }}>
                  MEAN(A, B) → CRASH
                </text>
              </g>
            ) : (
              <g>
                <path
                  d={flowPathD}
                  fill="none"
                  stroke="#1A6B5C"
                  strokeWidth={2.2 + tau * 1.4}
                  strokeDasharray={tau < 0.7 ? "5 4" : undefined}
                />
                {flowPts.slice(1, 4).map(([px, py], i) => (
                  <circle key={i} cx={px} cy={py} r="4.5" fill="#1A6B5C" />
                ))}
                <rect
                  x="396"
                  y={ode.chosenMode === "A" ? 26 : 186}
                  width="184"
                  height="22"
                  rx="3"
                  fill="#1A6B5C"
                />
                <text
                  x="488"
                  y={ode.chosenMode === "A" ? 41 : 201}
                  textAnchor="middle"
                  className="bp-micro"
                  style={{ fill: "#FFFFFF", fontWeight: 600 }}
                >
                  {tau < 0.6
                    ? `EULER ODE INTEGRATING (τ=${tau.toFixed(1)})`
                    : `CONVERGED → MODE ${ode.chosenMode} · SAFE`}
                </text>
              </g>
            )}
          </svg>
        </div>
      ) : (
        <div className="drafting-surface">
          <div className="lab-control-row">
            <label className="slider-box">
              <span>VLM Latency L</span>
              <input
                type="range"
                min={20}
                max={260}
                step={10}
                value={latencyMs}
                onChange={(e) => {
                  setLatencyMs(Number(e.target.value));
                  onInteract?.();
                }}
              />
              <code className="mono">{latencyMs} ms</code>
            </label>
            <label className="slider-box">
              <span>
                <GlossaryTerm id="action_chunking">Chunk Horizon k</GlossaryTerm> (Δt=20ms)
              </span>
              <input
                type="range"
                min={1}
                max={32}
                step={1}
                value={chunkK}
                onChange={(e) => {
                  setChunkK(Number(e.target.value));
                  onInteract?.();
                }}
              />
              <code className="mono">
                k = {chunkK} ({execMs} ms)
              </code>
            </label>
            <div className="seg-group compact">
              <button
                type="button"
                className={chunkMode === "sync" ? "active" : ""}
                onClick={() => {
                  setChunkMode("sync");
                  onInteract?.();
                }}
              >
                Sync (Stop-Wait)
              </button>
              <button
                type="button"
                className={chunkMode === "rtc" ? "active" : ""}
                onClick={() => {
                  setChunkMode("rtc");
                  onInteract?.();
                }}
              >
                Async / RTC
              </button>
            </div>
          </div>

          <div className="chunk-kpi-row">
            <div className="kpi-chip">
              <span>EFFECTIVE RATE (k / (k·Δt+L))</span>
              <strong className={effectiveHz >= 30 ? "good" : "warn"}>
                {effectiveHz.toFixed(1)} Hz
              </strong>
            </div>
            <div className="kpi-chip">
              <span>WAIT / STALL RATIO</span>
              <strong className={waitRatio > 0.3 ? "bad" : "good"}>
                {(waitRatio * 100).toFixed(1)}%
              </strong>
            </div>
            <div className="kpi-chip">
              <span>OPEN-LOOP REACTIVITY LAG</span>
              <strong className={lagHigh ? "bad" : "good"}>{reactivityLagMs} ms</strong>
            </div>
          </div>

          <svg
            viewBox="0 0 640 136"
            className="microlab-svg"
            role="img"
            aria-label="Exact action chunk execution vs wait plateaus over 1 second"
          >
            {/* Dashed smooth reference (50 Hz zero-latency ideal) */}
            <path
              d={refPathD}
              fill="none"
              stroke="#CCC8BD"
              strokeWidth="2"
              strokeDasharray="4 4"
            />
            {/* Exact executed trajectory showing real horizontal stall plateaus */}
            <path
              d={execPathD}
              fill="none"
              stroke={waitRatio > 0.45 ? "#B8333D" : "#1A6B5C"}
              strokeWidth="2.6"
            />
            {/* Dynamically scaled chunk execution brackets */}
            {chunkBrackets.slice(0, 10).map((b) => (
              <g key={b.idx} transform={`translate(${b.x}, 108)`}>
                <rect
                  x="0"
                  y="0"
                  width={b.w}
                  height="16"
                  rx="2"
                  fill={b.idx % 2 === 0 ? "#28598A" : "#1A6B5C"}
                  fillOpacity="0.18"
                  stroke={b.idx % 2 === 0 ? "#28598A" : "#1A6B5C"}
                />
                {b.w >= 46 && (
                  <text
                    x={b.w / 2}
                    y="11"
                    textAnchor="middle"
                    className="bp-micro"
                    style={{ fill: "#141413" }}
                  >
                    {b.w >= 84 ? `Chunk ${b.idx + 1} (${chunkK})` : `C${b.idx + 1}`}
                  </text>
                )}
              </g>
            ))}
          </svg>
        </div>
      )}

      <div className="microlab-takeaway">
        <Check size={13} />
        <span>
          {subMode === "modes"
            ? policyType === "mse"
              ? "AVERAGING TWO VALID MODES PRODUCES AN INVALID PATH STRAIGHT INTO THE OBSTACLE."
              : "10-STEP EULER FLOW MATCHING TRANSPORTS RANDOM GAUSSIAN NOISE ε INTO ONE COHERENT, COLLISION-FREE MODE."
            : chunkMode === "sync"
              ? `SYNCHRONOUS k=${chunkK} AT L=${latencyMs}ms GIVES ${effectiveHz.toFixed(1)} HZ (${(waitRatio * 100).toFixed(1)}% WAIT) — LARGER k CUTS STALLS BUT INCREASES OPEN-LOOP LAG (${reactivityLagMs}ms).`
              : `ASYNC RTC INPAINTING HIDES L=${latencyMs}ms BEHIND EXECUTION ONCE k·Δt ≥ L, REACHING ${effectiveHz.toFixed(1)} HZ WITH ZERO BOUNDARY STALLS.`}
        </span>
      </div>
    </section>
  );
}

/* ============================================================================
 * Chapter 03 · REAL In-Browser SeqVLA Step-4 Cup-Nudge Perturbation Lab
 * ========================================================================== */
const PERTURB_START_SCENE: SceneObject[] = [
  { id: "cup-red", color: "red", shape: "cup", x: 0.3, y: 0.52, scale: 0.145 },
];
const PERTURB_EVENT = [{ step: 4, object_id: "cup-red", x: 0.65, y: 0.52 }];

export function ClosedLoopPerturbLab({ onInteract }: { onInteract?: () => void }) {
  const [arch, setArch] = useState<"vla" | "classic">("vla");
  const [bundle, setBundle] = useState<SeqVlaBundle | null>(null);
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    let cancelled = false;
    loadSeqVlaBundle()
      .then((b) => {
        if (!cancelled) setBundle(b);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const rollouts = useMemo<{ closed: EpisodeResponse; open: EpisodeResponse } | null>(() => {
    if (!bundle) return null;
    const closed = runEpisodeInBrowser(bundle, "Pick up the red cup", PERTURB_START_SCENE, {}, 22, {
      perturbations: PERTURB_EVENT,
      openLoopFrozenVision: false,
    });
    const open = runEpisodeInBrowser(bundle, "Pick up the red cup", PERTURB_START_SCENE, {}, 22, {
      perturbations: PERTURB_EVENT,
      openLoopFrozenVision: true,
    });
    return { closed, open };
  }, [bundle]);

  const activeEp = rollouts ? (arch === "vla" ? rollouts.closed : rollouts.open) : null;
  const maxStepIdx = activeEp ? activeEp.steps.length - 1 : 0;

  useEffect(() => {
    if (!running || !activeEp) return;
    if (tick >= maxStepIdx) {
      setRunning(false);
      return;
    }
    const id = window.setTimeout(() => setTick((t) => t + 1), 240);
    return () => clearTimeout(id);
  }, [running, tick, maxStepIdx, activeEp]);

  const safeTick = Math.min(tick, maxStepIdx);
  const step = activeEp?.steps[safeTick] ?? null;

  // Map normalized desk X [0.08..0.92] & Z [0.16..0.88] cleanly into SVG [60..580] × [144..34]
  const toSvgX = (nx: number) => 60 + ((nx - 0.08) / 0.84) * 520;
  const toSvgZ = (nz: number) => 144 - ((nz - 0.16) / 0.72) * 110;

  const cupObj = step?.objects[0] ?? PERTURB_START_SCENE[0];
  const cupSvgX = toSvgX(cupObj.x);
  const cupLiftPx = (cupObj.z_lift ?? 0) * 140;
  const armSvgX = step ? toSvgX(step.arm.x) : toSvgX(0.5);
  const armSvgY = step ? toSvgZ(step.arm.z) : toSvgZ(0.78);
  const oldCupSvgX = toSvgX(0.3);

  const armTrailPath = useMemo(() => {
    if (!activeEp) return "";
    return activeEp.steps
      .slice(0, safeTick + 1)
      .map((s, i) => `${i === 0 ? "M" : "L"} ${toSvgX(s.arm.x).toFixed(1)} ${toSvgZ(s.arm.z).toFixed(1)}`)
      .join(" ");
  }, [activeEp, safeTick]);

  const openGhostPath = useMemo(() => {
    if (!rollouts) return "";
    return rollouts.open.steps
      .slice(0, Math.min(rollouts.open.steps.length, 14))
      .map((s, i) => `${i === 0 ? "M" : "L"} ${toSvgX(s.arm.x).toFixed(1)} ${toSvgZ(s.arm.z).toFixed(1)}`)
      .join(" ");
  }, [rollouts]);

  const nudgedYet = safeTick >= 4;
  const atEnd = activeEp !== null && safeTick >= maxStepIdx;

  return (
    <section className="microlab-card">
      <div className="microlab-head">
        <div>
          <div className="provenance-row">
            <span className="provenance-badge live">LIVE IN-BROWSER WEIGHTS</span>
            <span className="eyebrow">REAL SEQVLA STEP-4 CUP NUDGE (x: 0.30 → 0.65)</span>
          </div>
          <h4>Frozen Step-0 Vision (Open-Loop) vs. Closed-Loop VLA Recovery</h4>
        </div>
        <div className="microlab-actions">
          <div className="seg-group" role="group" aria-label="Control architecture">
            <button
              type="button"
              className={arch === "vla" ? "active" : ""}
              onClick={() => {
                setArch("vla");
                setTick(0);
                setRunning(true);
                onInteract?.();
              }}
            >
              Closed-Loop SeqVLA
            </button>
            <button
              type="button"
              className={arch === "classic" ? "active" : ""}
              onClick={() => {
                setArch("classic");
                setTick(0);
                setRunning(true);
                onInteract?.();
              }}
            >
              Frozen-Vision Open-Loop
            </button>
          </div>
        </div>
      </div>

      <div className="drafting-surface">
        <div className="lab-control-row">
          <div className="btn-cluster">
            <button
              type="button"
              className="play-ctrl"
              onClick={() => {
                setTick(0);
                setRunning(true);
                onInteract?.();
              }}
            >
              <Play size={12} fill="currentColor" /> Replay Step-4 Nudge
            </button>
            <input
              type="range"
              min={0}
              max={Math.max(1, maxStepIdx)}
              value={safeTick}
              onChange={(e) => {
                setRunning(false);
                setTick(Number(e.target.value));
                onInteract?.();
              }}
              aria-label="Perturbation step scrubber"
            />
            <code className="mono">
              t={safeTick + 1}/{maxStepIdx + 1} · {step?.phase ?? "…"}
            </code>
            <button
              type="button"
              className="icon-btn"
              onClick={() => {
                setRunning(false);
                setTick(0);
              }}
              title="Reset to step 1"
            >
              <RotateCcw size={12} />
            </button>
          </div>
          <span
            className={`outcome-stamp ${
              atEnd && activeEp?.outcome === "PICKED"
                ? "outcome-picked"
                : atEnd
                  ? "outcome-incomplete"
                  : "outcome-held"
            }`}
          >
            {activeEp
              ? atEnd
                ? activeEp.outcome === "PICKED"
                  ? `PICKED · RECOVERED (LIFT ${activeEp.max_lifted_height.toFixed(2)})`
                  : `MISSED · ${activeEp.outcome} (FROZEN t=1 VISION)`
                : nudgedYet
                  ? `STEP ${safeTick + 1}: CUP NUDGED → ${step?.phase}`
                  : `STEP ${safeTick + 1}: ${step?.phase}`
              : "LOADING WEIGHTS…"}
          </span>
        </div>

        <svg
          viewBox="0 0 640 184"
          className="microlab-svg"
          role="img"
          aria-label="Real SeqVLA closed-loop vs frozen-vision open-loop Step-4 cup nudge recovery"
        >
          {/* Desk surface */}
          <line x1="32" y1="150" x2="608" y2="150" stroke="#CCC8BD" strokeWidth="2" />

          {/* Ghost old cup position after Step 4 */}
          {nudgedYet && (
            <g opacity="0.48">
              <rect
                x={oldCupSvgX - 15}
                y={108}
                width="30"
                height="42"
                rx="4"
                fill="none"
                stroke="#84817A"
                strokeDasharray="3 3"
              />
              <text x={oldCupSvgX} y={166} textAnchor="middle" className="bp-micro">
                OLD POS (x=0.30)
              </text>
            </g>
          )}

          {/* Open-Loop Frozen-Vision Ghost Reference when viewing Closed-Loop */}
          {arch === "vla" && openGhostPath && (
            <path
              d={openGhostPath}
              fill="none"
              stroke="#B8333D"
              strokeWidth="1.5"
              strokeDasharray="4 4"
              opacity="0.45"
            />
          )}

          {/* Real Recorded Arm Trajectory */}
          {armTrailPath && (
            <path
              d={armTrailPath}
              fill="none"
              stroke={arch === "vla" ? "#1A6B5C" : "#B8333D"}
              strokeWidth="2.4"
            />
          )}

          {/* Live Cup (from real SeqVLA rollout) */}
          <g transform={`translate(0, ${-cupLiftPx})`}>
            <rect
              x={cupSvgX - 15}
              y={108}
              width="30"
              height="42"
              rx="4"
              fill="#FCF1ED"
              stroke="#C84B24"
              strokeWidth="2"
            />
            <text x={cupSvgX} y={133} textAnchor="middle" className="bp-mono-warm">
              CUP
            </text>
          </g>
          {nudgedYet && (
            <text x={cupSvgX} y={166} textAnchor="middle" className="bp-mono-teal">
              NUDGED AT t=5 (x=0.65)
            </text>
          )}

          {/* Live Gripper (from real SeqVLA rollout) */}
          <g transform={`translate(${armSvgX}, ${armSvgY})`}>
            <line x1="0" y1="-34" x2="0" y2="-4" stroke="#141413" strokeWidth="3.5" />
            <rect x="-18" y="-4" width="36" height="6" rx="2" fill="#141413" />
            {(() => {
              const jawOff = 7 + (step?.arm.gripper ?? 0.9) * 11;
              const col = step?.arm.holding_id ? "#1A6B5C" : arch === "classic" && atEnd ? "#B8333D" : "#28598A";
              return (
                <>
                  <rect x={-jawOff - 4} y="2" width="4.5" height="16" rx="1.5" fill={col} />
                  <rect x={jawOff} y="2" width="4.5" height="16" rx="1.5" fill={col} />
                </>
              );
            })()}
          </g>
        </svg>
      </div>

      <div className="microlab-takeaway">
        <Check size={13} />
        <span>
          {arch === "vla"
            ? "REAL SEQVLA WEIGHTS: WHEN THE CUP JUMPS AT STEP 5, CLOSED-LOOP CROSS-ATTENTION ABORTS DESCEND, RE-ENTERS NAVIGATE, AND GRASPS AT x=0.65."
            : "FREEZING STEP-1 VISUAL FEATURES CAUSES THE EXACT SAME WEIGHTS TO KEEP DESCENDING AND GRASPING EMPTY AIR AT x=0.30."}
        </span>
      </div>
    </section>
  );
}

/* ============================================================================
 * Chapter 04 · Interactive Dual-System Latency, Reflex & S2 Replanning Lab
 * ========================================================================== */
export function LatencyBudgetLab({ onInteract }: { onInteract?: () => void }) {
  const [arch, setArch] = useState<"mono" | "dual">("mono");
  const [armSpeed, setArmSpeed] = useState(0.6); // m/s
  const [vlmLatency, setVlmLatency] = useState(160); // ms
  const [showAssumptions, setShowAssumptions] = useState(false);

  const s1Ms = 8; // e.g., 125 Hz fast visuomotor reflex (Helix S1 runs at 200 Hz / 5 ms)
  const effectiveDeltaMs = arch === "mono" ? vlmLatency : s1Ms;
  const blindTravelCm = armSpeed * (effectiveDeltaMs / 1000) * 100;
  // System 2 semantic replanning distance STILL depends on vlmLatency even in Dual-System mode!
  const s2ReplanTravelCm = armSpeed * (vlmLatency / 1000) * 100;
  const cupRadiusCm = 4.2;
  const overshoots = blindTravelCm > cupRadiusCm;

  const visMs = Math.round(vlmLatency * 0.24);
  const llmMs = Math.round(vlmLatency * 0.64);
  const headMs = Math.max(4, vlmLatency - visMs - llmMs);

  return (
    <section className="microlab-card">
      <div className="microlab-head">
        <div>
          <div className="provenance-row">
            <span className="provenance-badge model">ILLUSTRATIVE MODEL</span>
            <span className="eyebrow">KINEMATIC BLIND TRAVEL &amp; S2 REPLANNING BUDGET</span>
          </div>
          <h4>Why 6 Hz Monolithic VLMs Overshoot Fast Arms</h4>
        </div>
        <div className="seg-group" role="group" aria-label="Deployment stack">
          <button
            type="button"
            className={arch === "mono" ? "active" : ""}
            onClick={() => {
              setArch("mono");
              onInteract?.();
            }}
          >
            Monolithic VLM
          </button>
          <button
            type="button"
            className={arch === "dual" ? "active" : ""}
            onClick={() => {
              setArch("dual");
              onInteract?.();
            }}
          >
            Dual-System (S2 + S1)
          </button>
        </div>
      </div>

      <div className="drafting-surface">
        <div className="lab-control-row">
          <label className="slider-box">
            <span>Arm Speed v</span>
            <input
              type="range"
              min={0.2}
              max={1.2}
              step={0.05}
              value={armSpeed}
              onChange={(e) => {
                setArmSpeed(Number(e.target.value));
                onInteract?.();
              }}
            />
            <code className="mono">{armSpeed.toFixed(2)} m/s</code>
          </label>
          <label className="slider-box">
            <span>System 2 VLM Latency</span>
            <input
              type="range"
              min={30}
              max={280}
              step={10}
              value={vlmLatency}
              onChange={(e) => {
                setVlmLatency(Number(e.target.value));
                onInteract?.();
              }}
            />
            <code className="mono">
              {vlmLatency} ms ({Math.round(1000 / vlmLatency)} Hz)
            </code>
          </label>
        </div>

        {/* Physical Blind-Travel Ruler */}
        <div className="overshoot-box">
          <div className="overshoot-head">
            <span className="eyebrow">
              {arch === "mono"
                ? "MONOLITHIC BLIND TRAVEL (v · Δt_VLM)"
                : "S1 REFLEX TRAVEL (v · Δt_S1) · S2 SUBGOAL REPLANNING LAG"}
            </span>
            <strong className={`mono ${overshoots ? "bad" : "good"}`}>
              {blindTravelCm.toFixed(1)} cm{" "}
              {arch === "dual"
                ? `(S1 reflex) · ${s2ReplanTravelCm.toFixed(1)} cm S2 semantic lag`
                : overshoots
                  ? "· OVERSHOOTS CUP RIM"
                  : "· WITHIN GRASP TOLERANCE"}
            </strong>
          </div>
          <div className="ruler-track">
            <div className="cup-zone" style={{ width: `${(cupRadiusCm / 22) * 100}%` }}>
              <span>← Cup rim ({cupRadiusCm} cm)</span>
            </div>
            {arch === "dual" && (
              <div
                className="blind-bar s2-ghost"
                style={{ width: `${Math.min(100, (s2ReplanTravelCm / 22) * 100)}%` }}
                title={`System 2 semantic replanning distance: ${s2ReplanTravelCm.toFixed(1)} cm`}
              />
            )}
            <div
              className={`blind-bar ${overshoots ? "bad" : "good"}`}
              style={{ width: `${Math.min(100, (blindTravelCm / 22) * 100)}%` }}
            />
          </div>
          <div className="ruler-scale mono">
            <span>0 cm</span>
            <span>5 cm</span>
            <span>10 cm</span>
            <span>15 cm</span>
            <span>22 cm</span>
          </div>
        </div>

        {/* Stacked Latency Breakdown */}
        <div className="stacked-latency">
          <div className="stack-row">
            <span className="stack-lbl">System 2 VLM loop ({vlmLatency} ms)</span>
            <div className="stack-bar">
              <i
                style={{ width: `${(visMs / 280) * 100}%`, background: "#28598A" }}
                title={`Vision: ${visMs} ms`}
              />
              <i
                style={{ width: `${(llmMs / 280) * 100}%`, background: "#C84B24" }}
                title={`LLM Prefill: ${llmMs} ms`}
              />
              <i
                style={{ width: `${(headMs / 280) * 100}%`, background: "#1A6B5C" }}
                title={`Action Head: ${headMs} ms`}
              />
            </div>
            <code className="mono">{Math.round(1000 / vlmLatency)} Hz</code>
          </div>
          <div className="stack-row">
            <span className="stack-lbl">Dual-System S1 reflex ({s1Ms} ms)</span>
            <div className="stack-bar">
              <i
                style={{ width: `${(s1Ms / 280) * 100}%`, background: "#1A6B5C" }}
                title={`System 1 Reflex: ${s1Ms} ms`}
              />
            </div>
            <code className="mono">125 Hz</code>
          </div>
          <div className="stack-legend">
            <span>
              <i style={{ background: "#28598A" }} /> Vision Encode ({visMs} ms)
            </span>
            <span>
              <i style={{ background: "#C84B24" }} /> VLM Backbone ({llmMs} ms)
            </span>
            <span>
              <i style={{ background: "#1A6B5C" }} /> Action Expert / S1 (
              {arch === "mono" ? headMs : s1Ms} ms)
            </span>
            <button
              type="button"
              className="assumptions-toggle"
              onClick={() => setShowAssumptions((s) => !s)}
            >
              {showAssumptions ? "Hide assumptions −" : "Model assumptions +"}
            </button>
          </div>
          {showAssumptions && (
            <p className="assumptions-note">
              Illustrative kinematic model (not hardware benchmarks). Assumes an 8.4 cm mug (4.2 cm
              capture radius) and an illustrative 8 ms (125 Hz) System 1 motor reflex conditioned on
              asynchronous System 2 latents. Published S1 rates vary by design: Figure Helix S1 runs
              at 200 Hz (5 ms), while GR00T N1&apos;s DiT executes in 63.9 ms per 16-action chunk
              (~4 ms/step amortized). Even with fast S1 control, sudden high-level semantic changes
              still wait for System 2 ({vlmLatency} ms → {s2ReplanTravelCm.toFixed(1)} cm).
            </p>
          )}
        </div>
      </div>

      <div className="microlab-takeaway">
        <Check size={13} />
        <span>
          {arch === "mono"
            ? `AT ${armSpeed.toFixed(2)} M/S AND ${vlmLatency} MS LATENCY, THE ARM TRAVELS ${blindTravelCm.toFixed(1)} CM BLIND BEFORE THE NEXT VLM UPDATE.`
            : `S1 CUTS LOCAL MOTOR BLIND TRAVEL TO ${blindTravelCm.toFixed(1)} CM, WHILE HIGH-LEVEL SEMANTIC REPLANNING STILL WAITS ON S2 (${vlmLatency} MS / ${s2ReplanTravelCm.toFixed(1)} CM).`}
        </span>
      </div>
    </section>
  );
}
