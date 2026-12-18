import React, { useState } from "react";
import { PAPERS } from "../data/curriculum";

type CiteHandler = (paperId: string) => void;

function InlineCiteChips({
  ids,
  onSelectPaper,
}: {
  ids: string[];
  onSelectPaper: CiteHandler;
}) {
  return (
    <span className="cite-chip-row">
      {ids.map((id) => {
        const paper = PAPERS[id];
        if (!paper) return null;
        return (
          <button
            type="button"
            key={id}
            className="cite-chip"
            onClick={() => onSelectPaper(id)}
            title={`${paper.title} (${paper.year})`}
          >
            {paper.citeLabel}
          </button>
        );
      })}
    </span>
  );
}

/* ============================================================================
 * 01 · VLM Modality Bridge Blueprint (Prefix Projection vs. Cross-Attention)
 * ========================================================================== */
type VlmMode = "prefix" | "xattn";
type VlmStage = "pixels" | "encoder" | "connector" | "llm";

const VLM_STAGE_NOTES: Record<
  VlmMode,
  Record<VlmStage, { tag: string; text: string; papers: string[] }>
> = {
  prefix: {
    pixels: {
      tag: "INPUT · RGB FRAME",
      text: "The image is sliced into a grid of fixed patches (e.g. 16×16 px), turning spatial pixels into an ordered sequence.",
      papers: ["vit"],
    },
    encoder: {
      tag: "VISION ENCODER · SigLIP / DINOv2",
      text: "A pretrained Vision Transformer converts each patch into a dense semantic vector aligned with web captions.",
      papers: ["clip", "siglip", "dinov2"],
    },
    connector: {
      tag: "PREFIX CONNECTOR · LINEAR / 2-LAYER MLP",
      text: "Original LLaVA (1.0) and PaliGemma (§5.5) use a single linear projection matrix W; LLaVA-1.5 upgraded the connector to a 2-layer GELU MLP to project visual patch tokens into the LLM embedding space.",
      papers: ["llava", "llava15", "paligemma"],
    },
    llm: {
      tag: "SHARED TRANSFORMER · GEMMA / LLAMA",
      text: "Visual tokens sit right beside text tokens—standard self-attention lets every word attend directly to every image patch.",
      papers: ["llava", "paligemma"],
    },
  },
  xattn: {
    pixels: {
      tag: "INPUT · RGB FRAME",
      text: "Camera frames are encoded into a 2D spatial grid of visual patch features (8×8 patches inside SeqVLA).",
      papers: ["vit"],
    },
    encoder: {
      tag: "FROZEN VISION ENCODER",
      text: "The visual encoder stays frozen or compact, emitting key/value maps while preserving spatial coordinates.",
      papers: ["flamingo", "blip2"],
    },
    connector: {
      tag: "CROSS-ATTENTION / RESAMPLER",
      text: "Language queries pull only task-relevant visual patches via gated cross-attention (Flamingo) or learned query tokens (BLIP-2).",
      papers: ["flamingo", "blip2"],
    },
    llm: {
      tag: "POLICY / LANGUAGE DECODER",
      text: "Text tokens condition on the attended visual summary—preventing context length explosion across multi-frame video.",
      papers: ["flamingo", "blip2"],
    },
  },
};

export function VlmBridgeDiagram({ onSelectPaper }: { onSelectPaper: CiteHandler }) {
  const [mode, setMode] = useState<VlmMode>("prefix");
  const [stage, setStage] = useState<VlmStage>("connector");
  const note = VLM_STAGE_NOTES[mode][stage];

  const isSel = (s: VlmStage) => stage === s;

  return (
    <figure className="blueprint-card">
      <div className="blueprint-top">
        <div>
          <span className="eyebrow">INTERACTIVE BLUEPRINT · CLICK ANY STAGE</span>
          <h4>How Visual Patches Meet Language Tokens</h4>
        </div>
        <div className="seg-group" role="group" aria-label="VLM fusion mechanism">
          <button
            type="button"
            className={mode === "prefix" ? "active" : ""}
            onClick={() => setMode("prefix")}
          >
            Prefix Projection (Linear / MLP)
          </button>
          <button
            type="button"
            className={mode === "xattn" ? "active" : ""}
            onClick={() => setMode("xattn")}
          >
            Cross-Attention (Flamingo · SeqVLA-inspired)
          </button>
        </div>
      </div>

      <svg viewBox="0 0 760 225" className="blueprint-svg" role="img" aria-label="VLM architecture diagram">
        <defs>
          <marker id="arrow-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 2 L 8 5 L 1 8 z" fill="#84817A" />
          </marker>
          <marker id="arrow-warm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 2 L 8 5 L 1 8 z" fill="#C84B24" />
          </marker>
          <marker id="arrow-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 2 L 8 5 L 1 8 z" fill="#1A6B5C" />
          </marker>
        </defs>

        {/* Column guidelines */}
        <g className="draft-headers">
          <text x="68" y="20" textAnchor="middle">01 · IMAGE</text>
          <text x="235" y="20" textAnchor="middle">02 · VISION ENCODER</text>
          <text x="425" y="20" textAnchor="middle">
            {mode === "prefix" ? "03 · LINEAR / MLP PROJ" : "03 · CROSS-ATTENTION"}
          </text>
          <text x="635" y="20" textAnchor="middle">04 · TRANSFORMER</text>
        </g>

        {/* Stage 1: Image Grid */}
        <g className="bp-node" onClick={() => setStage("pixels")}>
          <rect
            x="22"
            y="34"
            width="92"
            height="92"
            rx="3"
            fill={isSel("pixels") ? "#FCF1ED" : "#F7F6F2"}
            stroke={isSel("pixels") ? "#C84B24" : "#CCC8BD"}
            strokeWidth={isSel("pixels") ? 1.8 : 1}
          />
          {[0, 1, 2, 3].map((r) =>
            [0, 1, 2, 3].map((c) => {
              const hot = (r === 1 || r === 2) && (c === 1 || c === 2);
              return (
                <rect
                  key={`${r}-${c}`}
                  x={31 + c * 19}
                  y={43 + r * 19}
                  width="16"
                  height="16"
                  rx="1.5"
                  fill={hot ? "#C84B24" : "#E5E1D8"}
                  fillOpacity={hot ? 0.78 : 0.85}
                />
              );
            })
          )}
          <text x="68" y="142" textAnchor="middle" className="bp-sub">
            16×16 patches
          </text>
        </g>

        {/* Text Prompt Row */}
        <g>
          <rect x="22" y="164" width="276" height="34" rx="3" fill="#F2F9F7" stroke="#A8CFC7" />
          <text x="34" y="185" className="bp-mono-teal">
            PROMPT: &quot;Pick up the red cup&quot;
          </text>
        </g>

        {/* Arrow 1 -> 2 */}
        <line x1="118" y1="80" x2="162" y2="80" stroke="#84817A" strokeWidth="1.4" markerEnd="url(#arrow-ink)" />

        {/* Stage 2: Vision Encoder */}
        <g className="bp-node" onClick={() => setStage("encoder")}>
          <rect
            x="168"
            y="38"
            width="134"
            height="84"
            rx="3"
            fill={isSel("encoder") ? "#EFF4F9" : "#FFFFFF"}
            stroke={isSel("encoder") ? "#28598A" : "#CCC8BD"}
            strokeWidth={isSel("encoder") ? 1.8 : 1}
          />
          <text x="235" y="66" textAnchor="middle" className="bp-title">
            {mode === "prefix" ? "ViT / SigLIP" : "Frozen ViT / CNN"}
          </text>
          <text x="235" y="84" textAnchor="middle" className="bp-sub">
            {mode === "prefix" ? "+ optional DINOv2" : "Spatial Keys & Values"}
          </text>
          <g transform="translate(185, 95)">
            {[0, 1, 2, 3, 4, 5].map((i) => (
              <rect key={i} x={i * 17} y="0" width="12" height="14" rx="1.5" fill="#28598A" fillOpacity={0.25 + i * 0.11} />
            ))}
          </g>
        </g>

        {/* Arrow 2 -> 3 */}
        <line x1="306" y1="80" x2="352" y2="80" stroke="#84817A" strokeWidth="1.4" markerEnd="url(#arrow-ink)" />

        {/* Stage 3: Connector */}
        <g className="bp-node" onClick={() => setStage("connector")}>
          <rect
            x="358"
            y={mode === "prefix" ? 44 : 44}
            width="134"
            height={mode === "prefix" ? 72 : 112}
            rx="3"
            fill={isSel("connector") ? "#FCF1ED" : "#FFFFFF"}
            stroke={isSel("connector") ? "#C84B24" : "#CCC8BD"}
            strokeWidth={isSel("connector") ? 1.8 : 1}
          />
          {mode === "prefix" ? (
            <>
              <text x="425" y="72" textAnchor="middle" className="bp-title">
                Linear / MLP Proj
              </text>
              <text x="425" y="90" textAnchor="middle" className="bp-sub">
                Maps patch dim → LLM dim
              </text>
              <text x="425" y="105" textAnchor="middle" className="bp-mono-warm">
                [v₁, v₂, …, vₙ]
              </text>
            </>
          ) : (
            <>
              <text x="425" y="72" textAnchor="middle" className="bp-title">
                Cross-Attention
              </text>
              <text x="425" y="90" textAnchor="middle" className="bp-sub">
                Queries (Q) from text
              </text>
              <text x="425" y="105" textAnchor="middle" className="bp-sub">
                Keys/Vals (K, V) from image
              </text>
              <text x="425" y="132" textAnchor="middle" className="bp-mono-warm">
                softmax(Q·Kᵀ/√d)·V
              </text>
            </>
          )}
        </g>

        {/* Text path into stage 3 or 4 */}
        {mode === "prefix" ? (
          <path
            d="M 298 181 L 520 181 L 520 132 L 542 132"
            fill="none"
            stroke="#1A6B5C"
            strokeWidth="1.5"
            markerEnd="url(#arrow-teal)"
          />
        ) : (
          <path
            d="M 298 181 L 425 181 L 425 162"
            fill="none"
            stroke="#1A6B5C"
            strokeWidth="1.5"
            markerEnd="url(#arrow-teal)"
          />
        )}

        {/* Arrow 3 -> 4 */}
        <line
          x1="496"
          y1="80"
          x2="542"
          y2="80"
          stroke="#C84B24"
          strokeWidth="1.6"
          markerEnd="url(#arrow-warm)"
        />

        {/* Stage 4: LLM / Transformer */}
        <g className="bp-node" onClick={() => setStage("llm")}>
          <rect
            x="548"
            y="36"
            width="186"
            height="136"
            rx="3"
            fill={isSel("llm") ? "#FBF7EF" : "#FFFFFF"}
            stroke={isSel("llm") ? "#B47412" : "#CCC8BD"}
            strokeWidth={isSel("llm") ? 1.8 : 1}
          />
          <text x="641" y="62" textAnchor="middle" className="bp-title">
            {mode === "prefix" ? "LLM Backbone" : "Gated LLM / Compact MLP"}
          </text>
          <text x="641" y="78" textAnchor="middle" className="bp-sub">
            {mode === "prefix" ? "Unified visual + text stream" : "Attended visual summary"}
          </text>

          {/* Token sequence visualization */}
          {mode === "prefix" ? (
            <g transform="translate(564, 94)">
              {[0, 1, 2, 3].map((i) => (
                <rect key={`v${i}`} x={i * 20} y="0" width="16" height="20" rx="2" fill="#C84B24" fillOpacity="0.82" />
              ))}
              {[0, 1, 2].map((i) => (
                <rect key={`t${i}`} x={88 + i * 22} y="0" width="18" height="20" rx="2" fill="#1A6B5C" fillOpacity="0.85" />
              ))}
              <text x="36" y="34" textAnchor="middle" className="bp-micro">VISUAL PREFIX</text>
              <text x="118" y="34" textAnchor="middle" className="bp-micro">TEXT</text>
            </g>
          ) : (
            <g transform="translate(566, 96)">
              <rect x="0" y="0" width="150" height="24" rx="2" fill="#F2EFE8" stroke="#CCC8BD" />
              <text x="75" y="15" textAnchor="middle" className="bp-micro">
                Compact Attended Vector (z)
              </text>
              <text x="75" y="42" textAnchor="middle" className="bp-sub">
                Fixed size · fast across video
              </text>
            </g>
          )}
          <text x="641" y="160" textAnchor="middle" className="bp-mono-ink">
            → Grounded Understanding
          </text>
        </g>
      </svg>

      <figcaption className="blueprint-caption">
        <div className="blueprint-caption-main">
          <span className="bp-badge">{note.tag}</span>
          <span>{note.text}</span>
        </div>
        <InlineCiteChips ids={note.papers} onSelectPaper={onSelectPaper} />
      </figcaption>
    </figure>
  );
}

/* ============================================================================
 * 02 · VLA Action Representation Blueprint (3 Paradigms)
 * ========================================================================== */
type ActionParadigm = "discrete" | "flow" | "chunk";

const ACTION_SPECS: Record<
  ActionParadigm,
  {
    title: string;
    rate: string;
    summary: string;
    tradeoff: string;
    papers: string[];
  }
> = {
  discrete: {
    title: "Discrete Action Tokens (256-Bin & FAST)",
    rate: "1–6 Hz (FAST: 1,024-tok DCT+BPE, 5× train)",
    summary:
      "RT-2 and OpenVLA quantize each motor axis into 256 discrete tokens predicted autoregressively; FAST instead compresses whole action chunks via DCT + 1,024-token BPE.",
    tradeoff:
      "Reuses standard next-token loss cleanly, but per-step 256-bin quantization stutters on 50 Hz trajectories without frequency-space compression (FAST).",
    papers: ["rt2", "openvla", "fast"],
  },
  flow: {
    title: "Continuous Flow-Matching Expert",
    rate: "Up to 50 Hz dexterous control",
    summary:
      "A lightweight Action Expert (e.g. 300M params in π₀) iteratively denoises random Gaussian noise into smooth continuous trajectories conditioned on VLM features.",
    tradeoff:
      "Handles multimodal paths (go left OR right around an obstacle without colliding) and continuous contact-rich manipulation.",
    papers: ["diffusion_policy", "pi0", "smolvla"],
  },
  chunk: {
    title: "Action Chunking + Real-Time Inpainting",
    rate: "K = 8 (OFT 26×) to 50 steps/call",
    summary:
      "Instead of predicting one brittle step at a time, the VLA predicts an entire short trajectory horizon (K=8 in OpenVLA-OFT LIBERO; 50–100 in π₀/ACT) and blends chunks asynchronously (RTC).",
    tradeoff:
      "Eliminates compounding drift and pauses between VLM calls—lifting OpenVLA LIBERO success from 76.5% to 97.1% at 26× throughput.",
    papers: ["act", "openvla_oft", "rtc"],
  },
};

export function VlaActionDecoderDiagram({ onSelectPaper }: { onSelectPaper: CiteHandler }) {
  const [paradigm, setParadigm] = useState<ActionParadigm>("flow");
  const spec = ACTION_SPECS[paradigm];

  return (
    <figure className="blueprint-card">
      <div className="blueprint-top">
        <div>
          <span className="eyebrow">INTERACTIVE COMPARISON · HOW VLAs OUTPUT MOTION</span>
          <h4>From Multimodal Brain to Robot Actuators</h4>
        </div>
        <div className="seg-group" role="group" aria-label="Action decoding paradigm">
          <button
            type="button"
            className={paradigm === "discrete" ? "active" : ""}
            onClick={() => setParadigm("discrete")}
          >
            Discrete Tokens
          </button>
          <button
            type="button"
            className={paradigm === "flow" ? "active" : ""}
            onClick={() => setParadigm("flow")}
          >
            Flow / Diffusion
          </button>
          <button
            type="button"
            className={paradigm === "chunk" ? "active" : ""}
            onClick={() => setParadigm("chunk")}
          >
            Action Chunking
          </button>
        </div>
      </div>

      <svg viewBox="0 0 760 220" className="blueprint-svg" role="img" aria-label="VLA action decoder diagram">
        <defs>
          <marker id="vla-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 2 L 8 5 L 1 8 z" fill="#84817A" />
          </marker>
          <marker id="vla-warm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 2 L 8 5 L 1 8 z" fill="#C84B24" />
          </marker>
        </defs>

        <g className="draft-headers">
          <text x="95" y="18" textAnchor="middle">EMBODIED INPUTS</text>
          <text x="290" y="18" textAnchor="middle">VLM BACKBONE</text>
          <text x="515" y="18" textAnchor="middle">ACTION DECODER</text>
          <text x="692" y="18" textAnchor="middle">ROBOT OUTPUT</text>
        </g>

        {/* Inputs Stack */}
        <g>
          <rect x="20" y="34" width="150" height="40" rx="3" fill="#EFF4F9" stroke="#B7CCE0" />
          <text x="95" y="51" textAnchor="middle" className="bp-mono-blue">CAMERA RGB</text>
          <text x="95" y="65" textAnchor="middle" className="bp-micro">Overhead + Wrist POV</text>

          <rect x="20" y="86" width="150" height="40" rx="3" fill="#F2F9F7" stroke="#A8CFC7" />
          <text x="95" y="103" textAnchor="middle" className="bp-mono-teal">INSTRUCTION</text>
          <text x="95" y="117" textAnchor="middle" className="bp-micro">&quot;Fold the shirt / Pick cup&quot;</text>

          <rect x="20" y="138" width="150" height="40" rx="3" fill="#FBF7EF" stroke="#DFC89E" />
          <text x="95" y="155" textAnchor="middle" className="bp-mono-ochre">PROPRIOCEPTION</text>
          <text x="95" y="169" textAnchor="middle" className="bp-micro">Joints q, Pose, Gripper</text>
        </g>

        {/* Arrows into Backbone */}
        <line x1="172" y1="54" x2="215" y2="85" stroke="#84817A" strokeWidth="1.2" markerEnd="url(#vla-arr)" />
        <line x1="172" y1="106" x2="215" y2="106" stroke="#84817A" strokeWidth="1.2" markerEnd="url(#vla-arr)" />
        <line x1="172" y1="158" x2="215" y2="127" stroke="#84817A" strokeWidth="1.2" markerEnd="url(#vla-arr)" />

        {/* Pretrained VLM Backbone */}
        <rect x="220" y="42" width="140" height="128" rx="3" fill="#FFFFFF" stroke="#141413" strokeWidth="1.4" />
        <text x="290" y="76" textAnchor="middle" className="bp-title">Pretrained VLM</text>
        <text x="290" y="95" textAnchor="middle" className="bp-sub">Web semantics +</text>
        <text x="290" y="110" textAnchor="middle" className="bp-sub">spatial grounding</text>
        <rect x="238" y="126" width="104" height="26" rx="2" fill="#F7F6F2" stroke="#E2DFD7" />
        <text x="290" y="143" textAnchor="middle" className="bp-micro">PaliGemma · Llama · Eagle</text>

        {/* Arrow Backbone -> Action Decoder */}
        <line x1="364" y1="106" x2="404" y2="106" stroke="#C84B24" strokeWidth="1.6" markerEnd="url(#vla-warm)" />

        {/* Action Decoder Box (Dynamic per Paradigm) */}
        <rect x="410" y="34" width="210" height="146" rx="3" fill="#FCF1ED" stroke="#C84B24" strokeWidth="1.5" />

        {paradigm === "discrete" && (
          <g>
            <text x="515" y="57" textAnchor="middle" className="bp-title">Autoregressive Bins</text>
            <text x="515" y="73" textAnchor="middle" className="bp-sub">Softmax over 256 action tokens</text>
            {/* Quantized bin visualization */}
            {[0, 1, 2, 3, 4, 5, 6].map((i) => (
              <g key={i} transform={`translate(${424 + i * 26}, 88)`}>
                <rect
                  x="0"
                  y="0"
                  width="21"
                  height="34"
                  rx="2"
                  fill={i === 2 || i === 6 ? "#C84B24" : "#FFFFFF"}
                  stroke="#C84B24"
                  strokeOpacity="0.55"
                />
                <text
                  x="10.5"
                  y="20"
                  textAnchor="middle"
                  className="bp-micro"
                  style={{ fill: i === 2 || i === 6 ? "#FFFFFF" : "#141413" }}
                >
                  {[128, 94, 211, 128, 129, 127, 4][i]}
                </text>
              </g>
            ))}
            <text x="515" y="144" textAnchor="middle" className="bp-micro">
              [Δx, Δy, Δz, roll, pitch, yaw, grip]
            </text>
            <text x="515" y="164" textAnchor="middle" className="bp-mono-warm">
              RT-2 · OpenVLA (256-bin) · FAST (1024 BPE)
            </text>
          </g>
        )}

        {paradigm === "flow" && (
          <g>
            <text x="515" y="57" textAnchor="middle" className="bp-title">Flow-Matching Expert</text>
            <text x="515" y="73" textAnchor="middle" className="bp-sub">Denoise noise ε → smooth action vector</text>
            {/* Noise dots -> curved flow arrows -> clean bimodal paths */}
            <circle cx="436" cy="108" r="3" fill="#84817A" />
            <circle cx="446" cy="122" r="3" fill="#84817A" />
            <circle cx="432" cy="127" r="3" fill="#84817A" />
            <circle cx="445" cy="98" r="3" fill="#84817A" />
            <text x="439" y="146" textAnchor="middle" className="bp-micro">Noise t=0</text>

            <path d="M 456 108 C 490 88, 528 88, 574 96" fill="none" stroke="#C84B24" strokeWidth="2" />
            <path d="M 456 120 C 490 138, 528 138, 574 130" fill="none" stroke="#28598A" strokeWidth="1.8" strokeDasharray="3 2" />
            <circle cx="578" cy="96" r="4.5" fill="#C84B24" />
            <circle cx="578" cy="130" r="4.5" fill="#28598A" />
            <text x="582" y="148" textAnchor="middle" className="bp-micro">Valid modes</text>

            <text x="515" y="166" textAnchor="middle" className="bp-mono-warm">
              10 ODE steps · π₀ (300M) · GR00T
            </text>
          </g>
        )}

        {paradigm === "chunk" && (
          <g>
            <text x="515" y="57" textAnchor="middle" className="bp-title">Chunk Horizon (k = 16–50)</text>
            <text x="515" y="73" textAnchor="middle" className="bp-sub">Execute frozen head while inpainting next</text>
            {/* Overlapping chunk timeline */}
            <rect x="424" y="90" width="112" height="18" rx="2" fill="#28598A" fillOpacity="0.88" />
            <text x="480" y="102" textAnchor="middle" className="bp-micro" style={{ fill: "#FFFFFF" }}>
              Chunk t (executing)
            </text>
            <rect x="470" y="114" width="136" height="18" rx="2" fill="#C84B24" fillOpacity="0.85" />
            <text x="538" y="126" textAnchor="middle" className="bp-micro" style={{ fill: "#FFFFFF" }}>
              Chunk t+1 (inpainted)
            </text>
            <line x1="470" y1="84" x2="470" y2="140" stroke="#141413" strokeDasharray="2 2" />
            <text x="515" y="164" textAnchor="middle" className="bp-mono-warm">
              ACT · OpenVLA-OFT · RTC
            </text>
          </g>
        )}

        {/* Arrow Decoder -> Output */}
        <line x1="624" y1="106" x2="648" y2="106" stroke="#C84B24" strokeWidth="1.6" markerEnd="url(#vla-warm)" />

        {/* Robot Motor Output */}
        <rect x="652" y="52" width="88" height="108" rx="3" fill="#F2F9F7" stroke="#1A6B5C" strokeWidth="1.2" />
        <text x="696" y="78" textAnchor="middle" className="bp-mono-teal">MOTORS</text>
        <text x="696" y="98" textAnchor="middle" className="bp-sub">ΔX, ΔY, ΔZ</text>
        <text x="696" y="114" textAnchor="middle" className="bp-sub">Rotation</text>
        <text x="696" y="130" textAnchor="middle" className="bp-sub">Gripper</text>
        <text x="696" y="149" textAnchor="middle" className="bp-micro">Closed Loop ↻</text>

        {/* Closed-loop feedback line */}
        <path
          d="M 696 164 L 696 202 L 95 202 L 95 184"
          fill="none"
          stroke="#1A6B5C"
          strokeWidth="1.2"
          strokeDasharray="4 3"
          markerEnd="url(#vla-arr)"
        />
        <text x="395" y="197" textAnchor="middle" className="bp-micro">
          NEXT TIMESTEP: NEW CAMERA FRAME + UPDATED ARM STATE
        </text>
      </svg>

      <figcaption className="blueprint-caption">
        <div className="blueprint-caption-main">
          <span className="bp-badge">{spec.title} · {spec.rate}</span>
          <span>
            {spec.summary} <em>{spec.tradeoff}</em>
          </span>
        </div>
        <InlineCiteChips ids={spec.papers} onSelectPaper={onSelectPaper} />
      </figcaption>
    </figure>
  );
}

/* ============================================================================
 * 03 · Dual-System Real-World Robotics Stack (Fast & Slow Loops)
 * ========================================================================== */
type RobotProfileId = "groot" | "helix" | "gemini" | "smolvla";

const ROBOT_PROFILES: Record<
  RobotProfileId,
  {
    name: string;
    s2Label: string;
    s2Hz: string;
    s1Label: string;
    s1Hz: string;
    s0Note: string;
    highlight: string;
    paperId: string;
  }
> = {
  groot: {
    name: "GR00T N1",
    s2Label: "NVIDIA Eagle-2 VLM (1.34B)",
    s2Hz: "10 Hz",
    s1Label: "Diffusion Transformer (DiT Flow Matching)",
    s1Hz: "63.9 ms / 16-action chunk",
    s0Note: "Humanoid whole-body controller + synthetic Omniverse + human video data pyramid",
    highlight: "Open 2.2B humanoid foundation model separating semantic planning from continuous DiT action chunks.",
    paperId: "groot_n1",
  },
  helix: {
    name: "Figure Helix",
    s2Label: "Pretrained 7B VLM (Onboard GPU)",
    s2Hz: "7–9 Hz",
    s1Label: "80M Cross-Attention Visuomotor Transformer",
    s1Hz: "200 Hz (35-DoF upper body)",
    s0Note: "Full-body stability & torque servo loop (up to 1 kHz in Helix 02)",
    highlight: "Runs entirely onboard low-power GPUs for continuous upper-body and individual finger dexterity.",
    paperId: "helix",
  },
  gemini: {
    name: "Gemini Robotics",
    s2Label: "Gemini 2.0 + Embodied Reasoning (Cloud)",
    s2Hz: "Subtask + 3D spatial grounding",
    s1Label: "Onboard Local Action Decoder",
    s1Hz: "50 Hz effective chunk execution",
    s0Note: "Safety bounds + cross-embodiment motion transfer to arms and bimanual platforms",
    highlight: "Pairs cloud-scale 3D spatial & reasoning intelligence with a low-latency local motor decoder.",
    paperId: "gemini_robotics",
  },
  smolvla: {
    name: "SmolVLA",
    s2Label: "Frozen VLM (first 16 layers, ~350M)",
    s2Hz: "Async perception thread",
    s1Label: "100M Flow-Matching Action Expert",
    s1Hz: "Consumer GPU real-time loop",
    s0Note: "Trained on community LeRobot datasets for affordable single-arm & desktop robots",
    highlight: "Proves capable VLAs don't require data-center GPUs—450M total parameters with async execution.",
    paperId: "smolvla",
  },
};

export function DualSystemRoboticsDiagram({ onSelectPaper }: { onSelectPaper: CiteHandler }) {
  const [profile, setProfile] = useState<RobotProfileId>("groot");
  const p = ROBOT_PROFILES[profile];

  return (
    <figure className="blueprint-card">
      <div className="blueprint-top">
        <div>
          <span className="eyebrow">REAL-WORLD DEPLOYMENT · INSPECT A ROBOT STACK</span>
          <h4>Dual-System &ldquo;Fast &amp; Slow&rdquo; Control Architecture</h4>
        </div>
        <div className="seg-group" role="group" aria-label="Real robotics VLA profile">
          {(Object.keys(ROBOT_PROFILES) as RobotProfileId[]).map((id) => (
            <button
              type="button"
              key={id}
              className={profile === id ? "active" : ""}
              onClick={() => setProfile(id)}
            >
              {ROBOT_PROFILES[id].name}
            </button>
          ))}
        </div>
      </div>

      <svg viewBox="0 0 760 226" className="blueprint-svg" role="img" aria-label="Dual system robotics control hierarchy">
        <defs>
          <marker id="ds-down" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 2 L 8 5 L 1 8 z" fill="#C84B24" />
          </marker>
        </defs>

        {/* System 2 */}
        <rect x="26" y="16" width="708" height="56" rx="3" fill="#EFF4F9" stroke="#28598A" strokeWidth="1.4" />
        <text x="44" y="38" className="bp-mono-blue">SYSTEM 2 · SLOW SEMANTIC BRAIN</text>
        <text x="44" y="57" className="bp-title">{p.s2Label}</text>
        <rect x="504" y="28" width="214" height="32" rx="2" fill="#FFFFFF" stroke="#B7CCE0" />
        <text x="611" y="48" textAnchor="middle" className="bp-mono-blue">{p.s2Hz}</text>

        {/* Connector S2 -> S1 */}
        <line x1="170" y1="74" x2="170" y2="96" stroke="#C84B24" strokeWidth="1.6" markerEnd="url(#ds-down)" />
        <text x="184" y="90" className="bp-micro">
          LATENT TASK INTENT / SUBGOAL EMBEDDINGS (ASYNC)
        </text>

        {/* System 1 */}
        <rect x="26" y="100" width="708" height="56" rx="3" fill="#FCF1ED" stroke="#C84B24" strokeWidth="1.5" />
        <text x="44" y="122" className="bp-mono-warm">SYSTEM 1 · FAST VISUOMOTOR POLICY</text>
        <text x="44" y="141" className="bp-title">{p.s1Label}</text>
        <rect x="504" y="112" width="214" height="32" rx="2" fill="#FFFFFF" stroke="#E8B8A7" />
        <text x="611" y="132" textAnchor="middle" className="bp-mono-warm">{p.s1Hz}</text>

        {/* Connector S1 -> S0 */}
        <line x1="170" y1="158" x2="170" y2="176" stroke="#1A6B5C" strokeWidth="1.5" markerEnd="url(#ds-down)" />
        <text x="184" y="171" className="bp-micro">
          SMOOTH ACTION CHUNKS → JOINT TARGETS &amp; GRIPPER COMMANDS
        </text>

        {/* System 0 / Hardware */}
        <rect x="26" y="180" width="708" height="36" rx="3" fill="#F2F9F7" stroke="#1A6B5C" strokeWidth="1.2" />
        <text x="44" y="202" className="bp-mono-teal">HARDWARE / SERVO LAYER</text>
        <text x="234" y="202" className="bp-sub">{p.s0Note}</text>
      </svg>

      <figcaption className="blueprint-caption">
        <div className="blueprint-caption-main">
          <span className="bp-badge">{p.name}</span>
          <span>{p.highlight}</span>
        </div>
        <InlineCiteChips ids={[p.paperId]} onSelectPaper={onSelectPaper} />
      </figcaption>
    </figure>
  );
}

/* ============================================================================
 * 04 · How VLAs Solve Robotics (Classical Stack vs. VLA Paradigm Explorer)
 * ========================================================================== */
type BottleneckId = "pipeline" | "data" | "planning" | "dexterity" | "ceiling";

type BottleneckSpec = {
  tab: string;
  classicSteps: [string, string, string];
  classicFail: string;
  vlaSteps: [string, string, string];
  vlaWin: string;
  badge: string;
  impact: string;
  papers: string[];
};

const BOTTLENECKS: Record<BottleneckId, BottleneckSpec> = {
  pipeline: {
    tab: "Brittle Pipeline",
    classicSteps: ["RGB-D → 6D CAD Pose", "RRT Motion Planner", "Open-Loop Pose Plan + Joint PID"],
    classicFail: "2cm pose error or crumpled cloth crashes entire chain",
    vlaSteps: ["Raw RGB + Language", "Unified VLM Backbone", "Closed-Loop Flow Policy"],
    vlaWin: "No CAD mesh needed; reacts continuously every tick",
    badge: "END-TO-END VISUOMOTOR",
    impact:
      "Collapses brittle perception → pose → planning cascades into one differentiable policy—unlocking deformable laundry folding and cluttered tabletop manipulation.",
    papers: ["diffusion_policy", "pi0"],
  },
  data: {
    tab: "Data Scarcity",
    classicSteps: ["10k Demos / 1 Task", "Single Robot Arm", "Zero Cross-Reuse"],
    classicFail: "New robot or kitchen forces starting from scratch",
    vlaSteps: ["Web VLM Pretraining", "OXE + DROID + Sim", "Few-Shot Adaptation"],
    vlaWin: "Positive transfer across 22+ robot embodiments",
    badge: "CROSS-EMBODIMENT SCALE",
    impact:
      "Web vision-language pretraining supplies object semantics for free, while pooling 1M+ multi-robot trajectories (OXE) and 564 real scenes (DROID) slashes per-task demo needs.",
    papers: ["oxe", "droid", "rdt1b", "groot_n1"],
  },
  planning: {
    tab: "Open-World Plan",
    classicSteps: ["Hardcoded FSM", "Fixed Object IDs", "No Recovery Logic"],
    classicFail: "Cannot parse 'tidy the counter' or recover on slip",
    vlaSteps: ["Embodied Reasoning", "Visual CoT + Subgoals", "Reactive Re-Planning"],
    vlaWin: "+28% generalization (ECoT) with zero extra robot data",
    badge: "SEMANTIC REASONING",
    impact:
      "Embodied Chain-of-Thought (ECoT), Gemini Robotics-ER, and π₀.₅ decompose open-ended human instructions into grounded 3D subgoals and recover live when objects move.",
    papers: ["saycan", "palme", "ecot", "pi05"],
  },
  dexterity: {
    tab: "Contact & Cloth",
    classicSteps: ["Rigid Kinematics", "MSE Regression", "1-Step Imitation"],
    classicFail: "Averages left/right paths into obstacle; stutters",
    vlaSteps: ["Flow / Diffusion Expert", "16–50 Step Chunks", "50–200 Hz Async (RTC)"],
    vlaWin: "Commits cleanly to one mode with smooth compliance",
    badge: "GENERATIVE DEXTERITY",
    impact:
      "Diffusion & Flow Matching capture multimodal trajectories (+46.9% gain) while Action Chunking and Real-Time Inpainting (RTC) deliver smooth 50–200 Hz bimanual control.",
    papers: ["diffusion_policy", "act", "pi0", "rtc"],
  },
  ceiling: {
    tab: "Imitation Ceiling",
    classicSteps: ["Teleop Demos Only", "Behavior Cloning", "Compounding Drift"],
    classicFail: "Never exceeds human teleop speed; repeats errors",
    vlaSteps: ["Offline RL Pretrain", "Autonomous Rollouts", "RECAP Corrections"],
    vlaWin: ">2× throughput & ~50% fewer failures (π*₀.₆)",
    badge: "LEARNING FROM EXPERIENCE",
    impact:
      "Advantage-conditioned RL (π*₀.₆ RECAP) learns from autonomous deployments and brief human interventions—allowing VLAs to improve past demonstration quality.",
    papers: ["pi06", "pi05"],
  },
};

export function RoboticsShiftDiagram({ onSelectPaper }: { onSelectPaper: CiteHandler }) {
  const [selected, setSelected] = useState<BottleneckId>("pipeline");
  const spec = BOTTLENECKS[selected];

  return (
    <figure className="blueprint-card">
      <div className="blueprint-top">
        <div>
          <span className="eyebrow">PARADIGM SHIFT · SELECT A CLASSICAL BOTTLENECK</span>
          <h4>Classical Robotics Stack vs. VLA Architecture</h4>
        </div>
        <div className="seg-group" role="group" aria-label="Robotics bottleneck comparison">
          {(Object.keys(BOTTLENECKS) as BottleneckId[]).map((id) => (
            <button
              type="button"
              key={id}
              className={selected === id ? "active" : ""}
              onClick={() => setSelected(id)}
            >
              {BOTTLENECKS[id].tab}
            </button>
          ))}
        </div>
      </div>

      <svg viewBox="0 0 760 228" className="blueprint-svg" role="img" aria-label="Classical robotics versus VLA comparison diagram">
        <defs>
          <marker id="sh-fail" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 2 L 8 5 L 1 8 z" fill="#B8333D" />
          </marker>
          <marker id="sh-win" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 2 L 8 5 L 1 8 z" fill="#1A6B5C" />
          </marker>
        </defs>

        {/* Top Lane: Classical Robotics */}
        <rect x="20" y="14" width="720" height="88" rx="3" fill="#FDF6F6" stroke="#E5B9BD" strokeWidth="1.2" />
        <text x="36" y="33" className="bp-mono-crimson">CLASSICAL ROBOTICS STACK · WHERE IT BREAKS</text>

        <rect x="36" y="44" width="166" height="32" rx="2" fill="#FFFFFF" stroke="#D9A7AC" />
        <text x="119" y="64" textAnchor="middle" className="bp-title">{spec.classicSteps[0]}</text>
        <line x1="205" y1="60" x2="232" y2="60" stroke="#B8333D" strokeWidth="1.3" markerEnd="url(#sh-fail)" />

        <rect x="238" y="44" width="166" height="32" rx="2" fill="#FFFFFF" stroke="#D9A7AC" />
        <text x="321" y="64" textAnchor="middle" className="bp-title">{spec.classicSteps[1]}</text>
        <line x1="407" y1="60" x2="434" y2="60" stroke="#B8333D" strokeWidth="1.3" markerEnd="url(#sh-fail)" />

        <rect x="440" y="44" width="166" height="32" rx="2" fill="#FFFFFF" stroke="#D9A7AC" />
        <text x="523" y="64" textAnchor="middle" className="bp-title">{spec.classicSteps[2]}</text>

        <rect x="616" y="44" width="110" height="32" rx="2" fill="#B8333D" />
        <text x="671" y="64" textAnchor="middle" className="bp-micro" style={{ fill: "#FFFFFF", fontWeight: 600 }}>
          FAILURE POINT
        </text>
        <text x="36" y="92" className="bp-sub" style={{ fill: "#8F252D" }}>
          ✕ {spec.classicFail}
        </text>

        {/* Bottom Lane: VLA Paradigm */}
        <rect x="20" y="118" width="720" height="94" rx="3" fill="#F2F9F7" stroke="#A8CFC7" strokeWidth="1.4" />
        <text x="36" y="138" className="bp-mono-teal">VLA PARADIGM · HOW IT SOLVES IT</text>

        <rect x="36" y="149" width="166" height="32" rx="2" fill="#FFFFFF" stroke="#99C7BD" />
        <text x="119" y="169" textAnchor="middle" className="bp-title">{spec.vlaSteps[0]}</text>
        <line x1="205" y1="165" x2="232" y2="165" stroke="#1A6B5C" strokeWidth="1.4" markerEnd="url(#sh-win)" />

        <rect x="238" y="149" width="166" height="32" rx="2" fill="#FCF1ED" stroke="#C84B24" strokeWidth="1.3" />
        <text x="321" y="169" textAnchor="middle" className="bp-title">{spec.vlaSteps[1]}</text>
        <line x1="407" y1="165" x2="434" y2="165" stroke="#1A6B5C" strokeWidth="1.4" markerEnd="url(#sh-win)" />

        <rect x="440" y="149" width="166" height="32" rx="2" fill="#FFFFFF" stroke="#1A6B5C" strokeWidth="1.3" />
        <text x="523" y="169" textAnchor="middle" className="bp-title">{spec.vlaSteps[2]}</text>

        <rect x="616" y="149" width="110" height="32" rx="2" fill="#1A6B5C" />
        <text x="671" y="169" textAnchor="middle" className="bp-micro" style={{ fill: "#FFFFFF", fontWeight: 600 }}>
          BREAKTHROUGH
        </text>
        <text x="36" y="201" className="bp-sub" style={{ fill: "#145246", fontWeight: 500 }}>
          ✓ {spec.vlaWin}
        </text>
      </svg>

      <figcaption className="blueprint-caption">
        <div className="blueprint-caption-main">
          <span className="bp-badge">{spec.badge}</span>
          <span>{spec.impact}</span>
        </div>
        <InlineCiteChips ids={spec.papers} onSelectPaper={onSelectPaper} />
      </figcaption>
    </figure>
  );
}
