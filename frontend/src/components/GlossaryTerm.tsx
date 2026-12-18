import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { X } from "lucide-react";

export type GlossaryKey =
  | "cross_attention"
  | "proprioception"
  | "flow_matching"
  | "action_chunking"
  | "ablation"
  | "inverse_kinematics"
  | "visual_tokens";

type GlossaryEntry = {
  term: string;
  tag: string;
  summary: string;
  formula?: string;
};

const GLOSSARY: Record<GlossaryKey, GlossaryEntry> = {
  cross_attention: {
    term: "Cross-Attention",
    tag: "VLM GROUNDING",
    summary:
      "Text words emit queries (Q) that score every image patch key (K) via dot products, pulling a weighted sum of visual values (V) from only the relevant region. In SeqVLA, per-word spatial maps intersect via Product-of-Experts.",
    formula: "Attn(Q, K, V) = softmax(Q · Kᵀ / √d) · V",
  },
  proprioception: {
    term: "Proprioception",
    tag: "BODY STATE",
    summary:
      "The robot's internal sense of its own body—joint angles, end-effector (x, y, z) pose, gripper width, and finger contact—fed alongside camera frames every step.",
  },
  flow_matching: {
    term: "Flow Matching",
    tag: "CONTINUOUS ACTION HEAD",
    summary:
      "Learns a smooth velocity field transporting Gaussian noise ε into valid continuous trajectories in ~10 ODE steps, avoiding the mode-averaging trap of MSE. (Forward convention τ: 0→1 shown; π₀/openpi integrates backward with u = ε − A and shifted Beta sampling.)",
    formula: "A^(τ) = τ·A + (1 − τ)·ε  (τ: 0→1),  v_θ ≈ A − ε",
  },
  action_chunking: {
    term: "Action Chunking",
    tag: "TEMPORAL HORIZON",
    summary:
      "Predicting a short horizon of k = 8–50 future motor steps in one forward pass, then overlapping or inpainting new chunks asynchronously (RTC) for smooth high-Hz control without losing reactivity.",
  },
  ablation: {
    term: "Causal Ablation",
    tag: "MECHANISTIC INTERPRETABILITY",
    summary:
      "Clamping a specific neuron or fusion channel to 0.0 (silencing) or a fixed value during live rollout to verify whether it causally drives a behavior rather than merely correlating with it.",
  },
  inverse_kinematics: {
    term: "Inverse Kinematics (IK)",
    tag: "ROBOT GEOMETRY",
    summary:
      "Computes joint angles that place the gripper at a desired 3D Cartesian position (x, y, z). Full 6-DOF industrial IK solves position + wrist orientation; SeqVLA's 3D Replay uses 3-DOF position IK (base yaw, shoulder, elbow) with a vertical wrist.",
  },
  visual_tokens: {
    term: "Visual Tokens",
    tag: "VISION TRANSFORMER",
    summary:
      "Fixed-size image patches (e.g. 14×14 or 16×16 px) embedded as vectors—creating hundreds to thousands of tokens per camera frame (e.g. 2 × 27² = 1,458 on dual-cam 384/14) that dominate VLM attention latency.",
  },
};

export function GlossaryTerm({ id, children }: { id: GlossaryKey; children?: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  const [alignRight, setAlignRight] = useState(false);
  const wrapRef = useRef<HTMLSpanElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popRef = useRef<HTMLSpanElement | null>(null);
  const entry = GLOSSARY[id];

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  useLayoutEffect(() => {
    if (!open || !wrapRef.current) return;
    const rect = wrapRef.current.getBoundingClientRect();
    const popWidth = popRef.current?.offsetWidth ?? 272;
    setAlignRight(rect.left + popWidth > window.innerWidth - 16);
  }, [open]);

  if (!entry) return <>{children}</>;

  return (
    <span className="glossary-wrap" ref={wrapRef}>
      <button
        ref={triggerRef}
        type="button"
        className={`glossary-trigger ${open ? "open" : ""}`}
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-haspopup="dialog"
      >
        {children ?? entry.term}
      </button>
      {open && (
        <span
          ref={popRef}
          className={`glossary-popover ${alignRight ? "align-right" : ""}`}
          role="dialog"
          aria-label={entry.term}
        >
          <span className="glossary-pop-head">
            <span className="eyebrow">{entry.tag}</span>
            <button
              type="button"
              className="glossary-close"
              onClick={() => {
                setOpen(false);
                triggerRef.current?.focus();
              }}
              aria-label="Close definition"
            >
              <X size={11} />
            </button>
          </span>
          <strong>{entry.term}</strong>
          <span className="glossary-pop-body">{entry.summary}</span>
          {entry.formula && <code className="glossary-pop-formula">{entry.formula}</code>}
        </span>
      )}
    </span>
  );
}
