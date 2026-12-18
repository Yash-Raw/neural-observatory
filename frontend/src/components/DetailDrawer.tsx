import React, { useEffect, useRef } from "react";
import { Ban, Flame, RotateCcw, X } from "lucide-react";
import type {
  DetailTab,
  EpisodeResponse,
  EpisodeStep,
  NeuronDetail,
  NeuronLayer,
  SelectedNeuron,
} from "../types";
import { GlossaryTerm } from "./GlossaryTerm";

type GatedLayer = "fusion" | "hidden_1" | "hidden_2";

type Props = {
  open: boolean;
  tab: DetailTab;
  onTabChange: (tab: DetailTab) => void;
  onClose: () => void;
  episode: EpisodeResponse | null;
  step: EpisodeStep | null;
  stepIndex: number;
  onSelectStep: (idx: number) => void;
  selectedNeuron: SelectedNeuron;
  onSelectNeuron: (layer: NeuronLayer, index: number) => void;
  neuronDetail: NeuronDetail | null;
  neuronLoading: boolean;
  interventions: Record<string, number>;
  onSetIntervention: (layer: GatedLayer, index: number, value: number | null) => void;
};

export default function DetailDrawer({
  open,
  tab,
  onTabChange,
  onClose,
  episode,
  step,
  stepIndex,
  onSelectStep,
  selectedNeuron,
  onSelectNeuron,
  neuronDetail,
  neuronLoading,
  interventions,
  onSetIntervention,
}: Props) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    prevFocusRef.current = document.activeElement as HTMLElement | null;
    closeBtnRef.current?.focus();

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      prevFocusRef.current?.focus?.();
    };
  }, [open, onClose]);

  if (!open) return null;

  const layerCounts: Record<NeuronLayer, number> = {
    fusion: episode?.neuron_labels.fusion.length ?? 25,
    hidden_1: episode?.neuron_labels.hidden_1.length ?? 24,
    hidden_2: episode?.neuron_labels.hidden_2.length ?? 16,
    phase_head: episode?.phase_names.length ?? 7,
    motor_head: 4,
    action_head: 3,
  };

  const layerValues: Record<NeuronLayer, number[]> = {
    fusion: step?.fusion.map((f) => f.value) ?? Array(25).fill(0),
    hidden_1: step?.activations.hidden_1 ?? Array(24).fill(0),
    hidden_2: step?.activations.hidden_2 ?? Array(16).fill(0),
    phase_head: step?.phase_logits ?? Array(7).fill(0),
    motor_head: step
      ? [step.delta.dx, step.delta.dy, step.delta.dz, step.gripper_cmd]
      : Array(4).fill(0),
    action_head: step?.action_logits ?? Array(3).fill(0),
  };

  const isIntervenable =
    selectedNeuron.layer === "fusion" ||
    selectedNeuron.layer === "hidden_1" ||
    selectedNeuron.layer === "hidden_2";
  const interventionKey = `${selectedNeuron.layer}:${selectedNeuron.index}`;
  const currentIntervention =
    interventionKey in interventions ? interventions[interventionKey] : null;

  const neuronSeries: number[] | null =
    episode &&
    (selectedNeuron.layer === "fusion" ||
      selectedNeuron.layer === "hidden_1" ||
      selectedNeuron.layer === "hidden_2")
      ? episode.raster[selectedNeuron.layer][selectedNeuron.index] ?? null
      : null;
  const seriesMax = neuronSeries ? Math.max(0.05, ...neuronSeries.map(Math.abs)) : 1;

  const runtimeName =
    episode?.device === "browser-ts"
      ? "In-Browser TS Engine"
      : `PyTorch (${(episode?.device ?? "cpu").toUpperCase()})`;

  const corrVal = neuronDetail?.correlation;
  const causalEff = neuronDetail?.causal_effect;

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="inspector-drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Neuron Specimen Inspector"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="inspector-head">
          <div>
            <span className="eyebrow">
              SPECIMEN INSPECTOR · STEP {stepIndex + 1} · {runtimeName}
            </span>
            <h3>
              {tab === "decision"
                ? "Logits & Closed-Loop Telemetry"
                : neuronDetail
                  ? neuronDetail.label
                  : "Internal Weights & Logits"}
            </h3>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="icon-btn"
            onClick={onClose}
            title="Close inspector (Esc)"
            aria-label="Close inspector"
          >
            <X size={15} />
          </button>
        </div>

        <div className="inspector-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "neuron"}
            className={tab === "neuron" ? "active" : ""}
            onClick={() => onTabChange("neuron")}
          >
            Neuron Math &amp; Knockout
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "decision"}
            className={tab === "decision" ? "active" : ""}
            onClick={() => onTabChange("decision")}
          >
            Logits &amp; Telemetry
          </button>
        </div>

        {!episode || !step ? (
          <p className="muted" style={{ padding: 16 }}>
            Run an episode to inspect exact model weights and activations.
          </p>
        ) : (
          <div className="inspector-body">
            {tab !== "decision" ? (
              <div className="inspector-stack">
                {/* Layer & Unit Matrix Selector (now includes Fusion!) */}
                <section>
                  <div className="sec-head">
                    <h4>Layer &amp; Unit</h4>
                    <div className="seg-group">
                      {(["fusion", "hidden_1", "hidden_2", "phase_head", "motor_head"] as NeuronLayer[]).map(
                        (layer) => (
                          <button
                            type="button"
                            key={layer}
                            className={selectedNeuron.layer === layer ? "active" : ""}
                            onClick={() => onSelectNeuron(layer, 0)}
                          >
                            {layer === "fusion"
                              ? "Fus"
                              : layer === "hidden_1"
                                ? "L1"
                                : layer === "hidden_2"
                                  ? "L2"
                                  : layer === "phase_head"
                                    ? "Phase"
                                    : "Motor"}
                          </button>
                        )
                      )}
                    </div>
                  </div>

                  <div className="unit-grid">
                    {Array.from({ length: layerCounts[selectedNeuron.layer] }, (_, idx) => {
                      const val = layerValues[selectedNeuron.layer][idx] ?? 0;
                      const max = Math.max(
                        0.001,
                        ...layerValues[selectedNeuron.layer].map(Math.abs)
                      );
                      const norm = Math.abs(val) / max;
                      const role =
                        selectedNeuron.layer === "fusion"
                          ? episode.neuron_labels.fusion[idx]
                          : selectedNeuron.layer === "hidden_1"
                            ? episode.neuron_labels.hidden_1[idx]
                            : selectedNeuron.layer === "hidden_2"
                              ? episode.neuron_labels.hidden_2[idx]
                              : selectedNeuron.layer === "phase_head"
                                ? episode.phase_names[idx]
                                : episode.motor_names[idx];
                      const shortTag =
                        selectedNeuron.layer === "phase_head"
                          ? episode.phase_names[idx].slice(0, 4)
                          : selectedNeuron.layer === "motor_head"
                            ? ["ΔX", "ΔY", "ΔZ", "Grip"][idx]
                            : selectedNeuron.layer === "fusion"
                              ? `F${idx + 1}`
                              : `#${idx + 1}`;
                      const ablated = `${selectedNeuron.layer}:${idx}` in interventions;
                      return (
                        <button
                          type="button"
                          key={idx}
                          title={`${shortTag} · ${role}`}
                          className={`unit-cell ${selectedNeuron.index === idx ? "selected" : ""} ${
                            ablated ? "ablated" : ""
                          }`}
                          onClick={() => onSelectNeuron(selectedNeuron.layer, idx)}
                          style={{
                            // Unified color grammar: Teal (+) vs Crimson (−)
                            background: ablated
                              ? "#FCEBED"
                              : val > 0.01
                                ? `rgba(26, 107, 92, ${(0.06 + norm * 0.22).toFixed(3)})`
                                : val < -0.01
                                  ? `rgba(184, 51, 61, ${(0.06 + norm * 0.22).toFixed(3)})`
                                  : "#FAF8F4",
                          }}
                        >
                          <span>{shortTag}</span>
                          <b>{val.toFixed(2)}</b>
                        </button>
                      );
                    })}
                  </div>
                </section>

                {/* Probe Evidence & Measured Causal Profile */}
                {neuronDetail && (corrVal !== undefined || causalEff) && (
                  <section className="probe-meta-strip">
                    <div className="probe-pill">
                      <span className="eyebrow">PROBE CORRELATION</span>
                      <code className="mono">
                        {corrVal === null || corrVal === undefined
                          ? selectedNeuron.layer === "fusion" && selectedNeuron.index >= 20
                            ? "Raw Sensor (N/A)"
                            : "Output Readout"
                          : `r = ${corrVal >= 0 ? "+" : ""}${corrVal.toFixed(3)}${
                              Math.abs(corrVal) < 0.45 ? " · weak/polysemantic" : ""
                            }`}
                      </code>
                    </div>
                    {causalEff && (
                      <div className="probe-pill">
                        <span className="eyebrow">ZERO-KNOCKOUT (CLUTTER PICK)</span>
                        <code className="mono">
                          {causalEff.pick_outcome} · Δlift {causalEff.delta_lift >= 0 ? "+" : ""}
                          {causalEff.delta_lift.toFixed(2)}
                        </code>
                      </div>
                    )}
                  </section>
                )}

                {/* Causal Ablation Controls (fusion, hidden_1, hidden_2) */}
                {isIntervenable && (
                  <section className="callout-box">
                    <div className="sec-head">
                      <h4>
                        <GlossaryTerm id="ablation">Causal Intervention</GlossaryTerm>
                      </h4>
                      <code className="mono">
                        {currentIntervention === null
                          ? "Natural"
                          : currentIntervention === 0
                            ? "Silenced (0.0)"
                            : `Clamped (${currentIntervention.toFixed(1)})`}
                      </code>
                    </div>
                    <p className="caption">
                      Override this {selectedNeuron.layer === "fusion" ? "fusion channel" : "neuron"}&apos;s output via <code>InterventionGate</code> and re-run the closed-loop rollout to test causality directly.
                    </p>
                    <div className="ablate-row">
                      <button
                        type="button"
                        className={currentIntervention === null ? "active" : ""}
                        onClick={() =>
                          onSetIntervention(
                            selectedNeuron.layer as GatedLayer,
                            selectedNeuron.index,
                            null
                          )
                        }
                      >
                        <RotateCcw size={12} /> Natural
                      </button>
                      <button
                        type="button"
                        className={currentIntervention === 0 ? "active danger" : "danger"}
                        onClick={() =>
                          onSetIntervention(
                            selectedNeuron.layer as GatedLayer,
                            selectedNeuron.index,
                            0.0
                          )
                        }
                      >
                        <Ban size={12} /> Silence (0.0)
                      </button>
                      <button
                        type="button"
                        className={
                          currentIntervention !== null && currentIntervention > 0
                            ? "active boost"
                            : "boost"
                        }
                        onClick={() =>
                          onSetIntervention(
                            selectedNeuron.layer as GatedLayer,
                            selectedNeuron.index,
                            selectedNeuron.layer === "fusion" ? 1.0 : 2.5
                          )
                        }
                      >
                        <Flame size={12} /> Boost ({selectedNeuron.layer === "fusion" ? "1.0" : "2.5"})
                      </button>
                    </div>
                  </section>
                )}

                {/* Firing Trajectory Sparkline */}
                {neuronSeries && (
                  <section>
                    <h4>Activation Across Sequence (Steps 1–{neuronSeries.length})</h4>
                    <div className="spark-frame">
                      {neuronSeries.map((v, t) => {
                        const hPct = Math.max(4, (Math.abs(v) / seriesMax) * 100);
                        return (
                          <button
                            type="button"
                            key={t}
                            className={`spark-bar ${t === stepIndex ? "current" : ""}`}
                            onClick={() => onSelectStep(t)}
                            title={`Step ${t + 1} (${episode.steps[t].phase}): ${v.toFixed(3)}`}
                          >
                            <span className="spark-col-track">
                              <i
                                style={{
                                  height: `${hPct}%`,
                                  background: v < 0 ? "#B8333D" : undefined,
                                }}
                              />
                            </span>
                            <small>{t + 1}</small>
                          </button>
                        );
                      })}
                    </div>
                  </section>
                )}

                {/* Exact Equation & Weighted Terms */}
                <section>
                  <h4>Exact Forward Computation (Step {stepIndex + 1})</h4>
                  {neuronLoading || !neuronDetail ? (
                    <p className="caption">Computing exact weights from {runtimeName}…</p>
                  ) : (
                    <>
                      <div className="equation-box">
                        <div>
                          <span className="eyebrow">
                            {neuronDetail.layer === "fusion" && neuronDetail.contributions.length === 0
                              ? "RAW CHANNEL VALUE"
                              : "PRE-ACTIVATION z = Σ(wᵢ·xᵢ) + b"}
                          </span>
                          <code className="eq-val">
                            {neuronDetail.pre_activation.toFixed(3)}{" "}
                            {neuronDetail.contributions.length > 0 && (
                              <small>
                                (b = {neuronDetail.bias >= 0 ? "+" : ""}
                                {neuronDetail.bias.toFixed(3)})
                              </small>
                            )}
                          </code>
                        </div>
                        <div>
                          <span className="eyebrow">OUTPUT {neuronDetail.activation_fn}(z)</span>
                          <code
                            className={`eq-val ${
                              neuronDetail.activation > 0 && !neuronDetail.intervened ? "pos" : "neg"
                            }`}
                          >
                            {neuronDetail.activation.toFixed(3)}{" "}
                            <small>
                              {neuronDetail.intervened
                                ? "CLAMPED"
                                : neuronDetail.activation_fn === "LeakyReLU"
                                  ? neuronDetail.activation > 0
                                    ? "ACTIVE"
                                    : "SUPPRESSED (0.01×)"
                                  : ""}
                            </small>
                          </code>
                        </div>
                      </div>

                      {neuronDetail.contributions.length > 0 ? (
                        <div className="terms-table">
                          {neuronDetail.contributions.slice(0, 10).map((c) => {
                            const maxC = Math.max(
                              0.001,
                              ...neuronDetail.contributions.map((t) => Math.abs(t.contribution))
                            );
                            const pct = Math.min(100, (Math.abs(c.contribution) / maxC) * 100);
                            return (
                              <div className="term-row" key={c.index}>
                                <span className="term-name" title={c.label}>
                                  {c.label}
                                </span>
                                <code className="term-mul">
                                  {c.input.toFixed(2)}×{c.weight.toFixed(2)}
                                </code>
                                <div className="term-bar">
                                  <i
                                    style={{
                                      width: `${pct}%`,
                                      background: c.contribution >= 0 ? "#1A6B5C" : "#B8333D",
                                    }}
                                  />
                                </div>
                                <code className="term-val">
                                  {c.contribution >= 0 ? "+" : ""}
                                  {c.contribution.toFixed(2)}
                                </code>
                              </div>
                            );
                          })}
                        </div>
                      ) : (
                        <p className="caption">
                          Direct multimodal fusion channel feeding <code>policy_hidden_1</code> via <code>fusion_gate</code>.
                        </p>
                      )}
                    </>
                  )}
                </section>
              </div>
            ) : (
              <div className="inspector-stack">
                <section>
                  <h4>Phase Distribution (Step {stepIndex + 1})</h4>
                  <div className="prob-list">
                    {episode.phase_names.map((label, i) => {
                      const p = step.phase_probabilities[i] ?? 0;
                      const logit = step.phase_logits[i] ?? 0;
                      return (
                        <div key={label} className="prob-row">
                          <div className="prob-head">
                            <span>{label}</span>
                            <code>
                              {(p * 100).toFixed(1)}% · z={logit.toFixed(2)}
                            </code>
                          </div>
                          <div className="prob-track">
                            <i style={{ width: `${p * 100}%` }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </section>

                <section>
                  <h4>
                    <GlossaryTerm id="proprioception">Embodied State</GlossaryTerm> &amp; Runtime
                  </h4>
                  <div className="kv-grid">
                    <div>
                      <span>ARM X</span>
                      <code>{step.arm.x.toFixed(3)}</code>
                    </div>
                    <div>
                      <span>ARM Y</span>
                      <code>{step.arm.y.toFixed(3)}</code>
                    </div>
                    <div>
                      <span>ARM Z</span>
                      <code>{step.arm.z.toFixed(3)}</code>
                    </div>
                    <div>
                      <span>GRIPPER</span>
                      <code>{step.arm.gripper.toFixed(3)}</code>
                    </div>
                    <div>
                      <span>HOLDING</span>
                      <code>{step.arm.holding_id ?? "NONE"}</code>
                    </div>
                    <div>
                      <span>CONTACT / DONE</span>
                      <code>
                        {step.arm.holding_id
                          ? "GRASPED"
                          : step.arm.push_complete
                            ? "PUSHED"
                            : "NO"}
                      </code>
                    </div>
                    <div>
                      <span>ENGINE</span>
                      <code>{runtimeName}</code>
                    </div>
                    <div>
                      <span>STEP / TOTAL</span>
                      <code>
                        {step.elapsed_ms.toFixed(1)} / {episode.total_elapsed_ms.toFixed(0)} ms
                      </code>
                    </div>
                  </div>
                </section>

                <section>
                  <h4>Closed-Loop Command Log</h4>
                  <ol className="cmd-log">
                    {episode.steps.map((s, idx) => (
                      <li
                        key={s.step}
                        className={idx === stepIndex ? "active" : ""}
                        onClick={() => onSelectStep(idx)}
                      >
                        <span>t{idx + 1}</span>
                        <code>{s.command}</code>
                      </li>
                    ))}
                  </ol>
                </section>
              </div>
            )}
          </div>
        )}
      </aside>
    </div>
  );
}
