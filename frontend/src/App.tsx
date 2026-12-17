import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Panel, PanelGroup, PanelResizeHandle } from "react-resizable-panels";
import {
  Ban,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  FlaskConical,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  X,
} from "lucide-react";
import RobotStudio3D from "./components/RobotStudio3D";
import AttributionCircuit from "./components/AttributionCircuit";
import SequenceWorkbench from "./components/SequenceWorkbench";
import DetailDrawer from "./components/DetailDrawer";
import LearnStudio from "./components/LearnStudio";
import type { ChapterId, LabPreset, SceneKey } from "./data/curriculum";
import {
  inspectNeuronInBrowser,
  loadSeqVlaBundle,
  runEpisodeInBrowser,
} from "./engine/seqVlaBrowser";
import type {
  AttentionSource,
  DetailTab,
  EpisodeResponse,
  NeuronDetail,
  NeuronLayer,
  PhaseName,
  SceneObject,
  SelectedNeuron,
  TraceTarget,
} from "./types";

type ViewMode = "learn" | "lab";

const SCENES: Record<SceneKey, { label: string; prompt: string; objects: SceneObject[] }> = {
  single_cup: {
    label: "Single Cup",
    prompt: "Pick up the red cup",
    objects: [{ id: "cup-red", color: "red", shape: "cup", x: 0.34, y: 0.48, scale: 0.145 }],
  },
  cluttered: {
    label: "Cluttered Desk",
    prompt: "Pick up the red cup",
    objects: [
      { id: "cup-red", color: "red", shape: "cup", x: 0.27, y: 0.50, scale: 0.145 },
      { id: "blk-red", color: "red", shape: "block", x: 0.73, y: 0.44, scale: 0.145 },
      { id: "blk-blue", color: "blue", shape: "block", x: 0.52, y: 0.68, scale: 0.14 },
    ],
  },
  cup_vs_bowl: {
    label: "Cup & Bowl",
    prompt: "Pick up the blue cup",
    objects: [
      { id: "cup-blue", color: "blue", shape: "cup", x: 0.70, y: 0.48, scale: 0.145 },
      { id: "bowl-green", color: "green", shape: "bowl", x: 0.30, y: 0.54, scale: 0.145 },
    ],
  },
};

const QUICK_PROMPTS = [
  "Pick up the red cup",
  "Pick up the cup on the table",
  "Pick up the red block",
  "Push the blue block",
  "Pick up the green bowl",
];

const PHASE_SHORT: Record<PhaseName, string> = {
  HOLD: "HOLD",
  NAVIGATE: "NAV",
  DESCEND: "DESC",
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

function initialViewMode(): ViewMode {
  if (typeof window !== "undefined" && window.location.hash === "#lab") {
    return "lab";
  }
  return "learn";
}

export default function App() {
  const [viewMode, setViewMode] = useState<ViewMode>(initialViewMode);
  const [activeChapter, setActiveChapter] = useState<ChapterId>("vlm");
  const [activeExperiment, setActiveExperiment] = useState<LabPreset | null>(null);

  const [scene, setScene] = useState<SceneKey>("cluttered");
  const [baseObjects, setBaseObjects] = useState<SceneObject[]>(SCENES.cluttered.objects);
  const [prompt, setPrompt] = useState(SCENES.cluttered.prompt);

  const [episode, setEpisode] = useState<EpisodeResponse | null>(null);
  const [stepIndex, setStepIndex] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speedMs, setSpeedMs] = useState(760);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const [interventions, setInterventions] = useState<Record<string, number>>({});
  const [attentionSource, setAttentionSource] = useState<AttentionSource>({ kind: "combined" });
  const [tracedTarget, setTracedTarget] = useState<TraceTarget>(null);
  const [autoTrace, setAutoTrace] = useState(true);

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<DetailTab>("neuron");
  const [selectedNeuron, setSelectedNeuron] = useState<SelectedNeuron>({ layer: "hidden_2", index: 6 });
  const [neuronDetail, setNeuronDetail] = useState<NeuronDetail | null>(null);
  const [neuronLoading, setNeuronLoading] = useState(false);

  const episodeReqRef = useRef(0);
  const neuronReqRef = useRef(0);
  const hasBootedLabRef = useRef(false);

  const runEpisode = useCallback(
    async (
      nextPrompt: string,
      nextObjects: SceneObject[],
      nextInterventions: Record<string, number>,
      autoPlay = true
    ) => {
      const reqId = ++episodeReqRef.current;
      hasBootedLabRef.current = true;
      setBusy(true);
      setError("");
      const cleanPrompt = nextPrompt.trim() || "wait";
      const serializedObjs = nextObjects.map((o) => ({
        id: o.id,
        color: o.color,
        shape: o.shape,
        x: o.x,
        y: o.y,
        scale: o.scale,
      }));

      try {
        let data: EpisodeResponse | null = null;
        if (import.meta.env.DEV) {
          try {
            const res = await fetch("/api/episode", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                prompt: cleanPrompt,
                objects: serializedObjs,
                interventions: nextInterventions,
              }),
            });
            if (res.ok) {
              data = (await res.json()) as EpisodeResponse;
            }
          } catch {
            // Local FastAPI unavailable; fall through to in-browser SeqVLA engine
          }
        }

        if (!data) {
          const bundle = await loadSeqVlaBundle();
          data = runEpisodeInBrowser(bundle, cleanPrompt, serializedObjs, nextInterventions);
        }

        if (reqId !== episodeReqRef.current) return;
        setEpisode(data);
        setStepIndex(0);
        setPlaying(autoPlay);
      } catch (e) {
        if (reqId === episodeReqRef.current) {
          setError(e instanceof Error ? e.message : "Failed to run closed-loop VLM episode");
        }
      } finally {
        if (reqId === episodeReqRef.current) setBusy(false);
      }
    },
    []
  );

  // Sync URL hash lightly for deep-linking (#learn / #lab)
  useEffect(() => {
    const desired = viewMode === "lab" ? "#lab" : "#learn";
    if (window.location.hash !== desired) {
      window.history.replaceState(null, "", desired);
    }
  }, [viewMode]);

  // Lazily boot the first episode only when entering Live Lab
  useEffect(() => {
    if (viewMode === "lab" && !hasBootedLabRef.current) {
      void runEpisode(prompt, baseObjects, interventions, true);
    }
  }, [viewMode, prompt, baseObjects, interventions, runEpisode]);

  useEffect(() => {
    if (viewMode !== "lab" || !playing || !episode || episode.steps.length <= 1) return;
    if (stepIndex >= episode.steps.length - 1) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => {
      setStepIndex((i) => Math.min(episode.steps.length - 1, i + 1));
    }, speedMs);
    return () => clearTimeout(timer);
  }, [viewMode, playing, episode, stepIndex, speedMs]);

  const fetchNeuronDetail = useCallback(
    async (
      episodeId: number,
      device: string,
      stepIdx: number,
      layer: NeuronLayer,
      index: number
    ) => {
      const reqId = ++neuronReqRef.current;
      setNeuronLoading(true);
      try {
        if (device === "browser-ts") {
          const bundle = await loadSeqVlaBundle();
          const detail = inspectNeuronInBrowser(bundle, episodeId, stepIdx, layer, index);
          if (detail && reqId === neuronReqRef.current) {
            setNeuronDetail(detail);
          }
          return;
        }
        const res = await fetch(`/api/episode/${episodeId}/step/${stepIdx}/neuron/${layer}/${index}`);
        if (res.ok && reqId === neuronReqRef.current) {
          setNeuronDetail((await res.json()) as NeuronDetail);
        }
      } finally {
        if (reqId === neuronReqRef.current) setNeuronLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    if (viewMode === "lab" && drawerOpen && drawerTab === "neuron" && episode) {
      void fetchNeuronDetail(
        episode.episode_id,
        episode.device,
        stepIndex,
        selectedNeuron.layer,
        selectedNeuron.index
      );
    }
  }, [
    viewMode,
    drawerOpen,
    drawerTab,
    episode?.episode_id,
    episode?.device,
    stepIndex,
    selectedNeuron,
    fetchNeuronDetail,
  ]);

  const currentStep = episode?.steps[stepIndex] ?? null;

  const armTrail3D = useMemo(() => {
    if (!episode) return [];
    return episode.steps
      .slice(0, stepIndex + 1)
      .map((s): [number, number, number] => [s.arm.x, s.arm.y, s.arm.z]);
  }, [episode, stepIndex]);

  function handleSelectNeuron(layer: NeuronLayer, index: number) {
    setSelectedNeuron({ layer, index });
    setDrawerTab("neuron");
    setDrawerOpen(true);
  }

  function switchScene(key: SceneKey) {
    const next = SCENES[key];
    setScene(key);
    setBaseObjects(next.objects);
    setPrompt(next.prompt);
    setInterventions({});
    setAttentionSource({ kind: "combined" });
    setTracedTarget(null);
    setActiveExperiment(null);
    void runEpisode(next.prompt, next.objects, {}, true);
  }

  function handleLaunchPreset(preset: LabPreset) {
    const sc = SCENES[preset.scene];
    const nextInt = preset.interventions ?? {};
    setScene(preset.scene);
    setBaseObjects(sc.objects);
    setPrompt(preset.prompt);
    setInterventions(nextInt);
    setAttentionSource(preset.attentionSource ?? { kind: "combined" });
    setTracedTarget(null);
    setDrawerOpen(false);
    if (preset.inspectNeuron) {
      setSelectedNeuron(preset.inspectNeuron);
    }
    setActiveExperiment(preset);
    setViewMode("lab");
    window.scrollTo({ top: 0, behavior: "smooth" });
    void runEpisode(preset.prompt, sc.objects, nextInt, true);
  }

  function handleRunSubmit(e: React.FormEvent) {
    e.preventDefault();
    setAttentionSource({ kind: "combined" });
    void runEpisode(prompt, baseObjects, interventions, true);
  }

  function handleRepositionObjects(nextObjs: SceneObject[]) {
    setBaseObjects(nextObjs);
    void runEpisode(prompt, nextObjs, interventions, true);
  }

  function handleSetIntervention(layer: "hidden_1" | "hidden_2", index: number, value: number | null) {
    const key = `${layer}:${index}`;
    const next = { ...interventions };
    if (value === null) delete next[key];
    else next[key] = value;
    setInterventions(next);
    void runEpisode(prompt, baseObjects, next, true);
  }

  function handleToggleAblate(layer: "hidden_1" | "hidden_2", index: number) {
    const key = `${layer}:${index}`;
    handleSetIntervention(layer, index, key in interventions ? null : 0.0);
  }

  function handleClearInterventions() {
    setInterventions({});
    void runEpisode(prompt, baseObjects, {}, true);
  }

  const stepCount = episode?.steps.length ?? 0;
  const ablatedEntries = Object.entries(interventions);

  return (
    <div className="studio-shell">
      {/* Editorial Research Masthead */}
      <header className="masthead">
        <div className="masthead-left">
          <div className="masthead-brand">
            <h1>Neural Observatory</h1>
            <span className="masthead-tag">VLM · VLA Robotics Studio</span>
          </div>

          <div className="seg-group mode-switch" role="tablist" aria-label="Workspace mode">
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "learn"}
              className={viewMode === "learn" ? "active" : ""}
              onClick={() => setViewMode("learn")}
            >
              <BookOpen size={12} /> Field Guide
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "lab"}
              className={viewMode === "lab" ? "active" : ""}
              onClick={() => setViewMode("lab")}
            >
              <FlaskConical size={12} /> Live Lab
            </button>
          </div>
        </div>

        {viewMode === "lab" ? (
          <>
            <form className="prompt-bar" onSubmit={handleRunSubmit}>
              <span className="prompt-prefix">TASK</span>
              <input
                type="text"
                list="prompt-presets"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Pick up the red cup…"
                aria-label="Robotic task instruction"
              />
              <datalist id="prompt-presets">
                {QUICK_PROMPTS.map((q) => (
                  <option key={q} value={q} />
                ))}
              </datalist>
              <button type="submit" className="btn-primary" disabled={busy}>
                {busy ? "Running…" : "Run"}
              </button>
            </form>

            <div className="masthead-right">
              <div className="seg-group" role="group" aria-label="Workspace preset">
                {(Object.keys(SCENES) as SceneKey[]).map((key) => (
                  <button
                    type="button"
                    key={key}
                    className={scene === key ? "active" : ""}
                    onClick={() => switchScene(key)}
                  >
                    {SCENES[key].label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                className="tool-btn"
                onClick={() => {
                  setDrawerTab("neuron");
                  setDrawerOpen(true);
                }}
              >
                <SlidersHorizontal size={13} /> Inspector
              </button>
            </div>
          </>
        ) : (
          <div className="masthead-right">
            <span className="masthead-note">Peer-reviewed notes · Interactive SeqVLA simulator</span>
            <button
              type="button"
              className="play-ctrl"
              onClick={() => setViewMode("lab")}
            >
              <FlaskConical size={12} /> Launch 3D Lab
            </button>
          </div>
        )}
      </header>

      {viewMode === "learn" ? (
        <LearnStudio
          activeChapter={activeChapter}
          onSelectChapter={setActiveChapter}
          onLaunchPreset={handleLaunchPreset}
          onOpenLab={() => setViewMode("lab")}
        />
      ) : (
        <>
          {/* Optional 1-line Guided Experiment Context Banner */}
          {activeExperiment && (
            <div className="exp-context-strip">
              <div className="exp-context-copy">
                <span className="bp-badge">{activeExperiment.tag}</span>
                <span>
                  <strong>{activeExperiment.title}:</strong> {activeExperiment.watchFor}
                </span>
              </div>
              <div className="exp-context-actions">
                <button
                  type="button"
                  className="inline-link"
                  onClick={() => setViewMode("learn")}
                >
                  ← Field Guide
                </button>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setActiveExperiment(null)}
                  title="Dismiss experiment note"
                >
                  <X size={13} />
                </button>
              </div>
            </div>
          )}

          {error && (
            <div className="error-strip">
              {error}. Confirm FastAPI backend is running on port 8000 (<code>uvicorn app.main:app --reload --port 8000</code>).
            </div>
          )}

          {/* Precision Sequence Transport Bar */}
          <section className="transport-strip" aria-label="Episode playback scrubber">
            <div className="transport-left">
              <button
                type="button"
                className="play-ctrl"
                onClick={() => {
                  if (!episode) return;
                  if (stepIndex >= stepCount - 1) {
                    setStepIndex(0);
                    setPlaying(true);
                  } else {
                    setPlaying((p) => !p);
                  }
                }}
                disabled={!episode}
              >
                {playing ? <Pause size={13} /> : <Play size={13} fill="currentColor" />}
                {playing ? "Pause" : stepIndex >= stepCount - 1 ? "Replay" : "Play"}
              </button>

              <button
                type="button"
                className="icon-btn"
                onClick={() => {
                  setPlaying(false);
                  setStepIndex((i) => Math.max(0, i - 1));
                }}
                disabled={!episode || stepIndex <= 0}
                title="Previous timestep"
              >
                <ChevronLeft size={14} />
              </button>
              <button
                type="button"
                className="icon-btn"
                onClick={() => {
                  setPlaying(false);
                  setStepIndex((i) => Math.min(stepCount - 1, i + 1));
                }}
                disabled={!episode || stepIndex >= stepCount - 1}
                title="Next timestep"
              >
                <ChevronRight size={14} />
              </button>
              <button
                type="button"
                className="icon-btn"
                onClick={() => {
                  setStepIndex(0);
                  setPlaying(true);
                }}
                disabled={!episode}
                title="Restart"
              >
                <RotateCcw size={12} />
              </button>

              <div className="seg-group compact">
                {[
                  { label: "0.5×", ms: 1350 },
                  { label: "1×", ms: 760 },
                  { label: "2×", ms: 340 },
                ].map((sp) => (
                  <button
                    type="button"
                    key={sp.label}
                    className={speedMs === sp.ms ? "active" : ""}
                    onClick={() => setSpeedMs(sp.ms)}
                  >
                    {sp.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Hairline Architectural Stepper */}
            <div className="step-ruler">
              {(episode?.steps ?? []).map((s, idx) => {
                const ink = PHASE_INK[s.phase];
                const isCurr = idx === stepIndex;
                return (
                  <button
                    type="button"
                    key={s.step}
                    className={`ruler-tick ${isCurr ? "current" : idx < stepIndex ? "past" : ""}`}
                    style={{
                      borderBottomColor: isCurr ? ink : idx < stepIndex ? `${ink}88` : "transparent",
                    }}
                    onClick={() => {
                      setPlaying(false);
                      setStepIndex(idx);
                    }}
                  >
                    <span>{String(idx + 1).padStart(2, "0")}</span>
                    <b style={{ color: isCurr ? ink : undefined }}>{PHASE_SHORT[s.phase]}</b>
                  </button>
                );
              })}
            </div>

            {episode && (
              <div className={`outcome-stamp outcome-${episode.outcome.toLowerCase()}`}>
                {episode.outcome === "PICKED"
                  ? `PICKED · ${stepCount} STEPS`
                  : episode.outcome === "PUSHED"
                  ? `PUSHED · ${stepCount} STEPS`
                  : episode.outcome === "HELD"
                  ? "SAFE HOLD"
                  : "INCOMPLETE"}
              </div>
            )}
          </section>

          {/* Active Causal Intervention Notice */}
          {ablatedEntries.length > 0 && episode && (
            <div className="intervention-strip">
              <Ban size={13} />
              <span>Active intervention:</span>
              {ablatedEntries.map(([key, val]) => {
                const [ly, idxStr] = key.split(":");
                const idx = Number(idxStr);
                const role =
                  ly === "hidden_1"
                    ? episode.neuron_labels.hidden_1[idx]
                    : episode.neuron_labels.hidden_2[idx];
                const code = ly === "hidden_1" ? `H1-${idx + 1}` : `H2-${idx + 1}`;
                return (
                  <button
                    type="button"
                    key={key}
                    className="int-pill"
                    onClick={() => handleSetIntervention(ly as "hidden_1" | "hidden_2", idx, null)}
                    title="Remove intervention"
                  >
                    {code} ({role}) = {val.toFixed(1)} ×
                  </button>
                );
              })}
              <button type="button" className="inline-link" onClick={handleClearInterventions}>
                Restore natural weights
              </button>
            </div>
          )}

          {/* Main Resizable Split-Pane Workbench */}
          <div className="studio-main">
            <PanelGroup direction="horizontal" className="split-row">
              <Panel defaultSize={45} minSize={32} className="studio-pane">
                <RobotStudio3D
                  baseObjects={baseObjects}
                  step={currentStep}
                  armTrail3D={armTrail3D}
                  attentionSource={attentionSource}
                  onAttentionSourceChange={setAttentionSource}
                  onRepositionObjects={handleRepositionObjects}
                />
              </Panel>

              <PanelResizeHandle className="resize-handle" title="Drag to resize panels" />

              <Panel defaultSize={55} minSize={36} className="studio-pane">
                <AttributionCircuit
                  episode={episode}
                  step={currentStep}
                  selectedNeuron={drawerOpen && drawerTab === "neuron" ? selectedNeuron : null}
                  onSelectNeuron={handleSelectNeuron}
                  tracedTarget={tracedTarget}
                  onTraceTarget={setTracedTarget}
                  autoTrace={autoTrace}
                  onToggleAutoTrace={() => setAutoTrace((a) => !a)}
                  interventions={interventions}
                  onSelectWordAttention={setAttentionSource}
                />
              </Panel>
            </PanelGroup>

            {/* Full-Width Bottom Sequence Recording & Telemetry Workbench */}
            <section className="studio-pane workbench-pane">
              <SequenceWorkbench
                episode={episode}
                step={currentStep}
                stepIndex={stepIndex}
                onSelectStep={(idx) => {
                  setPlaying(false);
                  setStepIndex(idx);
                }}
                selectedNeuron={drawerOpen && drawerTab === "neuron" ? selectedNeuron : null}
                onSelectNeuron={handleSelectNeuron}
                interventions={interventions}
                onToggleAblate={handleToggleAblate}
                onClearInterventions={handleClearInterventions}
              />
            </section>
          </div>

          <DetailDrawer
            open={drawerOpen}
            tab={drawerTab}
            onTabChange={setDrawerTab}
            onClose={() => setDrawerOpen(false)}
            episode={episode}
            step={currentStep}
            stepIndex={stepIndex}
            onSelectStep={(idx) => {
              setPlaying(false);
              setStepIndex(idx);
            }}
            selectedNeuron={selectedNeuron}
            onSelectNeuron={handleSelectNeuron}
            neuronDetail={neuronDetail}
            neuronLoading={neuronLoading}
            interventions={interventions}
            onSetIntervention={handleSetIntervention}
          />
        </>
      )}
    </div>
  );
}
