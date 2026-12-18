import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Panel, PanelGroup, PanelResizeHandle } from "react-resizable-panels";
import {
  Ban,
  BookOpen,
  Check,
  ChevronLeft,
  ChevronRight,
  Compass,
  FlaskConical,
  Link2,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  X,
} from "lucide-react";
import AttributionCircuit from "./components/AttributionCircuit";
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
  PerturbationSpec,
  PhaseName,
  SceneObject,
  SelectedNeuron,
  TraceTarget,
} from "./types";

// Lazy-load heavy WebGL (Three.js ~1 MB) and Canvas charting (ECharts ~565 KB) chunks
// so the default Field Guide landing page never downloads or parses them until entering Live Lab!
const RobotStudio3D = React.lazy(() => import("./components/RobotStudio3D"));
const SequenceWorkbench = React.lazy(() => import("./components/SequenceWorkbench"));

type ViewMode = "learn" | "lab";
type LabDepth = "guided" | "explore";
type GatedLayer = "fusion" | "hidden_1" | "hidden_2";

const API_BASE: string | null =
  import.meta.env.VITE_API_BASE !== undefined
    ? String(import.meta.env.VITE_API_BASE)
    : import.meta.env.DEV
      ? ""
      : null;

const GUIDED_BEATS = [
  {
    id: 0,
    tag: "BEAT 1 OF 4 · PERCEPTION",
    title: "See how words & heads intersect over the cluttered desk",
    body: "There are two red objects (cup & block). Toggle word pills or H1 (Color) vs H2 (Shape) under Panel 01 to inspect the actual 32×32 Model-Eye input and causal cross-attention.",
    focusPane: "left" as const,
  },
  {
    id: 1,
    tag: "BEAT 2 OF 4 · CIRCUIT",
    title: "Trace which units drive the current phase",
    body: "In Panel 02, solid teal and crimson Bézier curves encode exact linear wᵢ·xᵢ attributions (Tokens→Lang and Fusion→Heads) with sign-propagated backward tracing.",
    focusPane: "right" as const,
  },
  {
    id: 2,
    tag: "BEAT 3 OF 4 · CLOSED LOOP",
    title: "Watch closed-loop proprioception & vision step by step",
    body: "Step through NAVIGATE → DESCEND → GRASP → LIFT. Notice in the 32×32 Model-Eye inset when pixels stay static (proprioception-driven) vs. shift upon grasp/motion.",
    focusPane: "left" as const,
  },
  {
    id: 3,
    tag: "BEAT 4 OF 4 · CAUSAL KNOCKOUT",
    title: "Silence a channel and compare against the 3D ghost baseline",
    body: "Click a Failure-Mode preset below (starting with F-25 Tactile Blindness, which reaches and grasps the cup then stalls before lifting) or silence any unit in the Knockout Rail.",
    focusPane: "bottom" as const,
  },
];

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
      { id: "cup-red", color: "red", shape: "cup", x: 0.27, y: 0.5, scale: 0.145 },
      { id: "blk-red", color: "red", shape: "block", x: 0.73, y: 0.44, scale: 0.145 },
      { id: "blk-blue", color: "blue", shape: "block", x: 0.52, y: 0.68, scale: 0.14 },
    ],
  },
  cup_vs_bowl: {
    label: "Cup & Bowl",
    prompt: "Pick up the blue cup",
    objects: [
      { id: "cup-blue", color: "blue", shape: "cup", x: 0.7, y: 0.48, scale: 0.145 },
      { id: "bowl-green", color: "green", shape: "bowl", x: 0.3, y: 0.54, scale: 0.145 },
    ],
  },
};

const QUICK_PROMPTS = [
  "Pick up the red cup",
  "Pick up the cup on the table",
  "Pick up the red block",
  "Push the blue block",
  "Pick up the green bowl",
  "Pick up the purple triangle",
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

type ParsedPermalink = {
  viewMode: ViewMode;
  scene: SceneKey;
  prompt: string;
  interventions: Record<string, number>;
  perturbations: PerturbationSpec[];
  openLoop: boolean;
  step: number;
  inspect: SelectedNeuron | null;
};

function parseInitialHash(): ParsedPermalink {
  const defaults: ParsedPermalink = {
    viewMode: "learn",
    scene: "cluttered",
    prompt: SCENES.cluttered.prompt,
    interventions: {},
    perturbations: [],
    openLoop: false,
    step: 0,
    inspect: null,
  };
  if (typeof window === "undefined") return defaults;
  const raw = window.location.hash || "";
  if (!raw.startsWith("#lab")) return defaults;

  defaults.viewMode = "lab";
  const qIdx = raw.indexOf("?");
  if (qIdx === -1) return defaults;
  const params = new URLSearchParams(raw.slice(qIdx + 1));

  const sc = params.get("scene");
  if (sc && sc in SCENES) {
    defaults.scene = sc as SceneKey;
    defaults.prompt = SCENES[sc as SceneKey].prompt;
  }
  const pr = params.get("prompt");
  if (pr && pr.trim()) defaults.prompt = pr.trim();

  const intStr = params.get("int");
  if (intStr) {
    for (const part of intStr.split(",")) {
      const [k, v] = part.split("=");
      if (k && /^(fusion|hidden_1|hidden_2):[0-9]+$/.test(k) && v !== undefined) {
        const fv = Number(v);
        if (Number.isFinite(fv)) defaults.interventions[k] = fv;
      }
    }
  }

  const pertStr = params.get("perturb");
  if (pertStr) {
    const [st, objId, px, py] = pertStr.split(":");
    const stepN = Number(st);
    const nx = Number(px);
    const ny = Number(py);
    if (objId && Number.isInteger(stepN) && Number.isFinite(nx) && Number.isFinite(ny)) {
      defaults.perturbations = [{ step: stepN, object_id: objId, x: nx, y: ny }];
    }
  }

  if (params.get("openloop") === "1") defaults.openLoop = true;

  const stParam = Number(params.get("step"));
  if (Number.isInteger(stParam) && stParam >= 0) defaults.step = stParam;

  const insp = params.get("inspect");
  if (insp && /^(fusion|hidden_1|hidden_2|phase_head|motor_head):[0-9]+$/.test(insp)) {
    const [ly, idxS] = insp.split(":");
    defaults.inspect = { layer: ly as NeuronLayer, index: Number(idxS) };
  }

  return defaults;
}

export default function App() {
  const initial = useMemo(parseInitialHash, []);

  const [viewMode, setViewMode] = useState<ViewMode>(initial.viewMode);
  const [activeChapter, setActiveChapter] = useState<ChapterId>("vlm");
  const [activeExperiment, setActiveExperiment] = useState<LabPreset | null>(null);

  const [scene, setScene] = useState<SceneKey>(initial.scene);
  const [baseObjects, setBaseObjects] = useState<SceneObject[]>(SCENES[initial.scene].objects);
  const [prompt, setPrompt] = useState(initial.prompt);
  const [perturbations, setPerturbations] = useState<PerturbationSpec[]>(initial.perturbations);
  const [openLoopFrozenVision, setOpenLoopFrozenVision] = useState(initial.openLoop);

  const [episode, setEpisode] = useState<EpisodeResponse | null>(null);
  const [baselineEpisode, setBaselineEpisode] = useState<EpisodeResponse | null>(null);
  const [labDepth, setLabDepth] = useState<LabDepth>(
    Object.keys(initial.interventions).length > 0 || initial.perturbations.length > 0
      ? "explore"
      : "guided"
  );
  const [guidedBeat, setGuidedBeat] = useState(0);
  const [stepIndex, setStepIndex] = useState(initial.step);
  const [playing, setPlaying] = useState(initial.step === 0);
  const [speedMs, setSpeedMs] = useState(760);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [copiedLink, setCopiedLink] = useState(false);

  const [interventions, setInterventions] = useState<Record<string, number>>(initial.interventions);
  const [attentionSource, setAttentionSource] = useState<AttentionSource>({ kind: "combined" });
  const [tracedTarget, setTracedTarget] = useState<TraceTarget>(null);
  const [autoTrace, setAutoTrace] = useState(true);

  const [drawerOpen, setDrawerOpen] = useState(Boolean(initial.inspect));
  const [drawerTab, setDrawerTab] = useState<DetailTab>("neuron");
  const [selectedNeuron, setSelectedNeuron] = useState<SelectedNeuron>(
    initial.inspect ?? { layer: "fusion", index: 24 }
  );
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
      autoPlay = true,
      nextPerturbations: PerturbationSpec[] = [],
      nextOpenLoop = false,
      initialStep = 0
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
      const maxSteps = nextPerturbations.length > 0 ? 22 : 18;

      const executeSingle = async (
        useApi: boolean,
        ints: Record<string, number>,
        openLoopFlag: boolean
      ): Promise<{ data: EpisodeResponse; usedApi: boolean }> => {
        if (useApi && API_BASE !== null) {
          try {
            const res = await fetch(`${API_BASE}/api/episode`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                prompt: cleanPrompt,
                objects: serializedObjs,
                interventions: ints,
                max_steps: maxSteps,
                perturbations: nextPerturbations.length > 0 ? nextPerturbations : undefined,
                open_loop_frozen_vision: openLoopFlag,
              }),
            });
            if (res.ok) {
              return { data: (await res.json()) as EpisodeResponse, usedApi: true };
            }
          } catch {
            // Fall through to in-browser SeqVLA engine
          }
        }
        const bundle = await loadSeqVlaBundle();
        return {
          data: runEpisodeInBrowser(bundle, cleanPrompt, serializedObjs, ints, maxSteps, {
            perturbations: nextPerturbations,
            openLoopFrozenVision: openLoopFlag,
          }),
          usedApi: false,
        };
      };

      try {
        const primary = await executeSingle(true, nextInterventions, nextOpenLoop);
        if (reqId !== episodeReqRef.current) return;
        setEpisode(primary.data);

        const hasInts = Object.keys(nextInterventions).length > 0;
        if (!hasInts && nextPerturbations.length === 0) {
          setBaselineEpisode(primary.data);
        } else {
          // Fetch counterfactual baseline using the EXACT SAME runtime engine (no DEV mixed-engine drift!)
          void (async () => {
            try {
              // If perturbing without ablation, show the frozen-vision open-loop missed path as the ghost!
              const ghostOpenLoop = !hasInts && nextPerturbations.length > 0 ? !nextOpenLoop : false;
              const base = await executeSingle(primary.usedApi, {}, ghostOpenLoop);
              if (reqId === episodeReqRef.current) {
                setBaselineEpisode(base.data);
              }
            } catch {
              // ignore optional ghost baseline failure
            }
          })();
        }

        const clampedStep = Math.min(initialStep, Math.max(0, primary.data.steps.length - 1));
        setStepIndex(clampedStep);
        setPlaying(autoPlay && clampedStep === 0);
      } catch (e) {
        if (reqId === episodeReqRef.current) {
          setError(e instanceof Error ? e.message : "Failed to run closed-loop SeqVLA rollout");
        }
      } finally {
        if (reqId === episodeReqRef.current) setBusy(false);
      }
    },
    []
  );

  // Build & sync shareable URL-state permalinks (#learn or #lab?scene=...&prompt=...&int=...)
  const buildShareHash = useCallback(() => {
    if (viewMode === "learn") return "#learn";
    const params = new URLSearchParams();
    params.set("scene", scene);
    params.set("prompt", prompt);
    const intPairs = Object.entries(interventions).map(([k, v]) => `${k}=${v}`);
    if (intPairs.length > 0) params.set("int", intPairs.join(","));
    if (perturbations.length > 0) {
      const p = perturbations[0];
      params.set("perturb", `${p.step}:${p.object_id}:${p.x}:${p.y}`);
    }
    if (openLoopFrozenVision) params.set("openloop", "1");
    if (stepIndex > 0) params.set("step", String(stepIndex));
    if (drawerOpen && drawerTab === "neuron") {
      params.set("inspect", `${selectedNeuron.layer}:${selectedNeuron.index}`);
    }
    return `#lab?${params.toString()}`;
  }, [
    viewMode,
    scene,
    prompt,
    interventions,
    perturbations,
    openLoopFrozenVision,
    stepIndex,
    drawerOpen,
    drawerTab,
    selectedNeuron,
  ]);

  useEffect(() => {
    const desired = buildShareHash();
    if (window.location.hash !== desired) {
      window.history.replaceState(null, "", desired);
    }
  }, [buildShareHash]);

  // Lazily boot the first episode only when entering Live Lab
  useEffect(() => {
    if (viewMode === "lab" && !hasBootedLabRef.current) {
      void runEpisode(
        prompt,
        baseObjects,
        interventions,
        initial.step === 0,
        perturbations,
        openLoopFrozenVision,
        initial.step
      );
    }
  }, [
    viewMode,
    prompt,
    baseObjects,
    interventions,
    perturbations,
    openLoopFrozenVision,
    initial.step,
    runEpisode,
  ]);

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
          if (reqId === neuronReqRef.current) {
            setNeuronDetail(detail);
          }
          return;
        }
        const res = await fetch(
          `${API_BASE ?? ""}/api/episode/${episodeId}/step/${stepIdx}/neuron/${layer}/${index}`
        );
        if (res.ok && reqId === neuronReqRef.current) {
          setNeuronDetail((await res.json()) as NeuronDetail);
        } else if (reqId === neuronReqRef.current) {
          setNeuronDetail(null);
        }
      } catch {
        if (reqId === neuronReqRef.current) {
          setNeuronDetail(null);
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

  const hasGhostComparison =
    baselineEpisode !== null &&
    (Object.keys(interventions).length > 0 || perturbations.length > 0);

  const ghostTrail3D = useMemo(() => {
    if (!hasGhostComparison || !baselineEpisode) return [];
    return baselineEpisode.steps.map((s): [number, number, number] => [
      s.arm.x,
      s.arm.y,
      s.arm.z,
    ]);
  }, [hasGhostComparison, baselineEpisode]);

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
    setPerturbations([]);
    setOpenLoopFrozenVision(false);
    setAttentionSource({ kind: "combined" });
    setTracedTarget(null);
    setActiveExperiment(null);
    void runEpisode(next.prompt, next.objects, {}, true, [], false);
  }

  function handleLaunchPreset(preset: LabPreset) {
    const sc = SCENES[preset.scene];
    const nextInt = preset.interventions ?? {};
    const nextPert = preset.perturbations ?? [];
    const nextOpen = Boolean(preset.openLoopFrozenVision);
    setScene(preset.scene);
    setBaseObjects(sc.objects);
    setPrompt(preset.prompt);
    setInterventions(nextInt);
    setPerturbations(nextPert);
    setOpenLoopFrozenVision(nextOpen);
    setAttentionSource(preset.attentionSource ?? { kind: "combined" });
    setTracedTarget(null);
    if (preset.inspectNeuron) {
      setSelectedNeuron(preset.inspectNeuron);
      setDrawerTab("neuron");
      setDrawerOpen(true);
    } else {
      setDrawerOpen(false);
    }
    setActiveExperiment(preset);
    if (Object.keys(nextInt).length > 0 || nextPert.length > 0) {
      setLabDepth("explore");
    }
    setViewMode("lab");
    window.scrollTo({ top: 0, behavior: "smooth" });
    void runEpisode(preset.prompt, sc.objects, nextInt, true, nextPert, nextOpen);
  }

  function handleRunSubmit(e: React.FormEvent) {
    e.preventDefault();
    setAttentionSource({ kind: "combined" });
    void runEpisode(prompt, baseObjects, interventions, true, perturbations, openLoopFrozenVision);
  }

  function handleRepositionObjects(nextObjs: SceneObject[]) {
    setBaseObjects(nextObjs);
    setPerturbations([]);
    void runEpisode(prompt, nextObjs, interventions, true, [], openLoopFrozenVision);
  }

  function handleSetIntervention(layer: GatedLayer, index: number, value: number | null) {
    const key = `${layer}:${index}`;
    const next = { ...interventions };
    if (value === null) delete next[key];
    else next[key] = value;
    setInterventions(next);
    void runEpisode(prompt, baseObjects, next, true, perturbations, openLoopFrozenVision);
  }

  function handleToggleAblate(layer: GatedLayer, index: number) {
    const key = `${layer}:${index}`;
    handleSetIntervention(layer, index, key in interventions ? null : 0.0);
  }

  function handleClearInterventions() {
    setInterventions({});
    void runEpisode(prompt, baseObjects, {}, true, perturbations, openLoopFrozenVision);
  }

  function applyFailurePreset(ints: Record<string, number>, inspect: SelectedNeuron) {
    setInterventions(ints);
    setSelectedNeuron(inspect);
    setDrawerTab("neuron");
    setDrawerOpen(true);
    void runEpisode(prompt, baseObjects, ints, true, perturbations, openLoopFrozenVision);
  }

  async function handleCopyPermalink() {
    const fullUrl = `${window.location.origin}${window.location.pathname}${buildShareHash()}`;
    try {
      await navigator.clipboard.writeText(fullUrl);
      setCopiedLink(true);
      window.setTimeout(() => setCopiedLink(false), 1800);
    } catch {
      window.history.replaceState(null, "", buildShareHash());
    }
  }

  const stepCount = episode?.steps.length ?? 0;
  const ablatedEntries = Object.entries(interventions);
  const runtimeBadge =
    episode?.device === "browser-ts"
      ? "In-Browser TS Engine"
      : episode
        ? `PyTorch ${episode.device.toUpperCase()}`
        : API_BASE === null
          ? "In-Browser TS Engine"
          : "PyTorch / Browser Auto";

  // Dynamic token indices for Guided Beat 0 (never OOB on 1-2 word prompts!)
  const beat0Tokens = useMemo(() => {
    const toks = currentStep?.tokens ?? [];
    if (toks.length >= 3) return [1, 2];
    if (toks.length === 2) return [0, 1];
    return [0];
  }, [currentStep?.tokens]);

  const ghostLabel =
    ablatedEntries.length > 0
      ? "Dashed teal = natural baseline · Solid vermilion = intervened"
      : openLoopFrozenVision
        ? "Dashed teal = closed-loop recovery · Solid vermilion = frozen-vision open-loop"
        : "Dashed teal = frozen-vision open-loop miss · Solid vermilion = closed-loop recovery";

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
              <span className="runtime-pill" title="Active SeqVLA execution engine">
                {runtimeBadge}
              </span>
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
              <div className="seg-group compact" role="group" aria-label="Lab complexity mode">
                <button
                  type="button"
                  className={labDepth === "guided" ? "active" : ""}
                  onClick={() => setLabDepth("guided")}
                  title="Guided 4-step walkthrough"
                >
                  Guided
                </button>
                <button
                  type="button"
                  className={labDepth === "explore" ? "active" : ""}
                  onClick={() => setLabDepth("explore")}
                  title="Show full telemetry, Causal Atlas & knockout workbench"
                >
                  Explore
                </button>
              </div>
              <button
                type="button"
                className="tool-btn"
                onClick={handleCopyPermalink}
                title="Copy shareable link capturing scene, prompt, interventions, step & inspector"
              >
                {copiedLink ? <Check size={12} /> : <Link2 size={12} />}
                {copiedLink ? "Copied" : "Link"}
              </button>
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
            <span className="masthead-note">
              Literature-cited Field Guide · Interactive SeqVLA Simulator
            </span>
            <button type="button" className="play-ctrl" onClick={() => setViewMode("lab")}>
              <FlaskConical size={12} /> Launch Live Lab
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
          {/* Optional Guided Experiment Context Banner (with Failure-Mode Gallery & Perturbation Toggle) */}
          {activeExperiment && (
            <div className="exp-context-strip">
              <div className="exp-context-copy">
                <span className="bp-badge">{activeExperiment.tag}</span>
                <span>
                  <strong>{activeExperiment.title}:</strong> {activeExperiment.watchFor}
                </span>
              </div>
              <div className="exp-context-actions">
                {activeExperiment.id === "ablation" && (
                  <div className="failure-gallery-chips">
                    <button
                      type="button"
                      className={`tool-btn compact ${"fusion:24" in interventions ? "danger" : ""}`}
                      onClick={() =>
                        applyFailurePreset({ "fusion:24": 0.0 }, { layer: "fusion", index: 24 })
                      }
                      title="Clamps contact sensor to 0.0: grasps cup-red then stalls before lifting"
                    >
                      1 · Tactile Blindness (F-25)
                    </button>
                    <button
                      type="button"
                      className={`tool-btn compact ${"fusion:14" in interventions ? "danger" : ""}`}
                      onClick={() =>
                        applyFailurePreset({ "fusion:14": 0.0 }, { layer: "fusion", index: 14 })
                      }
                      title="Clamps match confidence to 0.0: triggers immediate Safe HOLD"
                    >
                      2 · Match Blindness (F-15)
                    </button>
                    <button
                      type="button"
                      className={`tool-btn compact ${"hidden_2:12" in interventions ? "danger" : ""}`}
                      onClick={() =>
                        applyFailurePreset({ "hidden_2:12": 0.0 }, { layer: "hidden_2", index: 12 })
                      }
                      title="Silences H2-13 (contact / holding, r=+0.87): grasps cup-red then stalls without lifting (Push unaffected)"
                    >
                      3 · Contact Unit (H2-13)
                    </button>
                  </div>
                )}
                {perturbations.length > 0 && (
                  <button
                    type="button"
                    className={`tool-btn compact ${openLoopFrozenVision ? "danger" : "active"}`}
                    onClick={() => {
                      const next = !openLoopFrozenVision;
                      setOpenLoopFrozenVision(next);
                      void runEpisode(prompt, baseObjects, interventions, true, perturbations, next);
                    }}
                  >
                    {openLoopFrozenVision
                      ? "Switch to Closed-Loop Recovery"
                      : "Test Frozen-Vision Open-Loop"}
                  </button>
                )}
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
                  aria-label="Dismiss experiment note"
                >
                  <X size={13} />
                </button>
              </div>
            </div>
          )}

          {error && (
            <div className="error-strip">
              {error}
              {API_BASE !== null
                ? " (Local API unreachable and browser weight bundle failed to load.)"
                : " (Reload the page to retry fetching seqvla_bundle.json.)"}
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
                aria-label="Previous timestep"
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
                aria-label="Next timestep"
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
                aria-label="Restart episode"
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
                      borderBottomColor: isCurr
                        ? ink
                        : idx < stepIndex
                          ? `${ink}88`
                          : "transparent",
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
                      : episode.outcome === "WRONG_TARGET"
                        ? "WRONG TARGET"
                        : "INCOMPLETE"}
              </div>
            )}
          </section>

          {/* Optional Guided Tour Bar */}
          {labDepth === "guided" && !activeExperiment && (
            <div className="guided-strip" role="region" aria-label="Guided lab tour">
              <div className="guided-copy">
                <div className="guided-meta-row">
                  <span className="bp-badge">
                    <Compass size={11} /> {GUIDED_BEATS[guidedBeat].tag}
                  </span>
                  <div className="guided-dots" aria-hidden="true">
                    {GUIDED_BEATS.map((b) => (
                      <button
                        type="button"
                        key={b.id}
                        className={`g-dot ${b.id === guidedBeat ? "active" : b.id < guidedBeat ? "done" : ""}`}
                        onClick={() => setGuidedBeat(b.id)}
                        title={b.title}
                      />
                    ))}
                  </div>
                </div>
                <p>
                  <strong>{GUIDED_BEATS[guidedBeat].title}:</strong> {GUIDED_BEATS[guidedBeat].body}
                </p>
              </div>

              <div className="guided-actions">
                {guidedBeat === 0 && beat0Tokens.length >= 2 && currentStep && (
                  <button
                    type="button"
                    className="tool-btn"
                    onClick={() =>
                      setAttentionSource((prev) =>
                        prev.kind === "token" && prev.index === beat0Tokens[0]
                          ? { kind: "token", index: beat0Tokens[1] }
                          : { kind: "token", index: beat0Tokens[0] }
                      )
                    }
                  >
                    Toggle &ldquo;{currentStep.tokens[beat0Tokens[0]]?.word}&rdquo; / &ldquo;
                    {currentStep.tokens[beat0Tokens[1]]?.word}&rdquo; map
                  </button>
                )}
                {guidedBeat === 1 && (
                  <button
                    type="button"
                    className="tool-btn"
                    onClick={() => {
                      setAutoTrace(true);
                      setTracedTarget(null);
                    }}
                  >
                    Highlight active circuit
                  </button>
                )}
                {guidedBeat === 2 && (
                  <button
                    type="button"
                    className="tool-btn"
                    onClick={() => {
                      setStepIndex(0);
                      setPlaying(true);
                    }}
                  >
                    <Play size={11} fill="currentColor" /> Replay rollout
                  </button>
                )}
                {guidedBeat === 3 && (
                  <button
                    type="button"
                    className={`tool-btn ${"fusion:24" in interventions ? "danger" : "active"}`}
                    onClick={() => handleToggleAblate("fusion", 24)}
                  >
                    <Ban size={11} />{" "}
                    {"fusion:24" in interventions
                      ? "Restore contact sensor (F-25)"
                      : "Silence contact sensor (F-25)"}
                  </button>
                )}
                <button
                  type="button"
                  className="tool-btn"
                  disabled={guidedBeat <= 0}
                  onClick={() => setGuidedBeat((b) => Math.max(0, b - 1))}
                >
                  Back
                </button>
                {guidedBeat < GUIDED_BEATS.length - 1 ? (
                  <button
                    type="button"
                    className="play-ctrl"
                    onClick={() => {
                      const next = guidedBeat + 1;
                      setGuidedBeat(next);
                      if (next === 1) setAutoTrace(true);
                    }}
                  >
                    Next →
                  </button>
                ) : (
                  <button
                    type="button"
                    className="play-ctrl"
                    onClick={() => setLabDepth("explore")}
                  >
                    <Check size={12} /> Explore freely
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Active Causal Intervention & Counterfactual Delta Strip (supports F-*, H1-*, H2-*) */}
          {ablatedEntries.length > 0 && episode && (
            <div className="intervention-strip">
              <div className="int-left">
                <Ban size={13} />
                <span>Causal intervention:</span>
                {ablatedEntries.map(([key, val]) => {
                  const [ly, idxStr] = key.split(":");
                  const idx = Number(idxStr);
                  const role =
                    ly === "fusion"
                      ? episode.neuron_labels.fusion[idx]
                      : ly === "hidden_1"
                        ? episode.neuron_labels.hidden_1[idx]
                        : episode.neuron_labels.hidden_2[idx];
                  const code =
                    ly === "fusion"
                      ? `F-${idx + 1}`
                      : ly === "hidden_1"
                        ? `H1-${idx + 1}`
                        : `H2-${idx + 1}`;
                  return (
                    <button
                      type="button"
                      key={key}
                      className="int-pill"
                      onClick={() => handleSetIntervention(ly as GatedLayer, idx, null)}
                      title="Remove intervention"
                    >
                      {code} ({role}) = {val.toFixed(1)} ×
                    </button>
                  );
                })}
              </div>

              {baselineEpisode && (
                <div className="delta-compare mono">
                  <span className="delta-base">
                    Natural: <b>{baselineEpisode.outcome}</b> (lift{" "}
                    {baselineEpisode.max_lifted_height.toFixed(2)})
                  </span>
                  <span className="delta-arrow">→</span>
                  <span className="delta-now">
                    Intervened: <b>{episode.outcome}</b> (lift{" "}
                    {episode.max_lifted_height.toFixed(2)} · Δ
                    {(episode.max_lifted_height - baselineEpisode.max_lifted_height).toFixed(2)})
                  </span>
                </div>
              )}

              <button type="button" className="inline-link" onClick={handleClearInterventions}>
                Restore natural weights
              </button>
            </div>
          )}

          {/* Main Resizable Split-Pane Workbench */}
          <div className="studio-main">
            <PanelGroup direction="horizontal" className="split-row">
              <Panel
                defaultSize={45}
                minSize={32}
                className={`studio-pane ${labDepth === "guided" && GUIDED_BEATS[guidedBeat].focusPane === "left" ? "guided-focus" : ""}`}
              >
                <Suspense
                  fallback={<div className="lazy-pane-fallback">Loading 3D Replay Viewport…</div>}
                >
                  <RobotStudio3D
                    baseObjects={baseObjects}
                    step={currentStep}
                    armTrail3D={armTrail3D}
                    ghostTrail3D={ghostTrail3D}
                    ghostLabel={ghostLabel}
                    attentionSource={attentionSource}
                    onAttentionSourceChange={setAttentionSource}
                    onRepositionObjects={handleRepositionObjects}
                  />
                </Suspense>
              </Panel>

              <PanelResizeHandle className="resize-handle" title="Drag to resize panels" />

              <Panel
                defaultSize={55}
                minSize={36}
                className={`studio-pane ${labDepth === "guided" && GUIDED_BEATS[guidedBeat].focusPane === "right" ? "guided-focus" : ""}`}
              >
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

            {/* Full-Width Bottom Sequence Recording, Oscilloscope Telemetry & Causal Atlas */}
            {labDepth === "explore" ||
            guidedBeat === 3 ||
            ablatedEntries.length > 0 ||
            perturbations.length > 0 ? (
              <section
                className={`studio-pane workbench-pane ${
                  labDepth === "guided" && GUIDED_BEATS[guidedBeat].focusPane === "bottom"
                    ? "guided-focus"
                    : ""
                }`}
              >
                <Suspense
                  fallback={<div className="lazy-pane-fallback">Loading Sequence Workbench…</div>}
                >
                  <SequenceWorkbench
                    episode={episode}
                    baselineEpisode={baselineEpisode}
                    baseObjects={baseObjects}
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
                </Suspense>
              </section>
            ) : (
              <div className="workbench-collapsed-bar">
                <span>
                  Sequence Neuron Waterfall, Oscilloscope Telemetry, Causal Atlas &amp; Knockout Rail stay hidden during early guided beats.
                </span>
                <button
                  type="button"
                  className="tool-btn"
                  onClick={() => setLabDepth("explore")}
                >
                  Show full workbench (Explore freely)
                </button>
              </div>
            )}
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
