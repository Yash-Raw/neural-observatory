import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts/core";
import { HeatmapChart, LineChart, ScatterChart } from "echarts/charts";
import {
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import { Activity, ArrowDownUp, Ban, Play, RotateCcw } from "lucide-react";
import type {
  EpisodeResponse,
  EpisodeStep,
  NeuronLayer,
  PhaseName,
  SceneObject,
  SelectedNeuron,
} from "../types";
import { loadSeqVlaBundle, runEpisodeInBrowser } from "../engine/seqVlaBrowser";
import { ModelEyeCanvas } from "./RobotStudio3D";
import { GlossaryTerm } from "./GlossaryTerm";

echarts.use([
  HeatmapChart,
  LineChart,
  ScatterChart,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapComponent,
  CanvasRenderer,
]);

type WorkbenchTab = "waterfall" | "telemetry" | "atlas" | "vision";
type RasterLayer = "hidden_2" | "hidden_1" | "fusion";

type AtlasPoint = {
  layer: RasterLayer;
  index: number;
  code: string;
  label: string;
  absCorr: number;
  signedCorr: number | null;
  deltaLift: number;
  absDeltaLift: number;
  outcome: string;
  flipped: boolean;
};

const PHASE_SHORT: Record<PhaseName, string> = {
  HOLD: "HOLD",
  NAVIGATE: "NAV",
  DESCEND: "DESC",
  GRASP: "GRASP",
  LIFT: "LIFT",
  PUSH_SLIDE: "PUSH",
  DONE: "DONE",
};

function EChartCanvas({
  option,
  onClick,
  height = 250,
}: {
  option: echarts.EChartsCoreOption;
  onClick?: (params: echarts.ECElementEvent) => void;
  height?: number;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const onClickRef = useRef(onClick);
  onClickRef.current = onClick;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = chart;

    chart.on("click", (params) => {
      onClickRef.current?.(params as echarts.ECElementEvent);
    });

    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    chartRef.current?.setOption(option, { notMerge: true, lazyUpdate: true });
  }, [option]);

  return <div ref={containerRef} style={{ width: "100%", height: `${height}px` }} />;
}

function FeatureMapTile({ grid, label }: { grid: number[][]; label: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !grid.length) return;
    const h = grid.length;
    const w = grid[0].length;
    canvas.width = w;
    canvas.height = h;
    const img = ctx.createImageData(w, h);
    let maxVal = 0.001;
    for (const row of grid) for (const v of row) maxVal = Math.max(maxVal, Math.abs(v));
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const norm = Math.max(0, grid[y][x]) / maxVal;
        const idx = (y * w + x) * 4;
        img.data[idx] = Math.round(244 - norm * 204);
        img.data[idx + 1] = Math.round(241 - norm * 152);
        img.data[idx + 2] = Math.round(234 - norm * 96);
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [grid]);

  return (
    <div className="specimen-tile">
      <canvas ref={ref} className="specimen-canvas" />
      <span>{label}</span>
    </div>
  );
}

function AttnSpecimen({
  grid,
  title,
  meta,
  ink,
  contrastGamma,
}: {
  grid: number[][];
  title: string;
  meta?: string;
  ink: string;
  contrastGamma: boolean;
}) {
  const max = Math.max(0.001, ...grid.flat());
  return (
    <div className="attn-specimen">
      <div className="attn-specimen-head">
        <strong>{title}</strong>
        {meta && <span>{meta}</span>}
      </div>
      <div className="attn-8x8">
        {grid.map((row, r) =>
          row.map((v, c) => {
            const lin = v / max;
            const norm = contrastGamma ? Math.pow(lin, 1.25) : lin;
            return (
              <div
                key={`${r}-${c}`}
                title={`Patch (${c},${r}): ${(v * 100).toFixed(1)}%`}
                style={{ background: ink, opacity: 0.05 + norm * 0.95 }}
              />
            );
          })
        )}
      </div>
    </div>
  );
}

type Props = {
  episode: EpisodeResponse | null;
  baselineEpisode: EpisodeResponse | null;
  baseObjects: SceneObject[];
  step: EpisodeStep | null;
  stepIndex: number;
  onSelectStep: (idx: number) => void;
  selectedNeuron: SelectedNeuron | null;
  onSelectNeuron: (layer: NeuronLayer, index: number) => void;
  interventions: Record<string, number>;
  onToggleAblate: (layer: RasterLayer, index: number) => void;
  onClearInterventions: () => void;
};

export default function SequenceWorkbench({
  episode,
  baselineEpisode,
  baseObjects,
  step,
  stepIndex,
  onSelectStep,
  selectedNeuron,
  onSelectNeuron,
  interventions,
  onToggleAblate,
  onClearInterventions,
}: Props) {
  const [tab, setTab] = useState<WorkbenchTab>("waterfall");
  const [layer, setLayer] = useState<RasterLayer>("hidden_2");
  const [waterfallSort, setWaterfallSort] = useState(true);
  const [visionGamma, setVisionGamma] = useState(false);

  // Live Causal Atlas state (prepopulated from bundle causal_effects, or swept live on active scene/prompt!)
  const [liveAtlas, setLiveAtlas] = useState<AtlasPoint[] | null>(null);
  const [atlasRunning, setAtlasRunning] = useState(false);
  const [atlasProgress, setAtlasProgress] = useState(0);

  // Reset live sweep when prompt/objects change
  const sceneKey = useMemo(
    () =>
      `${episode?.prompt ?? ""}|${baseObjects
        .map((o) => `${o.id}:${o.x.toFixed(2)},${o.y.toFixed(2)}`)
        .join(";")}`,
    [episode?.prompt, baseObjects]
  );
  useEffect(() => {
    setLiveAtlas(null);
    setAtlasProgress(0);
  }, [sceneKey]);

  const sortedRows = useMemo(() => {
    if (!episode) return [];
    const matrix = episode.raster[layer];
    const labels = episode.neuron_labels[layer];
    const items = matrix.map((series, idx) => {
      let peakVal = 0;
      let peakStep = 0;
      let maxAbs = 0;
      series.forEach((v, t) => {
        const av = Math.abs(v);
        if (av > maxAbs) maxAbs = av;
        if (av > peakVal) {
          peakVal = av;
          peakStep = t;
        }
      });
      const prefix = layer === "hidden_1" ? "H1" : layer === "hidden_2" ? "H2" : "F";
      return {
        idx,
        code: `${prefix}-${idx + 1}`,
        label: labels[idx] ?? `#${idx + 1}`,
        series,
        peakStep,
        maxAbs,
      };
    });

    if (waterfallSort) {
      items.sort((a, b) => {
        const aAct = a.maxAbs > 0.04 ? 0 : 1;
        const bAct = b.maxAbs > 0.04 ? 0 : 1;
        if (aAct !== bAct) return aAct - bAct;
        if (a.peakStep !== b.peakStep) return a.peakStep - b.peakStep;
        return b.maxAbs - a.maxAbs;
      });
    }
    return items;
  }, [episode, layer, waterfallSort]);

  // Fixed Knockout Rail: ALWAYS retain active interventions even when clamped to 0.0 (maxAbs === 0), pinned to top!
  const railRows = useMemo(() => {
    const active = sortedRows.filter(
      (r) => r.maxAbs > 0.05 || `${layer}:${r.idx}` in interventions
    );
    active.sort((a, b) => {
      const aInt = `${layer}:${a.idx}` in interventions ? 0 : 1;
      const bInt = `${layer}:${b.idx}` in interventions ? 0 : 1;
      if (aInt !== bInt) return aInt - bInt;
      return 0;
    });
    return active.slice(0, 12);
  }, [sortedRows, layer, interventions]);

  // ECharts Option 1: Waterfall Activation Heatmap WITH visible numeric colorbar
  const waterfallOption = useMemo<echarts.EChartsCoreOption>(() => {
    if (!episode || sortedRows.length === 0) return {};
    const xLabels = episode.steps.map((s, t) => `t${t + 1} · ${PHASE_SHORT[s.phase]}`);
    const displayRows = [...sortedRows].reverse();
    const yLabels = displayRows.map((r) => {
      const ablated = `${layer}:${r.idx}` in interventions;
      return `${ablated ? "⊘ " : ""}${r.code}  ${r.label}`;
    });

    const data: Array<[number, number, number]> = [];
    let maxVal = 0.1;
    let minVal = 0;
    displayRows.forEach((row, yIdx) => {
      row.series.forEach((val, xIdx) => {
        const rounded = Number(val.toFixed(3));
        data.push([xIdx, yIdx, rounded]);
        if (rounded > maxVal) maxVal = rounded;
        if (rounded < minVal) minVal = rounded;
      });
    });

    const isSigned = layer === "fusion";
    const bound = Math.max(Math.abs(minVal), maxVal);
    const colors = isSigned
      ? ["#B8333D", "#E8B4B8", "#F7F5F0", "#9AB6CF", "#28598A"]
      : ["#F8F6F1", "#E7E1D4", "#98B6CE", "#28598A", "#C84B24"];

    return {
      animation: false,
      grid: { left: 204, right: 64, top: 24, bottom: 32 },
      tooltip: {
        position: "top",
        backgroundColor: "#141413",
        borderColor: "#141413",
        textStyle: { color: "#F7F6F2", fontFamily: "IBM Plex Mono, monospace", fontSize: 11 },
        formatter: (params: unknown) => {
          const p = params as { value: [number, number, number] };
          const [xIdx, yIdx, val] = p.value;
          const row = displayRows[yIdx];
          const st = episode.steps[xIdx];
          const rVal = episode.neuron_correlations?.[layer]?.[row.idx];
          const rTxt = rVal !== null && rVal !== undefined ? ` · r=${rVal.toFixed(2)}` : "";
          return `<b>${row.code}</b> (${row.label}${rTxt})<br/>Step ${xIdx + 1} · ${st.phase}<br/>Activation: <b>${val.toFixed(3)}</b>`;
        },
      },
      xAxis: {
        type: "category",
        data: xLabels,
        splitArea: { show: false },
        axisLine: { lineStyle: { color: "#DDD9CF" } },
        axisTick: { show: false },
        axisLabel: {
          color: "#52504B",
          fontFamily: "IBM Plex Mono, monospace",
          fontSize: 10,
          interval: 0,
        },
      },
      yAxis: {
        type: "category",
        data: yLabels,
        axisLine: { lineStyle: { color: "#DDD9CF" } },
        axisTick: { show: false },
        axisLabel: {
          color: "#2C2B28",
          fontFamily: "IBM Plex Mono, monospace",
          fontSize: 10,
        },
      },
      visualMap: {
        show: true,
        orient: "vertical",
        right: 8,
        top: 24,
        bottom: 32,
        itemWidth: 10,
        itemHeight: 160,
        precision: 2,
        textStyle: { color: "#6E6B64", fontFamily: "IBM Plex Mono, monospace", fontSize: 9 },
        min: isSigned ? -bound : 0,
        max: bound,
        inRange: { color: colors },
      },
      series: [
        {
          type: "heatmap",
          data,
          itemStyle: { borderColor: "#FFFFFF", borderWidth: 1.5, borderRadius: 2 },
          emphasis: { itemStyle: { borderColor: "#141413", borderWidth: 1.5 } },
          markLine: {
            silent: true,
            symbol: "none",
            animation: false,
            lineStyle: { color: "#C84B24", width: 2, type: "solid" },
            data: [{ xAxis: xLabels[stepIndex] }],
          },
        },
      ],
    };
  }, [episode, sortedRows, layer, stepIndex, interventions]);

  // ECharts Option 2: Dual-Track Oscilloscope Telemetry (Ch 1 Physical State [0..1] + Ch 2 Motor Commands [-1..+1])
  const telemetryOption = useMemo<echarts.EChartsCoreOption>(() => {
    if (!episode) return {};
    const xLabels = episode.steps.map((s, t) => `t${t + 1} · ${PHASE_SHORT[s.phase]}`);
    const armZ = episode.steps.map((s) => Number(s.arm.z.toFixed(3)));
    const grip = episode.steps.map((s) => Number(s.arm.gripper.toFixed(3)));
    const objLift = episode.steps.map((s) => {
      const lifted = Math.max(0, ...s.objects.map((o) => o.z_lift ?? 0));
      return Number(lifted.toFixed(3));
    });
    const dx = episode.steps.map((s) => Number(s.delta.dx.toFixed(3)));
    const dy = episode.steps.map((s) => Number(s.delta.dy.toFixed(3)));
    const dz = episode.steps.map((s) => Number(s.delta.dz.toFixed(3)));

    const hasBaselineOverlay =
      baselineEpisode !== null && Object.keys(interventions).length > 0;
    const baseArmZ = hasBaselineOverlay
      ? xLabels.map((_, t) => {
          const s = baselineEpisode.steps[Math.min(t, baselineEpisode.steps.length - 1)];
          return Number(s.arm.z.toFixed(3));
        })
      : [];
    const baseLift = hasBaselineOverlay
      ? xLabels.map((_, t) => {
          const s = baselineEpisode.steps[Math.min(t, baselineEpisode.steps.length - 1)];
          return Number(Math.max(0, ...s.objects.map((o) => o.z_lift ?? 0)).toFixed(3));
        })
      : [];

    const series: Record<string, unknown>[] = [
      {
        name: "Arm Z",
        type: "line",
        xAxisIndex: 0,
        yAxisIndex: 0,
        data: armZ,
        smooth: 0.2,
        symbolSize: 4,
        lineStyle: { width: 2.2, color: "#141413" },
        itemStyle: { color: "#141413" },
        markLine: {
          silent: true,
          symbol: "none",
          animation: false,
          lineStyle: { color: "#C84B24", width: 1.8, type: "solid" },
          data: [{ xAxis: xLabels[stepIndex] }],
        },
      },
      {
        name: "Object Lift",
        type: "line",
        xAxisIndex: 0,
        yAxisIndex: 0,
        data: objLift,
        smooth: 0.2,
        areaStyle: { color: "rgba(26, 107, 92, 0.12)" },
        lineStyle: { width: 2, color: "#1A6B5C" },
        itemStyle: { color: "#1A6B5C" },
      },
      {
        name: "Gripper",
        type: "line",
        xAxisIndex: 0,
        yAxisIndex: 0,
        data: grip,
        smooth: 0.2,
        lineStyle: { width: 1.6, color: "#B47412", type: "dashed" },
        itemStyle: { color: "#B47412" },
      },
      ...(hasBaselineOverlay
        ? [
            {
              name: "Natural Arm Z",
              type: "line",
              xAxisIndex: 0,
              yAxisIndex: 0,
              data: baseArmZ,
              smooth: 0.2,
              symbol: "none",
              lineStyle: { width: 1.4, color: "#84817A", type: "dotted" },
              itemStyle: { color: "#84817A" },
            },
            {
              name: "Natural Lift",
              type: "line",
              xAxisIndex: 0,
              yAxisIndex: 0,
              data: baseLift,
              smooth: 0.2,
              symbol: "none",
              lineStyle: { width: 1.6, color: "#1A6B5C", type: "dashed", opacity: 0.55 },
              itemStyle: { color: "#1A6B5C" },
            },
          ]
        : []),
      {
        name: "ΔX Steer",
        type: "line",
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: dx,
        smooth: 0.2,
        symbolSize: 4,
        lineStyle: { width: 1.6, color: "#28598A" },
        itemStyle: { color: "#28598A" },
        markLine: {
          silent: true,
          symbol: "none",
          animation: false,
          lineStyle: { color: "#C84B24", width: 1.8, type: "solid" },
          data: [{ xAxis: xLabels[stepIndex] }],
        },
      },
      {
        name: "ΔY Depth",
        type: "line",
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: dy,
        smooth: 0.2,
        symbolSize: 4,
        lineStyle: { width: 1.6, color: "#7B618C" },
        itemStyle: { color: "#7B618C" },
      },
      {
        name: "ΔZ Cmd",
        type: "line",
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: dz,
        smooth: 0.2,
        symbolSize: 4,
        lineStyle: { width: 1.8, color: "#C84B24" },
        itemStyle: { color: "#C84B24" },
      },
    ];

    return {
      animation: false,
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "line" },
        backgroundColor: "#141413",
        borderColor: "#141413",
        textStyle: { color: "#F7F6F2", fontFamily: "IBM Plex Mono, monospace", fontSize: 11 },
      },
      legend: {
        top: 2,
        left: 54,
        textStyle: { color: "#52504B", fontFamily: "IBM Plex Sans, sans-serif", fontSize: 10.5 },
        itemWidth: 14,
        itemHeight: 3,
      },
      grid: [
        { left: 56, right: 20, top: 32, height: "35%" },
        { left: 56, right: 20, top: "61%", height: "30%" },
      ],
      xAxis: [
        {
          type: "category",
          gridIndex: 0,
          data: xLabels,
          axisLine: { lineStyle: { color: "#DDD9CF" } },
          axisLabel: { show: false },
          axisTick: { show: false },
        },
        {
          type: "category",
          gridIndex: 1,
          data: xLabels,
          axisLine: { lineStyle: { color: "#DDD9CF" } },
          axisLabel: { color: "#52504B", fontFamily: "IBM Plex Mono, monospace", fontSize: 10 },
        },
      ],
      yAxis: [
        {
          type: "value",
          gridIndex: 0,
          name: "State [0..1]",
          nameLocation: "middle",
          nameGap: 38,
          nameTextStyle: { color: "#6E6B64", fontFamily: "IBM Plex Mono, monospace", fontSize: 9.5 },
          min: 0,
          max: 1.0,
          splitNumber: 2,
          splitLine: { lineStyle: { color: "#EFECE5" } },
          axisLabel: { color: "#6E6B64", fontFamily: "IBM Plex Mono, monospace", fontSize: 9.5 },
        },
        {
          type: "value",
          gridIndex: 1,
          name: "Cmd [-1..1]",
          nameLocation: "middle",
          nameGap: 38,
          nameTextStyle: { color: "#6E6B64", fontFamily: "IBM Plex Mono, monospace", fontSize: 9.5 },
          min: -1.05,
          max: 1.05,
          splitNumber: 2,
          splitLine: { lineStyle: { color: "#EFECE5" } },
          axisLabel: { color: "#6E6B64", fontFamily: "IBM Plex Mono, monospace", fontSize: 9.5 },
        },
      ],
      series,
    };
  }, [episode, baselineEpisode, interventions, stepIndex]);

  // Default Causal Atlas points from bundle's precomputed causal_effects (until user runs live sweep on custom scene)
  const atlasPoints = useMemo<AtlasPoint[]>(() => {
    if (liveAtlas) return liveAtlas;
    if (!episode?.neuron_causal_effects) return [];
    const pts: AtlasPoint[] = [];
    const layers: RasterLayer[] = ["fusion", "hidden_1", "hidden_2"];
    for (const lyr of layers) {
      const effs = episode.neuron_causal_effects[lyr] ?? [];
      const labels = episode.neuron_labels[lyr] ?? [];
      const corrs = episode.neuron_correlations?.[lyr] ?? [];
      const prefix = lyr === "fusion" ? "F" : lyr === "hidden_1" ? "H1" : "H2";
      effs.forEach((eff, idx) => {
        if (!eff) return;
        const r = corrs[idx] ?? null;
        pts.push({
          layer: lyr,
          index: idx,
          code: `${prefix}-${idx + 1}`,
          label: labels[idx] ?? `${prefix}-${idx + 1}`,
          absCorr: r === null ? 0 : Math.abs(r),
          signedCorr: r,
          deltaLift: eff.delta_lift,
          absDeltaLift: Math.abs(eff.delta_lift),
          outcome: eff.pick_outcome,
          flipped: eff.pick_outcome !== "PICKED",
        });
      });
    }
    return pts;
  }, [episode, liveAtlas]);

  async function runLiveCausalSweep() {
    if (!episode || atlasRunning) return;
    setAtlasRunning(true);
    setAtlasProgress(0);
    try {
      const bundle = await loadSeqVlaBundle();
      const baseEp = runEpisodeInBrowser(bundle, episode.prompt, baseObjects, {}, 18);
      const baseLift = baseEp.max_lifted_height;
      const baseOutcome = baseEp.outcome;

      const jobs: Array<{ layer: RasterLayer; idx: number }> = [];
      for (let i = 0; i < bundle.labels.fusion.length; i++) jobs.push({ layer: "fusion", idx: i });
      for (let i = 0; i < bundle.labels.hidden_1.length; i++) jobs.push({ layer: "hidden_1", idx: i });
      for (let i = 0; i < bundle.labels.hidden_2.length; i++) jobs.push({ layer: "hidden_2", idx: i });

      const outPts: AtlasPoint[] = [];
      const chunkSize = 8;
      for (let start = 0; start < jobs.length; start += chunkSize) {
        const slice = jobs.slice(start, start + chunkSize);
        for (const job of slice) {
          const ep = runEpisodeInBrowser(
            bundle,
            episode.prompt,
            baseObjects,
            { [`${job.layer}:${job.idx}`]: 0.0 },
            18
          );
          const prefix = job.layer === "fusion" ? "F" : job.layer === "hidden_1" ? "H1" : "H2";
          const r = episode.neuron_correlations?.[job.layer]?.[job.idx] ?? null;
          const dLift = Number((ep.max_lifted_height - baseLift).toFixed(3));
          outPts.push({
            layer: job.layer,
            index: job.idx,
            code: `${prefix}-${job.idx + 1}`,
            label: episode.neuron_labels[job.layer][job.idx] ?? `${prefix}-${job.idx + 1}`,
            absCorr: r === null ? 0 : Math.abs(r),
            signedCorr: r,
            deltaLift: dLift,
            absDeltaLift: Math.abs(dLift),
            outcome: ep.outcome,
            flipped: ep.outcome !== baseOutcome,
          });
        }
        setAtlasProgress(Math.round(((start + slice.length) / jobs.length) * 100));
        await new Promise((r) => window.setTimeout(r, 0));
      }
      setLiveAtlas(outPts);
    } finally {
      setAtlasRunning(false);
    }
  }

  // ECharts Option 3: Live Causal Atlas Scatter (Passive |r| vs Measured Causal Impact |Δlift|)
  const atlasOption = useMemo<echarts.EChartsCoreOption>(() => {
    const byLayer = (lyr: RasterLayer) =>
      atlasPoints
        .filter((p) => p.layer === lyr)
        .map((p) => ({
          value: [Number(p.absCorr.toFixed(3)), Number(p.absDeltaLift.toFixed(3))],
          meta: p,
        }));

    return {
      animation: false,
      grid: { left: 54, right: 24, top: 30, bottom: 40 },
      legend: {
        top: 2,
        left: 54,
        textStyle: { color: "#52504B", fontFamily: "IBM Plex Sans, sans-serif", fontSize: 11 },
      },
      tooltip: {
        backgroundColor: "#141413",
        borderColor: "#141413",
        textStyle: { color: "#F7F6F2", fontFamily: "IBM Plex Mono, monospace", fontSize: 11 },
        formatter: (params: unknown) => {
          const p = (params as { data?: { meta?: AtlasPoint } }).data?.meta;
          if (!p) return "";
          const rTxt = p.signedCorr === null ? "Raw Sensor" : `r=${p.signedCorr.toFixed(3)}`;
          return `<b>${p.code}</b> (${p.label})<br/>Passive probe: ${rTxt}<br/>Zero-knockout: <b>${p.outcome}</b> (Δlift ${p.deltaLift >= 0 ? "+" : ""}${p.deltaLift.toFixed(2)})<br/><small>Click to inspect &amp; clamp</small>`;
        },
      },
      xAxis: {
        type: "value",
        name: "Passive Correlation |r| (0 = raw sensor)",
        nameLocation: "middle",
        nameGap: 24,
        nameTextStyle: { color: "#6E6B64", fontFamily: "IBM Plex Mono, monospace", fontSize: 10 },
        min: 0,
        max: 1.05,
        splitLine: { lineStyle: { color: "#EFECE5" } },
      },
      yAxis: {
        type: "value",
        name: "|ΔLift| on Knockout",
        nameLocation: "middle",
        nameGap: 36,
        nameTextStyle: { color: "#6E6B64", fontFamily: "IBM Plex Mono, monospace", fontSize: 10 },
        min: 0,
        max: 0.65,
        splitLine: { lineStyle: { color: "#EFECE5" } },
      },
      series: [
        {
          name: "Fusion (25)",
          type: "scatter",
          symbolSize: 9,
          itemStyle: { color: "#B47412", opacity: 0.88 },
          data: byLayer("fusion"),
        },
        {
          name: "Layer 1 (24)",
          type: "scatter",
          symbolSize: 9,
          itemStyle: { color: "#28598A", opacity: 0.85 },
          data: byLayer("hidden_1"),
        },
        {
          name: "Layer 2 (16)",
          type: "scatter",
          symbolSize: 10,
          itemStyle: { color: "#C84B24", opacity: 0.9 },
          data: byLayer("hidden_2"),
        },
      ],
    };
  }, [atlasPoints]);

  if (!episode) return null;

  const ablatedKeys = Object.keys(interventions);
  const displayRowsReversed = [...sortedRows].reverse();

  return (
    <div className="workbench-inner">
      <div className="workbench-bar">
        <div className="wb-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "waterfall"}
            className={tab === "waterfall" ? "active" : ""}
            onClick={() => setTab("waterfall")}
          >
            <span className="pane-index">03</span> Sequence Neuron Waterfall
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "telemetry"}
            className={tab === "telemetry" ? "active" : ""}
            onClick={() => setTab("telemetry")}
          >
            State &amp; Motor Telemetry
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "atlas"}
            className={tab === "atlas" ? "active" : ""}
            onClick={() => setTab("atlas")}
          >
            <Activity size={12} /> Causal Atlas
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "vision"}
            className={tab === "vision" ? "active" : ""}
            onClick={() => setTab("vision")}
          >
            Model-Eye &amp; Vision Patches
          </button>
        </div>

        <div className="wb-controls">
          {tab === "waterfall" && (
            <>
              <div className="seg-group" role="group" aria-label="Neuron layer">
                <button
                  type="button"
                  className={layer === "hidden_2" ? "active" : ""}
                  onClick={() => setLayer("hidden_2")}
                >
                  Layer 2 (16)
                </button>
                <button
                  type="button"
                  className={layer === "hidden_1" ? "active" : ""}
                  onClick={() => setLayer("hidden_1")}
                >
                  Layer 1 (24)
                </button>
                <button
                  type="button"
                  className={layer === "fusion" ? "active" : ""}
                  onClick={() => setLayer("fusion")}
                >
                  Fusion &amp; State (25)
                </button>
              </div>
              <button
                type="button"
                className={`tool-btn ${waterfallSort ? "active" : ""}`}
                onClick={() => setWaterfallSort((s) => !s)}
                title="Sort neurons by peak activation step to show the sequential decision wave"
              >
                <ArrowDownUp size={12} /> {waterfallSort ? "Peak-sorted" : "Index order"}
              </button>
            </>
          )}

          {tab === "atlas" && (
            <button
              type="button"
              className="tool-btn active"
              disabled={atlasRunning}
              onClick={runLiveCausalSweep}
              title="Knock out all 65 gated channels one-by-one on the active scene & prompt"
            >
              <Play size={11} fill="currentColor" />
              {atlasRunning
                ? `Sweeping 65 units (${atlasProgress}%)…`
                : liveAtlas
                  ? "Re-run Live 65-Unit Sweep"
                  : "Run Live 65-Unit Sweep"}
            </button>
          )}

          {tab === "vision" && (
            <button
              type="button"
              className="tool-btn"
              onClick={() => setVisionGamma((g) => !g)}
              title="Toggle linear softmax opacity vs γ=1.25 contrast boost"
            >
              {visionGamma ? "Scale: γ=1.25" : "Scale: Linear"}
            </button>
          )}

          {ablatedKeys.length > 0 && (
            <button type="button" className="tool-btn danger" onClick={onClearInterventions}>
              <RotateCcw size={12} /> Restore {ablatedKeys.length} ablated
            </button>
          )}
        </div>
      </div>

      <div className="workbench-body">
        {tab === "waterfall" && (
          <div className="waterfall-split">
            <div className="waterfall-chart">
              <EChartCanvas
                option={waterfallOption}
                height={layer === "hidden_2" ? 278 : 346}
                onClick={(params) => {
                  const val = params.value as [number, number, number] | undefined;
                  if (!val) return;
                  const [xIdx, yIdx] = val;
                  onSelectStep(xIdx);
                  const row = displayRowsReversed[yIdx];
                  if (row) {
                    onSelectNeuron(layer, row.idx);
                  }
                }}
              />
            </div>

            {/* Precision Side Rail for 1-Click Causal Knockout (works for fusion, hidden_1, hidden_2; NEVER deletes silenced rows!) */}
            <div className="knockout-rail">
              <div className="rail-head">
                <span>
                  <GlossaryTerm id="ablation">CAUSAL KNOCKOUT</GlossaryTerm>
                </span>
                <small>Click ⊘ to silence / restore</small>
              </div>
              <div className="rail-list">
                {railRows.map((r) => {
                  const ablated = `${layer}:${r.idx}` in interventions;
                  const isSel = selectedNeuron?.layer === layer && selectedNeuron.index === r.idx;
                  return (
                    <div
                      key={r.idx}
                      className={`rail-item ${ablated ? "ablated" : ""} ${isSel ? "sel" : ""}`}
                    >
                      <button
                        type="button"
                        className="rail-name"
                        onClick={() => onSelectNeuron(layer, r.idx)}
                        title="Inspect exact math, correlation, & sparkline"
                      >
                        <code>{r.code}</code>
                        <span>{r.label}</span>
                      </button>
                      <button
                        type="button"
                        className={`rail-ban ${ablated ? "on" : ""}`}
                        onClick={() => onToggleAblate(layer, r.idx)}
                        title={
                          ablated
                            ? "Restore natural channel"
                            : "Silence (= 0.0) & re-run closed-loop rollout"
                        }
                        aria-label={ablated ? `Restore ${r.code}` : `Silence ${r.code}`}
                      >
                        <Ban size={11} />
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {tab === "telemetry" && (
          <div className="telemetry-wrap">
            <EChartCanvas
              option={telemetryOption}
              height={296}
              onClick={(params) => {
                if (typeof params.dataIndex === "number") {
                  onSelectStep(params.dataIndex);
                }
              }}
            />
          </div>
        )}

        {tab === "atlas" && (
          <div className="atlas-split">
            <div className="atlas-chart">
              <EChartCanvas
                option={atlasOption}
                height={278}
                onClick={(params) => {
                  const p = (params.data as { meta?: AtlasPoint } | undefined)?.meta;
                  if (p) onSelectNeuron(p.layer, p.index);
                }}
              />
            </div>
            <div className="knockout-rail atlas-list">
              <div className="rail-head">
                <span>TOP CAUSAL UNITS ({liveAtlas ? "LIVE" : "CLUTTER BENCH"})</span>
                <small>Correlation ≠ Causation</small>
              </div>
              <div className="rail-list">
                {atlasPoints
                  .filter((p) => p.flipped || p.absDeltaLift > 0.05)
                  .sort((a, b) => b.absDeltaLift - a.absDeltaLift)
                  .slice(0, 12)
                  .map((p) => {
                    const ablated = `${p.layer}:${p.index}` in interventions;
                    return (
                      <div key={`${p.layer}:${p.index}`} className={`rail-item ${ablated ? "ablated" : ""}`}>
                        <button
                          type="button"
                          className="rail-name"
                          onClick={() => onSelectNeuron(p.layer, p.index)}
                          title={`${p.outcome} (Δlift ${p.deltaLift.toFixed(2)})`}
                        >
                          <code>{p.code}</code>
                          <span>
                            {p.label} · {p.outcome}
                          </span>
                        </button>
                        <button
                          type="button"
                          className={`rail-ban ${ablated ? "on" : ""}`}
                          onClick={() => onToggleAblate(p.layer, p.index)}
                          title={ablated ? "Restore" : "Silence (= 0.0)"}
                        >
                          <Ban size={11} />
                        </button>
                      </div>
                    );
                  })}
              </div>
            </div>
          </div>
        )}

        {tab === "vision" && step && (
          <div className="vision-strip">
            {/* Lead Specimen: Exact 32x32 RGB input frame fed to SeqVLA */}
            {step.input_frame_rgb_b64 && (
              <div className="vision-group">
                <h4>
                  Model Input (32×32 · Δ {((step.frame_pixel_delta ?? 0) * 100).toFixed(1)}%)
                </h4>
                <div className="specimen-row">
                  <div className="specimen-tile model-eye-tile">
                    <ModelEyeCanvas b64={step.input_frame_rgb_b64} size={76} />
                    <span>2D RGB · No Arm</span>
                  </div>
                </div>
              </div>
            )}

            <div className="vision-group">
              <h4>Causal Per-Word Cross-Attention (Step {stepIndex + 1})</h4>
              <div className="specimen-row">
                {step.tokens.map((tok, i) => (
                  <AttnSpecimen
                    key={`${tok.word}-${i}`}
                    grid={tok.attention_map}
                    title={`“${tok.word}”`}
                    meta={`${Math.round(tok.weight * 100)}%`}
                    ink="#C84B24"
                    contrastGamma={visionGamma}
                  />
                ))}
              </div>
            </div>

            <div className="vision-group">
              <h4>Specialized Heads (Color vs. Shape)</h4>
              <div className="specimen-row">
                {step.head_attention_maps.map((grid, idx) => (
                  <AttnSpecimen
                    key={idx}
                    grid={grid}
                    title={idx === 0 ? "H1 · Color" : "H2 · Shape"}
                    ink={idx === 0 ? "#28598A" : "#B47412"}
                    contrastGamma={visionGamma}
                  />
                ))}
              </div>
            </div>

            <div className="vision-group wide">
              <h4>Conv1 Patch Encoders (8 × 16×16)</h4>
              <div className="filter-row">
                {step.vision_maps.map((grid, idx) => (
                  <FeatureMapTile key={idx} grid={grid} label={`F${idx + 1}`} />
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
