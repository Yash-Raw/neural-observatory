import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts/core";
import { HeatmapChart, LineChart } from "echarts/charts";
import {
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import { ArrowDownUp, Ban, RotateCcw } from "lucide-react";
import type { EpisodeResponse, EpisodeStep, NeuronLayer, PhaseName, SelectedNeuron } from "../types";

echarts.use([
  HeatmapChart,
  LineChart,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapComponent,
  CanvasRenderer,
]);

type WorkbenchTab = "waterfall" | "telemetry" | "vision";
type RasterLayer = "hidden_2" | "hidden_1" | "fusion";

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
        // Warm paper (#F4F1EA) -> Prussian blue (#28598A) -> Deep carbon (#141413)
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

function AttnSpecimen({ grid, title, meta, ink }: { grid: number[][]; title: string; meta?: string; ink: string }) {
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
            const norm = Math.pow(v / max, 1.25);
            return (
              <div
                key={`${r}-${c}`}
                title={`Patch (${c},${r}): ${(v * 100).toFixed(1)}%`}
                style={{ background: ink, opacity: 0.06 + norm * 0.94 }}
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
  step: EpisodeStep | null;
  stepIndex: number;
  onSelectStep: (idx: number) => void;
  selectedNeuron: SelectedNeuron | null;
  onSelectNeuron: (layer: NeuronLayer, index: number) => void;
  interventions: Record<string, number>;
  onToggleAblate: (layer: "hidden_1" | "hidden_2", index: number) => void;
  onClearInterventions: () => void;
};

export default function SequenceWorkbench({
  episode,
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

  // ECharts Option 1: Waterfall Activation Heatmap
  const waterfallOption = useMemo<echarts.EChartsCoreOption>(() => {
    if (!episode || sortedRows.length === 0) return {};
    const xLabels = episode.steps.map((s, t) => `t${t + 1} · ${PHASE_SHORT[s.phase]}`);
    // ECharts renders y=0 at bottom, so reverse rows so earliest-peaking neuron is at TOP!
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
    const colors = isSigned
      ? ["#B8333D", "#E8B4B8", "#F7F5F0", "#9AB6CF", "#28598A"]
      : ["#F8F6F1", "#E7E1D4", "#98B6CE", "#28598A", "#C84B24"];

    return {
      animation: false,
      grid: { left: 196, right: 24, top: 14, bottom: 32 },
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
          return `<b>${row.code}</b> (${row.label})<br/>Step ${xIdx + 1} · ${st.phase}<br/>Activation: <b>${val.toFixed(3)}</b>`;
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
        show: false,
        min: isSigned ? -Math.max(Math.abs(minVal), maxVal) : 0,
        max: maxVal,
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

  // ECharts Option 2: Synchronized Motor & 3D Altitude Telemetry
  const telemetryOption = useMemo<echarts.EChartsCoreOption>(() => {
    if (!episode) return {};
    const xLabels = episode.steps.map((s, t) => `t${t + 1} · ${PHASE_SHORT[s.phase]}`);
    const armZ = episode.steps.map((s) => Number(s.arm.z.toFixed(3)));
    const grip = episode.steps.map((s) => Number(s.arm.gripper.toFixed(3)));
    const dx = episode.steps.map((s) => Number(s.delta.dx.toFixed(3)));
    const dy = episode.steps.map((s) => Number(s.delta.dy.toFixed(3)));
    const dz = episode.steps.map((s) => Number(s.delta.dz.toFixed(3)));
    const cupLift = episode.steps.map((s) => {
      const lifted = Math.max(0, ...s.objects.map((o) => o.z_lift ?? 0));
      return Number(lifted.toFixed(3));
    });

    return {
      animation: false,
      grid: { left: 48, right: 24, top: 34, bottom: 30 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#141413",
        borderColor: "#141413",
        textStyle: { color: "#F7F6F2", fontFamily: "IBM Plex Mono, monospace", fontSize: 11 },
      },
      legend: {
        top: 4,
        left: 44,
        textStyle: { color: "#52504B", fontFamily: "IBM Plex Sans, sans-serif", fontSize: 11 },
        itemWidth: 14,
        itemHeight: 3,
      },
      xAxis: {
        type: "category",
        data: xLabels,
        axisLine: { lineStyle: { color: "#DDD9CF" } },
        axisLabel: { color: "#52504B", fontFamily: "IBM Plex Mono, monospace", fontSize: 10 },
      },
      yAxis: {
        type: "value",
        min: -1.05,
        max: 1.05,
        splitLine: { lineStyle: { color: "#EFECE5" } },
        axisLabel: { color: "#6E6B64", fontFamily: "IBM Plex Mono, monospace", fontSize: 10 },
      },
      series: [
        {
          name: "Arm Z (Altitude)",
          type: "line",
          data: armZ,
          smooth: 0.2,
          symbolSize: 5,
          lineStyle: { width: 2.2, color: "#141413" },
          itemStyle: { color: "#141413" },
          markLine: {
            silent: true,
            symbol: "none",
            animation: false,
            lineStyle: { color: "#C84B24", width: 2, type: "solid" },
            data: [{ xAxis: xLabels[stepIndex] }],
          },
        },
        {
          name: "Cup Lift",
          type: "line",
          data: cupLift,
          smooth: 0.2,
          areaStyle: { color: "rgba(26, 107, 92, 0.12)" },
          lineStyle: { width: 2, color: "#1A6B5C" },
          itemStyle: { color: "#1A6B5C" },
        },
        {
          name: "Gripper Width",
          type: "line",
          data: grip,
          smooth: 0.2,
          lineStyle: { width: 1.8, color: "#B47412", type: "dashed" },
          itemStyle: { color: "#B47412" },
        },
        {
          name: "ΔX Steer",
          type: "line",
          data: dx,
          smooth: 0.2,
          lineStyle: { width: 1.5, color: "#28598A" },
          itemStyle: { color: "#28598A" },
        },
        {
          name: "ΔY Depth",
          type: "line",
          data: dy,
          smooth: 0.2,
          lineStyle: { width: 1.5, color: "#7B618C" },
          itemStyle: { color: "#7B618C" },
        },
        {
          name: "ΔZ Command",
          type: "line",
          data: dz,
          smooth: 0.2,
          lineStyle: { width: 1.6, color: "#C84B24" },
          itemStyle: { color: "#C84B24" },
        },
      ],
    };
  }, [episode, stepIndex]);

  if (!episode) return null;

  const isPolicyLayer = layer === "hidden_1" || layer === "hidden_2";
  const ablatedKeys = Object.keys(interventions);
  const displayRowsReversed = [...sortedRows].reverse();

  return (
    <div className="workbench-inner">
      <div className="workbench-bar">
        <div className="wb-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            className={tab === "waterfall" ? "active" : ""}
            onClick={() => setTab("waterfall")}
          >
            <span className="pane-index">03</span> Sequence Neuron Waterfall
          </button>
          <button
            type="button"
            role="tab"
            className={tab === "telemetry" ? "active" : ""}
            onClick={() => setTab("telemetry")}
          >
            Motor &amp; Altitude Telemetry
          </button>
          <button
            type="button"
            role="tab"
            className={tab === "vision" ? "active" : ""}
            onClick={() => setTab("vision")}
          >
            Vision Patches &amp; Cross-Attention
          </button>
        </div>

        <div className="wb-controls">
          {tab === "waterfall" && (
            <>
              <div className="seg-group" role="group" aria-label="Neuron layer">
                <button type="button" className={layer === "hidden_2" ? "active" : ""} onClick={() => setLayer("hidden_2")}>
                  Layer 2 (16)
                </button>
                <button type="button" className={layer === "hidden_1" ? "active" : ""} onClick={() => setLayer("hidden_1")}>
                  Layer 1 (24)
                </button>
                <button type="button" className={layer === "fusion" ? "active" : ""} onClick={() => setLayer("fusion")}>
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
                height={layer === "hidden_2" ? 268 : 340}
                onClick={(params) => {
                  const val = params.value as [number, number, number] | undefined;
                  if (!val) return;
                  const [xIdx, yIdx] = val;
                  onSelectStep(xIdx);
                  const row = displayRowsReversed[yIdx];
                  if (row && isPolicyLayer) {
                    onSelectNeuron(layer, row.idx);
                  }
                }}
              />
            </div>

            {/* Precision Side Rail for 1-Click Causal Knockout Experiments */}
            {isPolicyLayer && (
              <div className="knockout-rail">
                <div className="rail-head">
                  <span>CAUSAL KNOCKOUT</span>
                  <small>Click ⊘ to silence</small>
                </div>
                <div className="rail-list">
                  {sortedRows
                    .filter((r) => r.maxAbs > 0.05)
                    .slice(0, 12)
                    .map((r) => {
                      const ablated = `${layer}:${r.idx}` in interventions;
                      const isSel = selectedNeuron?.layer === layer && selectedNeuron.index === r.idx;
                      return (
                        <div key={r.idx} className={`rail-item ${ablated ? "ablated" : ""} ${isSel ? "sel" : ""}`}>
                          <button
                            type="button"
                            className="rail-name"
                            onClick={() => onSelectNeuron(layer, r.idx)}
                            title="Inspect exact math & sparkline"
                          >
                            <code>{r.code}</code>
                            <span>{r.label}</span>
                          </button>
                          <button
                            type="button"
                            className={`rail-ban ${ablated ? "on" : ""}`}
                            onClick={() => onToggleAblate(layer, r.idx)}
                            title={ablated ? "Restore neuron" : "Silence neuron (= 0.0) & re-run 3D robot"}
                          >
                            <Ban size={11} />
                          </button>
                        </div>
                      );
                    })}
                </div>
              </div>
            )}
          </div>
        )}

        {tab === "telemetry" && (
          <div className="telemetry-wrap">
            <EChartCanvas
              option={telemetryOption}
              height={268}
              onClick={(params) => {
                if (typeof params.dataIndex === "number") {
                  onSelectStep(params.dataIndex);
                }
              }}
            />
          </div>
        )}

        {tab === "vision" && step && (
          <div className="vision-strip">
            <div className="vision-group">
              <h4>Per-Word Cross-Attention (Step {stepIndex + 1})</h4>
              <div className="specimen-row">
                {step.tokens.map((tok, i) => (
                  <AttnSpecimen
                    key={`${tok.word}-${i}`}
                    grid={tok.attention_map}
                    title={`“${tok.word}”`}
                    meta={`${Math.round(tok.weight * 100)}%`}
                    ink="#C84B24"
                  />
                ))}
              </div>
            </div>

            <div className="vision-group">
              <h4>Multi-Head Cross-Attention</h4>
              <div className="specimen-row">
                {step.head_attention_maps.map((grid, idx) => (
                  <AttnSpecimen
                    key={idx}
                    grid={grid}
                    title={`Head ${idx + 1}`}
                    ink={idx === 0 ? "#28598A" : "#B47412"}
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
