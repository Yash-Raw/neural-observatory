import type {
  CausalEffect,
  EdgeLink,
  EpisodeOutcome,
  EpisodeResponse,
  EpisodeStep,
  NeuronContribution,
  NeuronDetail,
  NeuronLayer,
  ObjectColor,
  ObjectShape,
  PerturbationSpec,
  PhaseName,
  SceneObject,
  TokenInfo,
} from "../types";

const IMAGE_SIZE = 32;
const GRID_SIZE = 8;
const MAX_TOKENS = 8;
const NUM_HEADS = 2;
const LEAKY_SLOPE = 0.01;
const POE_TEMP = 2.0;

const ACTION_NAMES: ("PICK" | "PUSH" | "HOLD")[] = ["PICK", "PUSH", "HOLD"];
const PHASE_NAMES: PhaseName[] = [
  "HOLD",
  "NAVIGATE",
  "DESCEND",
  "GRASP",
  "LIFT",
  "PUSH_SLIDE",
  "DONE",
];
const MOTOR_NAMES = [
  "ΔX (Left/Right)",
  "ΔY (Back/Front)",
  "ΔZ (Down/Up)",
  "Gripper Width",
];
const COLOR_SET = new Set(["red", "blue", "green", "yellow"]);
const SHAPE_SET = new Set(["cup", "block", "bowl"]);
const GATED_LAYERS = new Set<NeuronLayer>(["fusion", "hidden_1", "hidden_2"]);
const DEFAULT_ARM_STATE = [0.5, 0.84, 0.78, 0.9, 0.0];

const GRIPPER_BY_SHAPE: Record<ObjectShape, number> = {
  cup: 0.22,
  block: 0.36,
  bowl: 0.54,
};

const GRASP_Z_BY_SHAPE: Record<ObjectShape, number> = {
  cup: 0.22,
  block: 0.2,
  bowl: 0.24,
};

const VOCAB = [
  "<pad>",
  "<unk>",
  "pick",
  "push",
  "hold",
  "red",
  "blue",
  "green",
  "yellow",
  "cup",
  "block",
  "bowl",
];
const TOKEN_TO_ID: Record<string, number> = Object.fromEntries(
  VOCAB.map((tok, idx) => [tok, idx])
);

const SYNONYMS: Record<string, string> = {
  grab: "pick",
  take: "pick",
  lift: "pick",
  get: "pick",
  fetch: "pick",
  pickup: "pick",
  grasp: "pick",
  slide: "push",
  move: "push",
  nudge: "push",
  shove: "push",
  wait: "hold",
  stop: "hold",
  idle: "hold",
  pause: "hold",
  stay: "hold",
  crimson: "red",
  scarlet: "red",
  ruby: "red",
  navy: "blue",
  cobalt: "blue",
  azure: "blue",
  emerald: "green",
  lime: "green",
  mint: "green",
  gold: "yellow",
  amber: "yellow",
  mug: "cup",
  glass: "cup",
  tumbler: "cup",
  coffee: "cup",
  cube: "block",
  box: "block",
  brick: "block",
  dish: "bowl",
  plate: "bowl",
};

const STOPWORDS = new Set([
  "the",
  "a",
  "an",
  "to",
  "on",
  "at",
  "in",
  "up",
  "of",
  "table",
  "desk",
  "please",
  "robot",
  "arm",
  "go",
  "and",
  "that",
  "this",
  "my",
  "from",
]);

const COLOR_RGB: Record<ObjectColor, [number, number, number]> = {
  red: [0.88, 0.17, 0.19],
  blue: [0.18, 0.44, 0.9],
  green: [0.16, 0.72, 0.38],
  yellow: [0.92, 0.76, 0.16],
};

const TABLE_STYLE_0 = {
  top: [0.52, 0.37, 0.25] as const,
  bot: [0.36, 0.24, 0.16] as const,
};

type BundleWeights = {
  attn_scale: number[];
  grid_x: number[][][][];
  grid_y: number[][][][];
  "vision_conv1.weight": number[][][][];
  "vision_conv1.bias": number[];
  "vision_conv2.weight": number[][][][];
  "vision_conv2.bias": number[];
  "visual_key.weight": number[][][][];
  "visual_key.bias": number[];
  "visual_val.weight": number[][][][];
  "visual_val.bias": number[];
  "lang_embed.weight": number[][];
  "lang_attn.weight": number[][];
  "lang_attn.bias": number[];
  "lang_visual_query.weight": number[][];
  "lang_visual_query.bias": number[];
  "lang_policy_proj.weight": number[][];
  "lang_policy_proj.bias": number[];
  "policy_hidden_1.weight": number[][];
  "policy_hidden_1.bias": number[];
  "policy_hidden_2.weight": number[][];
  "policy_hidden_2.bias": number[];
  "phase_head.weight": number[][];
  "phase_head.bias": number[];
  "motor_head.weight": number[][];
  "motor_head.bias": number[];
  "action_type_head.weight": number[][];
  "action_type_head.bias": number[];
  "pose_head.weight": number[][];
  "pose_head.bias": number[];
};

type BundleLabels = {
  fusion: string[];
  hidden_1: string[];
  hidden_2: string[];
  categories?: {
    fusion: string[];
    hidden_1: string[];
    hidden_2: string[];
  };
  correlations?: {
    fusion: (number | null)[];
    hidden_1: (number | null)[];
    hidden_2: (number | null)[];
  };
  causal_effects?: {
    fusion: (CausalEffect | null)[];
    hidden_1: (CausalEffect | null)[];
    hidden_2: (CausalEffect | null)[];
  };
};

export type SeqVlaBundle = {
  format: string;
  param_count: number;
  weights: BundleWeights;
  labels: BundleLabels;
};

type StepCache = {
  fusion_raw: number[];
  hidden_1: number[];
  hidden_2: number[];
  phase_head: number[];
  motor_head: number[];
  action_head: number[];
  tok_lang_contrib: number[][];
  tok_words: string[];
};

type CachedEpisode = {
  stepCaches: StepCache[];
  interventions: Record<string, number>;
};

type FrozenVisionCache = {
  attendedVisual: number[];
  attendedX: number;
  attendedY: number;
  matchConf: number;
};

export type EpisodeRunOptions = {
  startArm?: number[];
  perturbations?: PerturbationSpec[];
  openLoopFrozenVision?: boolean;
};

const EPISODE_CACHE = new Map<number, CachedEpisode>();
let NEXT_EPISODE_ID = 1000;
let BUNDLE_PROMISE: Promise<SeqVlaBundle> | null = null;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function nz(v: number): number {
  return Math.abs(v) < 5e-4 ? 0.0 : v;
}

function roundTo(v: number, decimals: number): number {
  const f = 10 ** decimals;
  const r = Math.round(v * f) / f;
  return Object.is(r, -0) ? 0 : r;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function softplus(x: number): number {
  if (x > 20) return x;
  return Math.log1p(Math.exp(x));
}

function leakyRelu(x: number): number {
  return x >= 0 ? x : LEAKY_SLOPE * x;
}

function softmax(arr: number[]): number[] {
  let maxV = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > maxV) maxV = arr[i];
  }
  const exps = new Array<number>(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    const e = Math.exp(arr[i] - maxV);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < arr.length; i++) {
    exps[i] /= sum;
  }
  return exps;
}

function argmax(arr: number[]): number {
  let bestIdx = 0;
  let bestVal = arr[0];
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > bestVal) {
      bestVal = arr[i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

function linear(x: number[], weight: number[][], bias: number[]): number[] {
  const out = new Array<number>(weight.length);
  for (let o = 0; o < weight.length; o++) {
    const row = weight[o];
    let acc = bias[o];
    for (let i = 0; i < row.length; i++) {
      acc += row[i] * x[i];
    }
    out[o] = acc;
  }
  return out;
}

function conv2d(
  input: number[][][],
  weight: number[][][][],
  bias: number[],
  padding: number
): number[][][] {
  const cOut = weight.length;
  const cIn = input.length;
  const h = input[0].length;
  const w = input[0][0].length;
  const k = weight[0][0].length;
  const out: number[][][] = new Array(cOut);

  for (let oc = 0; oc < cOut; oc++) {
    const oGrid: number[][] = new Array(h);
    const bVal = bias[oc];
    const wOc = weight[oc];
    for (let y = 0; y < h; y++) {
      const row = new Array<number>(w);
      for (let x = 0; x < w; x++) {
        let sum = bVal;
        for (let ic = 0; ic < cIn; ic++) {
          const inPlane = input[ic];
          const wIc = wOc[ic];
          for (let ky = 0; ky < k; ky++) {
            const iy = y + ky - padding;
            if (iy < 0 || iy >= h) continue;
            const inRow = inPlane[iy];
            const wRow = wIc[ky];
            for (let kx = 0; kx < k; kx++) {
              const ix = x + kx - padding;
              if (ix < 0 || ix >= w) continue;
              sum += inRow[ix] * wRow[kx];
            }
          }
        }
        row[x] = sum;
      }
      oGrid[y] = row;
    }
    out[oc] = oGrid;
  }
  return out;
}

function reluMaxPool2x2(input: number[][][]): number[][][] {
  const c = input.length;
  const h = input[0].length;
  const w = input[0][0].length;
  const oh = h >> 1;
  const ow = w >> 1;
  const out: number[][][] = new Array(c);
  for (let ch = 0; ch < c; ch++) {
    const plane = input[ch];
    const oPlane: number[][] = new Array(oh);
    for (let y = 0; y < oh; y++) {
      const r0 = plane[y * 2];
      const r1 = plane[y * 2 + 1];
      const oRow = new Array<number>(ow);
      for (let x = 0; x < ow; x++) {
        const x0 = x * 2;
        const x1 = x0 + 1;
        const v00 = r0[x0] > 0 ? r0[x0] : 0;
        const v01 = r0[x1] > 0 ? r0[x1] : 0;
        const v10 = r1[x0] > 0 ? r1[x0] : 0;
        const v11 = r1[x1] > 0 ? r1[x1] : 0;
        oRow[x] = Math.max(v00, v01, v10, v11);
      }
      oPlane[y] = oRow;
    }
    out[ch] = oPlane;
  }
  return out;
}

function applyInterventions(
  vec: number[],
  layerName: string,
  interventions: Record<string, number>
): number[] {
  const prefix = `${layerName}:`;
  let out: number[] | null = null;
  for (const [key, val] of Object.entries(interventions)) {
    if (!key.startsWith(prefix)) continue;
    const rawIdx = key.slice(prefix.length);
    if (!/^[0-9]+$/.test(rawIdx)) continue;
    const idx = Number(rawIdx);
    const fval = Number(val);
    if (Number.isInteger(idx) && idx >= 0 && idx < vec.length && Number.isFinite(fval)) {
      if (out === null) out = vec.slice();
      out[idx] = fval;
    }
  }
  return out ?? vec;
}

function encodeRgbFrameB64(frameChw: number[][][]): string {
  const bytes = new Uint8Array(IMAGE_SIZE * IMAGE_SIZE * 3);
  let p = 0;
  for (let y = 0; y < IMAGE_SIZE; y++) {
    for (let x = 0; x < IMAGE_SIZE; x++) {
      bytes[p++] = clamp(Math.round(frameChw[0][y][x] * 255), 0, 255);
      bytes[p++] = clamp(Math.round(frameChw[1][y][x] * 255), 0, 255);
      bytes[p++] = clamp(Math.round(frameChw[2][y][x] * 255), 0, 255);
    }
  }
  let bin = "";
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin);
}

function maxFrameDelta(curr: number[][][], prev: number[][][] | null): number {
  if (!prev) return 0.0;
  let maxD = 0.0;
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < IMAGE_SIZE; y++) {
      for (let x = 0; x < IMAGE_SIZE; x++) {
        const d = Math.abs(curr[c][y][x] - prev[c][y][x]);
        if (d > maxD) maxD = d;
      }
    }
  }
  return roundTo(maxD, 4);
}

export function tokenizePrompt(prompt: string): {
  tokenIds: number[];
  displayWords: string[];
  canonicalWords: string[];
} {
  const rawWords = prompt.toLowerCase().match(/[a-zA-Z0-9]+/g) ?? [];
  const displayWords: string[] = [];
  const canonicalWords: string[] = [];
  const tokenIds: number[] = [];

  for (const word of rawWords) {
    if (STOPWORDS.has(word)) continue;
    const canon = SYNONYMS[word] ?? word;
    const tid = TOKEN_TO_ID[canon] ?? TOKEN_TO_ID["<unk>"];
    displayWords.push(word);
    canonicalWords.push(canon in TOKEN_TO_ID ? canon : "<unk>");
    tokenIds.push(tid);
    if (tokenIds.length >= MAX_TOKENS) break;
  }

  if (tokenIds.length === 0) {
    displayWords.push("hold");
    canonicalWords.push("hold");
    tokenIds.push(TOKEN_TO_ID["hold"]);
  }

  while (tokenIds.length < MAX_TOKENS) {
    tokenIds.push(TOKEN_TO_ID["<pad>"]);
  }

  return { tokenIds, displayWords, canonicalWords };
}

function parsePromptIntent(canonicalWords: string[]): {
  verb: string | null;
  color: string | null;
  shape: string | null;
} {
  const verb =
    canonicalWords.find((w) => w === "pick" || w === "push" || w === "hold") ?? null;
  const color = canonicalWords.find((w) => COLOR_SET.has(w)) ?? null;
  const shape = canonicalWords.find((w) => SHAPE_SET.has(w)) ?? null;
  return { verb, color, shape };
}

function objectMatchesPrompt(
  obj: SceneObject,
  targetColor: string | null,
  targetShape: string | null
): boolean {
  if (targetColor !== null && obj.color !== targetColor) return false;
  if (targetShape !== null && obj.shape !== targetShape) return false;
  return true;
}

function targetNounPhrase(displayWords: string[], canonicalWords: string[]): string {
  const nouns: string[] = [];
  const len = Math.min(displayWords.length, canonicalWords.length);
  for (let i = 0; i < len; i++) {
    const cw = canonicalWords[i];
    if (cw !== "pick" && cw !== "push" && cw !== "hold") {
      nouns.push(displayWords[i]);
    }
  }
  if (nouns.length > 0) return nouns.slice(0, 3).join(" ");
  return displayWords.length > 0 ? displayWords.slice(0, 3).join(" ") : "target";
}

function gripperStateText(g: number): string {
  if (g < 0.45) return "jaws closed";
  if (g > 0.65) return "jaws open";
  return "jaws partial";
}

function renderTabletopClean(objects: SceneObject[]): number[][][] {
  const h = IMAGE_SIZE;
  const w = IMAGE_SIZE;
  const { top, bot } = TABLE_STYLE_0;
  const wallCut = 0.14;

  const img = new Float32Array(h * w * 3);
  for (let y = 0; y < h; y++) {
    const ny = (y + 0.5) / h;
    const isWall = ny < wallCut;
    const grad = clamp((ny - wallCut) / (1.0 - wallCut), 0.0, 1.0);
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 3;
      for (let c = 0; c < 3; c++) {
        img[idx + c] = isWall
          ? bot[c] * 0.52
          : (1.0 - grad) * bot[c] * 0.75 + grad * (top[c] * 0.85 + bot[c] * 0.15);
      }
    }
  }

  const sorted = objects.slice().sort((a, b) => {
    const al = (a.z_lift ?? 0) > 0.01 ? 1 : 0;
    const bl = (b.z_lift ?? 0) > 0.01 ? 1 : 0;
    if (al !== bl) return al - bl;
    return a.y - b.y;
  });

  for (const obj of sorted) {
    const rgb = COLOR_RGB[obj.color];
    const lift = clamp(obj.z_lift ?? 0.0, 0.0, 0.8);
    const cx = obj.x * w;
    const cyBase = obj.y * h;
    const rBase = obj.scale * w;

    const shX = cx + 1.0 + lift * 2.5;
    const shY = cyBase + rBase * 0.65 + lift * 1.4;
    const shSpread = 1.0 + lift * 0.35;
    const shScale = 0.35 * Math.max(0.35, 1.0 - lift * 0.7);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dx = (x - shX) / (rBase * 1.15 * shSpread);
        const dy = (y - shY) / (rBase * 0.45 * shSpread);
        const shadow = Math.exp(-(dx * dx + dy * dy) * 2.2) * shScale;
        const idx = (y * w + x) * 3;
        img[idx] *= 1.0 - shadow;
        img[idx + 1] *= 1.0 - shadow;
        img[idx + 2] *= 1.0 - shadow;
      }
    }

    const cy = cyBase - lift * 3.8;
    const r = rBase * (1.0 + lift * 0.14);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 3;
        if (obj.shape === "cup") {
          const inBody =
            Math.abs(x - cx) <= r * 0.72 &&
            y >= cy - r * 0.65 &&
            y <= cy + r * 0.82;
          const botEll =
            ((x - cx) / (r * 0.72)) ** 2 +
              ((y - (cy + r * 0.68)) / (r * 0.32)) ** 2 <=
            1.0;
          const bodyMask = inBody || botEll;
          if (bodyMask) {
            const shadeX = clamp(
              1.05 - 0.35 * ((x - cx) / Math.max(1.0, r * 0.72)),
              0.62,
              1.18
            );
            img[idx] = rgb[0] * shadeX;
            img[idx + 1] = rgb[1] * shadeX;
            img[idx + 2] = rgb[2] * shadeX;
          } else {
            const side = obj.x < 0.78 ? 1.0 : -1.0;
            const hx = cx + side * r * 0.78;
            const handleR =
              ((x - hx) / (r * 0.38)) ** 2 +
              ((y - (cy + r * 0.05)) / (r * 0.45)) ** 2;
            if (handleR <= 1.0 && handleR >= 0.32) {
              img[idx] = rgb[0] * 0.88;
              img[idx + 1] = rgb[1] * 0.88;
              img[idx + 2] = rgb[2] * 0.88;
            }
          }
          const rimOuter =
            ((x - cx) / (r * 0.72)) ** 2 +
              ((y - (cy - r * 0.65)) / (r * 0.3)) ** 2 <=
            1.0;
          const rimInner =
            ((x - cx) / (r * 0.5)) ** 2 +
              ((y - (cy - r * 0.65)) / (r * 0.19)) ** 2 <=
            1.0;
          if (rimOuter) {
            img[idx] = clamp(rgb[0] * 1.18, 0.0, 1.0);
            img[idx + 1] = clamp(rgb[1] * 1.18, 0.0, 1.0);
            img[idx + 2] = clamp(rgb[2] * 1.18, 0.0, 1.0);
          }
          if (rimInner) {
            img[idx] = rgb[0] * 0.32;
            img[idx + 1] = rgb[1] * 0.32;
            img[idx + 2] = rgb[2] * 0.32;
          }
        } else if (obj.shape === "block") {
          const half = r * 0.85;
          const faceMask =
            Math.abs(x - cx) <= half &&
            y >= cy - half * 0.45 &&
            y <= cy + half * 0.95;
          const topMask =
            y >= cy - half * 0.95 &&
            y < cy - half * 0.45 &&
            Math.abs(x - cx + (y - (cy - half * 0.45)) * 0.25) <= half;
          if (faceMask) {
            const sg = x > cx + half * 0.35 ? 0.76 : 1.0;
            img[idx] = rgb[0] * sg;
            img[idx + 1] = rgb[1] * sg;
            img[idx + 2] = rgb[2] * sg;
          }
          if (topMask) {
            img[idx] = clamp(rgb[0] * 1.22, 0.0, 1.0);
            img[idx + 1] = clamp(rgb[1] * 1.22, 0.0, 1.0);
            img[idx + 2] = clamp(rgb[2] * 1.22, 0.0, 1.0);
          }
        } else {
          const outer =
            ((x - cx) / (r * 1.15)) ** 2 +
              ((y - (cy + r * 0.05)) / (r * 0.62)) ** 2 <=
            1.0;
          const upperCut = y >= cy - r * 0.32;
          const rim =
            ((x - cx) / (r * 1.15)) ** 2 +
              ((y - (cy - r * 0.28)) / (r * 0.32)) ** 2 <=
            1.0;
          const cavity =
            ((x - cx) / (r * 0.85)) ** 2 +
              ((y - (cy - r * 0.26)) / (r * 0.22)) ** 2 <=
            1.0;
          if (outer && upperCut) {
            img[idx] = rgb[0] * 0.9;
            img[idx + 1] = rgb[1] * 0.9;
            img[idx + 2] = rgb[2] * 0.9;
          }
          if (rim) {
            img[idx] = clamp(rgb[0] * 1.15, 0.0, 1.0);
            img[idx + 1] = clamp(rgb[1] * 1.15, 0.0, 1.0);
            img[idx + 2] = clamp(rgb[2] * 1.15, 0.0, 1.0);
          }
          if (cavity) {
            img[idx] = rgb[0] * 0.38;
            img[idx + 1] = rgb[1] * 0.38;
            img[idx + 2] = rgb[2] * 0.38;
          }
        }
      }
    }
  }

  const chw: number[][][] = [
    Array.from({ length: h }, () => new Array<number>(w)),
    Array.from({ length: h }, () => new Array<number>(w)),
    Array.from({ length: h }, () => new Array<number>(w)),
  ];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 3;
      chw[0][y][x] = clamp(img[idx], 0.0, 1.0);
      chw[1][y][x] = clamp(img[idx + 1], 0.0, 1.0);
      chw[2][y][x] = clamp(img[idx + 2], 0.0, 1.0);
    }
  }
  return chw;
}

function forwardStep(
  weights: BundleWeights,
  imageChw: number[][][],
  tokenIds: number[],
  displayWords: string[],
  armState: number[],
  interventions: Record<string, number>,
  frozenVision: FrozenVisionCache | null = null
) {
  // 1. Vision Encoder -> (8, 16, 16) then (16, 8, 8)
  const v1 = reluMaxPool2x2(
    conv2d(imageChw, weights["vision_conv1.weight"], weights["vision_conv1.bias"], 1)
  );
  const v2 = reluMaxPool2x2(
    conv2d(v1, weights["vision_conv2.weight"], weights["vision_conv2.bias"], 2)
  );
  const vKeys = conv2d(v2, weights["visual_key.weight"], weights["visual_key.bias"], 0);
  const vVals = conv2d(v2, weights["visual_val.weight"], weights["visual_val.bias"], 0);

  // 2. Language Encoder
  const emb = tokenIds.map((tid) => weights["lang_embed.weight"][tid]);
  const rawScores = emb.map((e, t) =>
    tokenIds[t] === 0
      ? -1e9
      : linear(e, weights["lang_attn.weight"], weights["lang_attn.bias"])[0]
  );
  const tokWeights = softmax(rawScores);
  const langVec = new Array<number>(16).fill(0);
  for (let t = 0; t < tokenIds.length; t++) {
    const wt = tokWeights[t];
    const e = emb[t];
    for (let d = 0; d < 16; d++) {
      langVec[d] += wt * e[d];
    }
  }

  // Exact per-word additive contribution to pre-tanh lang_policy (T x 5)
  const lpW = weights["lang_policy_proj.weight"];
  const tokLangContrib: number[][] = emb.map((e, t) => {
    const wt = tokWeights[t];
    return lpW.map((row) => {
      let dot = 0;
      for (let d = 0; d < 16; d++) dot += row[d] * e[d];
      return dot * wt;
    });
  });

  // 3. Causal Per-Token Multi-Head Cross-Attention (2 heads, 1/sqrt(8) everywhere)
  const scales = weights.attn_scale.map(softplus);
  const invSqrt8 = 1.0 / Math.sqrt(8.0);
  const nCells = GRID_SIZE * GRID_SIZE;

  const tokHeadLogits: number[][][] = new Array(tokenIds.length);
  const tokHeadAttn: number[][][] = new Array(tokenIds.length);
  const tokenAttnFlat: number[][] = new Array(tokenIds.length);
  const tokenAttnMaps: number[][][] = new Array(tokenIds.length);

  for (let t = 0; t < tokenIds.length; t++) {
    const tq = linear(
      emb[t],
      weights["lang_visual_query.weight"],
      weights["lang_visual_query.bias"]
    );
    const hLogits: number[][] = new Array(NUM_HEADS);
    const hProbs: number[][] = new Array(NUM_HEADS);
    for (let h = 0; h < NUM_HEADS; h++) {
      const logits64 = new Array<number>(nCells);
      for (let y = 0; y < GRID_SIZE; y++) {
        for (let x = 0; x < GRID_SIZE; x++) {
          let dot = 0;
          for (let d = 0; d < 8; d++) {
            const kCh = h * 8 + d;
            dot += vKeys[kCh][y][x] * tq[kCh];
          }
          logits64[y * GRID_SIZE + x] = dot * invSqrt8 * scales[h];
        }
      }
      hLogits[h] = logits64;
      hProbs[h] = softmax(logits64);
    }
    tokHeadLogits[t] = hLogits;
    tokHeadAttn[t] = hProbs;

    const mean64 = new Array<number>(nCells);
    for (let p = 0; p < nCells; p++) {
      mean64[p] = 0.5 * (hProbs[0][p] + hProbs[1][p]);
    }
    tokenAttnFlat[t] = mean64;
    tokenAttnMaps[t] = Array.from({ length: GRID_SIZE }, (_, y) =>
      mean64.slice(y * GRID_SIZE, (y + 1) * GRID_SIZE)
    );
  }

  // Causal Product-of-Experts per head (head_attn)
  const headAttnMaps: number[][][] = new Array(NUM_HEADS);
  for (let h = 0; h < NUM_HEADS; h++) {
    const logPoe = new Array<number>(nCells).fill(0);
    for (let t = 0; t < tokenIds.length; t++) {
      const wt = tokWeights[t];
      const hp = tokHeadAttn[t][h];
      for (let p = 0; p < nCells; p++) {
        logPoe[p] += wt * Math.log(Math.max(1e-7, hp[p]));
      }
    }
    const scaled = logPoe.map((v) => v * POE_TEMP);
    const probs = softmax(scaled);
    headAttnMaps[h] = Array.from({ length: GRID_SIZE }, (_, y) =>
      probs.slice(y * GRID_SIZE, (y + 1) * GRID_SIZE)
    );
  }

  // Combined spatial map = PoE intersection of per-token spatial maps
  const tokLogPoe = new Array<number>(nCells).fill(0);
  for (let t = 0; t < tokenIds.length; t++) {
    const wt = tokWeights[t];
    const tp = tokenAttnFlat[t];
    for (let p = 0; p < nCells; p++) {
      tokLogPoe[p] += wt * Math.log(Math.max(1e-7, tp[p]));
    }
  }
  const combProbs = softmax(tokLogPoe.map((v) => v * POE_TEMP));
  const attnMap: number[][] = Array.from({ length: GRID_SIZE }, (_, y) =>
    combProbs.slice(y * GRID_SIZE, (y + 1) * GRID_SIZE)
  );

  // Attended visual features (12 dims = 2 heads * 6 channels)
  let attendedVisual = new Array<number>(12).fill(0);
  for (let h = 0; h < NUM_HEADS; h++) {
    const hm = headAttnMaps[h];
    for (let c = 0; c < 6; c++) {
      const valPlane = vVals[h * 6 + c];
      let sum = 0;
      for (let y = 0; y < GRID_SIZE; y++) {
        for (let x = 0; x < GRID_SIZE; x++) {
          sum += valPlane[y][x] * hm[y][x];
        }
      }
      attendedVisual[h * 6 + c] = sum;
    }
  }

  let attendedX = 0;
  let attendedY = 0;
  const gx = weights.grid_x[0][0];
  const gy = weights.grid_y[0][0];
  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      attendedX += attnMap[y][x] * gx[y][x];
      attendedY += attnMap[y][x] * gy[y][x];
    }
  }

  // Joint cross-head patch evidence drives match_conf
  let maxJoint = -Infinity;
  for (let p = 0; p < nCells; p++) {
    let h0 = 0;
    let h1 = 0;
    for (let t = 0; t < tokenIds.length; t++) {
      const wt = tokWeights[t];
      h0 += wt * tokHeadLogits[t][0][p];
      h1 += wt * tokHeadLogits[t][1][p];
    }
    const joint = 0.5 * (h0 + h1);
    if (joint > maxJoint) maxJoint = joint;
  }
  let matchConf = sigmoid(maxJoint * 0.5);

  if (frozenVision !== null) {
    attendedVisual = frozenVision.attendedVisual;
    attendedX = frozenVision.attendedX;
    attendedY = frozenVision.attendedY;
    matchConf = frozenVision.matchConf;
  }

  // 4. Fusion (25 dims)
  const langPolicy = linear(
    langVec,
    weights["lang_policy_proj.weight"],
    weights["lang_policy_proj.bias"]
  ).map(Math.tanh);

  const fusionRaw = [
    ...attendedVisual,
    attendedX,
    attendedY,
    matchConf,
    ...langPolicy,
    ...armState,
  ];
  const fusion = applyInterventions(fusionRaw, "fusion", interventions);

  // 5. Policy Layers (25 -> 24 -> 16, LeakyReLU 0.01)
  const h1Pre = linear(
    fusion,
    weights["policy_hidden_1.weight"],
    weights["policy_hidden_1.bias"]
  );
  const h1 = applyInterventions(h1Pre.map(leakyRelu), "hidden_1", interventions);

  const h2Pre = linear(h1, weights["policy_hidden_2.weight"], weights["policy_hidden_2.bias"]);
  const h2 = applyInterventions(h2Pre.map(leakyRelu), "hidden_2", interventions);

  // 6. Output Heads
  const phaseLogits = linear(h2, weights["phase_head.weight"], weights["phase_head.bias"]);
  const motorRaw = linear(h2, weights["motor_head.weight"], weights["motor_head.bias"]);
  const deltaXyz = [
    Math.tanh(motorRaw[0]),
    Math.tanh(motorRaw[1]),
    Math.tanh(motorRaw[2]),
  ];
  const gripper = sigmoid(motorRaw[3]);
  const actionLogits = linear(
    h2,
    weights["action_type_head.weight"],
    weights["action_type_head.bias"]
  );
  const pose = linear(h2, weights["pose_head.weight"], weights["pose_head.bias"]).map(sigmoid);

  return {
    v1,
    tokWeights,
    tokenAttnMaps,
    tokLangContrib,
    headAttnMaps,
    attnMap,
    attendedVisual,
    attendedX,
    attendedY,
    matchConf,
    fusionRaw,
    fusion,
    h1,
    h2,
    phaseLogits,
    motorRaw,
    deltaXyz,
    gripper,
    actionLogits,
    pose,
    inputsCache: {
      fusion_raw: fusionRaw,
      hidden_1: fusion,
      hidden_2: h1,
      phase_head: h2,
      motor_head: h2,
      action_head: h2,
      tok_lang_contrib: tokLangContrib,
      tok_words: displayWords.slice(),
    } as StepCache,
  };
}

function topIncomingEdges(
  weight: number[][],
  inputs: number[],
  k = 4
): EdgeLink[][] {
  // Sort by RAW UNROUNDED |w * x| with deterministic src tie-break BEFORE rounding (strict Python parity)
  return weight.map((row) => {
    const raw = row.map((w, src) => ({ src, rawVal: w * inputs[src] }));
    raw.sort((a, b) => {
      const diff = Math.abs(b.rawVal) - Math.abs(a.rawVal);
      return diff !== 0 ? diff : a.src - b.src;
    });
    return raw.slice(0, k).map((item) => ({
      src: item.src,
      contribution: roundTo(nz(item.rawVal), 4),
    }));
  });
}

function formatSigned(n: number): string {
  const v = nz(n);
  return `${v >= 0 ? "+" : ""}${v.toFixed(2)}`;
}

function formatStepCommand(
  phase: PhaseName,
  dx: number,
  dy: number,
  dz: number,
  gripper: number,
  ax: number,
  ay: number
): string {
  const gripTxt = gripperStateText(gripper);
  if (phase === "NAVIGATE") {
    return `NAVIGATE Δ(${formatSigned(dx)}, ${formatSigned(dy)}, ${formatSigned(dz)}) → target (${ax.toFixed(2)}, ${ay.toFixed(2)})`;
  }
  if (phase === "DESCEND") {
    return `DESCEND Δz=${formatSigned(dz)} · ${gripTxt} (${gripper.toFixed(2)})`;
  }
  if (phase === "GRASP") {
    return `CLOSE_GRIPPER width=${gripper.toFixed(2)} · ${gripTxt}`;
  }
  if (phase === "LIFT") {
    if (nz(dz) > 0.05) {
      return `LIFT Δz=${formatSigned(dz)} · ${gripTxt} (${gripper.toFixed(2)})`;
    }
    return `LIFT_STALLED Δz=${formatSigned(dz)} · ${gripTxt} (${gripper.toFixed(2)})`;
  }
  if (phase === "PUSH_SLIDE") {
    return `PUSH_SLIDE Δx=${formatSigned(dx)} · ${gripTxt} (${gripper.toFixed(2)})`;
  }
  if (phase === "DONE") {
    return `TASK_COMPLETE · ${gripTxt} (${gripper.toFixed(2)})`;
  }
  return `HOLD_POSITION · ${gripTxt} (${gripper.toFixed(2)})`;
}

function buildStepExplanation(args: {
  stepIdx: number;
  phase: PhaseName;
  displayWords: string[];
  canonicalWords: string[];
  ax: number;
  ay: number;
  matchConf: number;
  armX: number;
  armY: number;
  armZ: number;
  gripperCmd: number;
  dx: number;
  dy: number;
  dz: number;
  holding: boolean;
  pushedEver: boolean;
  topRoles: string[];
}): string {
  const {
    stepIdx,
    phase,
    displayWords,
    canonicalWords,
    ax,
    ay,
    matchConf,
    armX,
    armY,
    armZ,
    gripperCmd,
    holding,
    pushedEver,
    topRoles,
  } = args;
  const dx = nz(args.dx);
  const dy = nz(args.dy);
  const dz = nz(args.dz);
  const { verb } = parsePromptIntent(canonicalWords);
  const targetPhrase = targetNounPhrase(displayWords, canonicalWords);
  const distXy = Math.hypot(ax - armX, ay - armY);
  const rolesTxt = topRoles.length > 0 ? topRoles.slice(0, 2).join(" + ") : "policy circuit";
  const gripTxt = gripperStateText(gripperCmd);

  if (phase === "HOLD") {
    if (matchConf < 0.45) {
      return `Step ${stepIdx + 1} · HOLD: "${targetPhrase}" not matched on desk (${Math.trunc(matchConf * 100)}%). Firing [${rolesTxt}] → staying parked (${gripTxt}, ${gripperCmd.toFixed(2)}).`;
    }
    if (verb === "hold") {
      return `Step ${stepIdx + 1} · HOLD: Instruction requests pause. Firing [${rolesTxt}] → holding position (${gripTxt}, ${gripperCmd.toFixed(2)}).`;
    }
    return `Step ${stepIdx + 1} · HOLD: Policy holding on "${targetPhrase}" (${Math.trunc(matchConf * 100)}% match). Firing [${rolesTxt}] → parked (${gripTxt}, ${gripperCmd.toFixed(2)}).`;
  }
  if (phase === "NAVIGATE") {
    const dirs: string[] = [];
    if (dx > 0.12) dirs.push("right");
    else if (dx < -0.12) dirs.push("left");
    if (dy > 0.12) dirs.push("forward");
    else if (dy < -0.12) dirs.push("back");
    const dirStr = dirs.length > 0 ? dirs.join(" & ") : "fine-aligning";
    return `Step ${stepIdx + 1} · NAVIGATE: Cross-attention on "${targetPhrase}" at (${ax.toFixed(2)}, ${ay.toFixed(2)}) (dist ${distXy.toFixed(2)}). Units [${rolesTxt}] steer ${dirStr}.`;
  }
  if (phase === "DESCEND") {
    const zAction =
      dz < -0.05
        ? `command descent (Δz=${formatSigned(dz)})`
        : dz > 0.05
          ? `drift upward (Δz=${formatSigned(dz)})`
          : `stall vertically (Δz=${formatSigned(dz)})`;
    return `Step ${stepIdx + 1} · DESCEND: Arm above "${targetPhrase}" (err ${distXy.toFixed(2)}, Z=${armZ.toFixed(2)}). Units [${rolesTxt}] ${zAction} with ${gripTxt} (${gripperCmd.toFixed(2)}).`;
  }
  if (phase === "GRASP") {
    return `Step ${stepIdx + 1} · GRASP: Gripper around "${targetPhrase}" at Z=${armZ.toFixed(2)}. Units [${rolesTxt}] command ${gripTxt} (width→${gripperCmd.toFixed(2)}).`;
  }
  if (phase === "LIFT") {
    const zVerb =
      dz > 0.05
        ? `lift upward (Δz=${formatSigned(dz)}, Z=${armZ.toFixed(2)})`
        : dz < -0.05
          ? `push downward (Δz=${formatSigned(dz)}, Z=${armZ.toFixed(2)})`
          : `stall vertically (Δz=${formatSigned(dz)}, Z=${armZ.toFixed(2)})`;
    if (holding) {
      return `Step ${stepIdx + 1} · LIFT: Grasp contact latched on "${targetPhrase}". Units [${rolesTxt}] ${zVerb}.`;
    }
    if (pushedEver) {
      return `Step ${stepIdx + 1} · RETRACT: Push slide completed. Units [${rolesTxt}] ${zVerb} with ${gripTxt}.`;
    }
    return `Step ${stepIdx + 1} · LIFT (EMPTY): Gripper is not holding "${targetPhrase}". Units [${rolesTxt}] ${zVerb} with ${gripTxt}.`;
  }
  if (phase === "PUSH_SLIDE") {
    const side = dx > 0.05 ? "right" : dx < -0.05 ? "left" : "in place";
    return `Step ${stepIdx + 1} · PUSH: Aligned beside "${targetPhrase}" at Z=${armZ.toFixed(2)}. Units [${rolesTxt}] slide ${side} (Δx=${formatSigned(dx)}) with ${gripTxt}.`;
  }
  return `Step ${stepIdx + 1} · COMPLETE: "${targetPhrase}" reached terminal state (Z=${armZ.toFixed(2)}). Units [${rolesTxt}] stabilize arm (${gripTxt}).`;
}

function roundMatrix2D(mat: number[][], decimals: number): number[][] {
  return mat.map((row) => row.map((v) => roundTo(v, decimals)));
}

function roundTensor3D(t: number[][][], decimals: number): number[][][] {
  return t.map((plane) => roundMatrix2D(plane, decimals));
}

export async function loadSeqVlaBundle(): Promise<SeqVlaBundle> {
  if (!BUNDLE_PROMISE) {
    const base =
      (typeof import.meta !== "undefined" && import.meta.env?.BASE_URL) || "./";
    const url = `${base.endsWith("/") ? base : `${base}/`}seqvla_bundle.json`;
    BUNDLE_PROMISE = fetch(url)
      .then((res) => {
        if (!res.ok) {
          throw new Error(`Failed to load SeqVLA weights bundle (${res.status})`);
        }
        return res.json() as Promise<SeqVlaBundle>;
      })
      .catch((err) => {
        BUNDLE_PROMISE = null;
        throw err;
      });
  }
  return BUNDLE_PROMISE;
}

/** Fast 1-step forward pass for interactive Field Guide attention sandboxes (no 18-step rollout overhead). */
export function runSingleStepInBrowser(
  bundle: SeqVlaBundle,
  prompt: string,
  objectsRaw: SceneObject[],
  armState: number[] = DEFAULT_ARM_STATE,
  interventions: Record<string, number> = {}
) {
  const simObjects: SceneObject[] = objectsRaw.map((o, idx) => ({
    id: o.id || `obj-${idx}`,
    color: o.color,
    shape: o.shape,
    x: o.x,
    y: o.y,
    scale: o.scale ?? 0.145,
    z_lift: o.z_lift ?? 0.0,
  }));
  const frameChw = renderTabletopClean(simObjects);
  const { tokenIds, displayWords, canonicalWords } = tokenizePrompt(prompt);
  const out = forwardStep(
    bundle.weights,
    frameChw,
    tokenIds,
    displayWords,
    armState,
    interventions
  );
  const phaseProbs = softmax(out.phaseLogits);
  const actProbs = softmax(out.actionLogits);
  return {
    attention_map: roundMatrix2D(out.attnMap, 4),
    head_attention_maps: roundTensor3D(out.headAttnMaps, 4),
    attended_xy: [roundTo(out.attendedX, 4), roundTo(out.attendedY, 4)] as [number, number],
    match_confidence: roundTo(out.matchConf, 4),
    phase: PHASE_NAMES[argmax(phaseProbs)],
    action_name: ACTION_NAMES[argmax(actProbs)],
    input_frame_rgb_b64: encodeRgbFrameB64(frameChw),
    tokens: displayWords.map((word, i) => ({
      word,
      canonical: canonicalWords[i],
      weight: roundTo(out.tokWeights[i], 4),
      attention_map: roundMatrix2D(out.tokenAttnMaps[i], 4),
      lang_fusion_contrib: out.tokLangContrib[i].map((v) => roundTo(nz(v), 4)),
    })) as TokenInfo[],
  };
}

export function runEpisodeInBrowser(
  bundle: SeqVlaBundle,
  prompt: string,
  objectsRaw: SceneObject[],
  interventions: Record<string, number> = {},
  maxSteps = 18,
  options: EpisodeRunOptions = {}
): EpisodeResponse {
  const episodeId = NEXT_EPISODE_ID++;
  const { weights, labels } = bundle;
  const perturbations = options.perturbations ?? [];
  const openLoopFrozenVision = Boolean(options.openLoopFrozenVision);

  const simObjects: SceneObject[] = objectsRaw.map((o, idx) => ({
    id: o.id || `obj-${idx}`,
    color: o.color,
    shape: o.shape,
    x: o.x,
    y: o.y,
    scale: o.scale ?? 0.145,
    z_lift: 0.0,
  }));

  const initArm =
    options.startArm && options.startArm.length >= 4
      ? options.startArm.slice(0, 4)
      : DEFAULT_ARM_STATE.slice(0, 4);
  let [armX, armY, armZ, armGrip] = initArm;
  let contact = 0.0;
  let heldObjId: string | null = null;
  let pushedObjId: string | null = null;
  let pushComplete = false;
  let approachedOpenLow = false;
  const pushedDist: Record<string, number> = Object.fromEntries(
    simObjects.map((o) => [o.id, 0.0])
  );

  const { tokenIds, displayWords, canonicalWords } = tokenizePrompt(prompt);
  const {
    verb: promptVerb,
    color: promptColor,
    shape: promptShape,
  } = parsePromptIntent(canonicalWords);

  const steps: EpisodeStep[] = [];
  const stepCaches: StepCache[] = [];
  let doneStreak = 0;
  let holdStreak = 0;
  let totalMs = 0;
  let maxLiftedHeight = 0;
  let graspedEverId: string | null = null;
  let pushedEver = false;
  let prevFrameChw: number[][][] | null = null;
  let frozenVisCache: FrozenVisionCache | null = null;

  const h1Labels = labels.hidden_1;
  const h2Labels = labels.hidden_2;
  const fusLabels = labels.fusion;
  const categories = labels.categories ?? {
    fusion: new Array(fusLabels.length).fill("other"),
    hidden_1: new Array(h1Labels.length).fill("other"),
    hidden_2: new Array(h2Labels.length).fill("other"),
  };

  for (let stepIdx = 0; stepIdx < maxSteps; stepIdx++) {
    // Apply scheduled mid-rollout perturbations if target is not currently held
    for (const p of perturbations) {
      if (p.step === stepIdx) {
        const targetObj = simObjects.find((o) => o.id === p.object_id);
        if (targetObj && heldObjId !== targetObj.id) {
          targetObj.x = clamp(p.x, 0.08, 0.92);
          targetObj.y = clamp(p.y, 0.16, 0.88);
        }
      }
    }

    const frameChw = renderTabletopClean(simObjects);
    const framePixelDelta = maxFrameDelta(frameChw, prevFrameChw);
    prevFrameChw = frameChw;
    const inputFrameB64 = encodeRgbFrameB64(frameChw);

    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const out = forwardStep(
      weights,
      frameChw,
      tokenIds,
      displayWords,
      [armX, armY, armZ, armGrip, contact],
      interventions,
      openLoopFrozenVision && stepIdx > 0 ? frozenVisCache : null
    );
    const elapsedMs =
      (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
    totalMs += elapsedMs;

    if (openLoopFrozenVision && stepIdx === 0) {
      frozenVisCache = {
        attendedVisual: out.attendedVisual.slice(),
        attendedX: out.attendedX,
        attendedY: out.attendedY,
        matchConf: out.matchConf,
      };
    }

    stepCaches.push(out.inputsCache);

    const phaseProbs = softmax(out.phaseLogits);
    const phaseIdx = argmax(phaseProbs);
    const phaseName = PHASE_NAMES[phaseIdx];

    const actProbs = softmax(out.actionLogits);
    const actIdx = argmax(actProbs);
    const actionName = ACTION_NAMES[actIdx];

    const dx = roundTo(nz(out.deltaXyz[0]), 4);
    const dy = roundTo(nz(out.deltaXyz[1]), 4);
    const dz = roundTo(nz(out.deltaXyz[2]), 4);
    const gripperCmd = roundTo(out.gripper, 4);
    const px = roundTo(out.pose[0], 4);
    const py = roundTo(out.pose[1], 4);
    const pz = roundTo(out.pose[2], 4);
    const ax = roundTo(out.attendedX, 4);
    const ay = roundTo(out.attendedY, 4);
    const matchConf = roundTo(out.matchConf, 4);

    const tokensInfo: TokenInfo[] = displayWords.map((word, i) => ({
      word,
      canonical: canonicalWords[i],
      weight: roundTo(out.tokWeights[i], 4),
      attention_map: roundMatrix2D(out.tokenAttnMaps[i], 4),
      lang_fusion_contrib: out.tokLangContrib[i].map((v) => roundTo(nz(v), 4)),
    }));

    const edgesH1 = topIncomingEdges(
      weights["policy_hidden_1.weight"],
      out.inputsCache.hidden_1,
      4
    );
    const edgesH2 = topIncomingEdges(
      weights["policy_hidden_2.weight"],
      out.inputsCache.hidden_2,
      4
    );
    const edgesPhase = topIncomingEdges(
      weights["phase_head.weight"],
      out.inputsCache.phase_head,
      4
    );
    const edgesMotor = topIncomingEdges(
      weights["motor_head.weight"],
      out.inputsCache.motor_head,
      4
    );

    const topRoles: string[] = [];
    for (const edge of edgesPhase[phaseIdx]) {
      if (edge.contribution > 0.08) {
        const role = h2Labels[edge.src];
        if (!topRoles.includes(role)) topRoles.push(role);
      }
    }
    if (topRoles.length < 2) {
      const sortedH1 = out.h1
        .map((val, idx) => ({ val, idx }))
        .sort((a, b) => b.val - a.val || a.idx - b.idx)
        .slice(0, 3);
      for (const { val, idx } of sortedH1) {
        if (val > 0.15) {
          const role = h1Labels[idx];
          if (!topRoles.includes(role)) topRoles.push(role);
        }
      }
    }

    const explanation = buildStepExplanation({
      stepIdx,
      phase: phaseName,
      displayWords,
      canonicalWords,
      ax,
      ay,
      matchConf,
      armX,
      armY,
      armZ,
      gripperCmd,
      dx,
      dy,
      dz,
      holding: heldObjId !== null,
      pushedEver,
      topRoles,
    });

    const h1Active = out.h1.filter((v) => v > 1e-5).length / out.h1.length;
    const h2Active = out.h2.filter((v) => v > 1e-5).length / out.h2.length;

    steps.push({
      step: stepIdx,
      elapsed_ms: roundTo(elapsedMs, 3),
      phase: phaseName,
      phase_index: phaseIdx,
      phase_probabilities: phaseProbs.map((v) => roundTo(v, 4)),
      phase_logits: out.phaseLogits.map((v) => roundTo(nz(v), 4)),
      action_name: actionName,
      action_index: actIdx,
      action_probabilities: actProbs.map((v) => roundTo(v, 4)),
      action_logits: out.actionLogits.map((v) => roundTo(nz(v), 4)),
      delta: { dx, dy, dz },
      gripper_cmd: gripperCmd,
      pose: { x: px, y: py, z: pz },
      command: formatStepCommand(phaseName, dx, dy, dz, gripperCmd, ax, ay),
      explanation,
      input_frame_rgb_b64: inputFrameB64,
      frame_pixel_delta: framePixelDelta,
      arm: {
        x: roundTo(armX, 4),
        y: roundTo(armY, 4),
        z: roundTo(armZ, 4),
        gripper: roundTo(armGrip, 4),
        contact: roundTo(contact, 2),
        holding_id: heldObjId,
        push_complete: pushComplete,
      },
      objects: simObjects.map((o) => ({
        id: o.id,
        color: o.color,
        shape: o.shape,
        x: roundTo(o.x, 4),
        y: roundTo(o.y, 4),
        scale: roundTo(o.scale, 4),
        z_lift: roundTo(o.z_lift ?? 0, 4),
      })),
      tokens: tokensInfo,
      attention_map: roundMatrix2D(out.attnMap, 4),
      head_attention_maps: roundTensor3D(out.headAttnMaps, 4),
      attended_xy: [ax, ay],
      match_confidence: matchConf,
      vision_maps: roundTensor3D(out.v1, 3),
      fusion: out.fusion.map((val, i) => ({
        label: fusLabels[i],
        category: categories.fusion[i] ?? "other",
        value: roundTo(nz(val), 4),
      })),
      activations: {
        hidden_1: out.h1.map((v) => roundTo(nz(v), 4)),
        hidden_2: out.h2.map((v) => roundTo(nz(v), 4)),
      },
      active_fraction: {
        hidden_1: roundTo(h1Active, 4),
        hidden_2: roundTo(h2Active, 4),
      },
      edges: {
        h1: edgesH1,
        h2: edgesH2,
        phase: edgesPhase,
        motor: edgesMotor,
      },
    });

    if (phaseName === "DONE") {
      doneStreak += 1;
      if (doneStreak >= 2) break;
    } else {
      doneStreak = 0;
    }

    if (phaseName === "HOLD") {
      holdStreak += 1;
      if (holdStreak >= 4) break;
    } else {
      holdStreak = 0;
    }

    // Pure continuous-jaw kinematic physics (1:1 parity with backend/app/episode.py)
    const xyGain = 0.145;
    const zGain = 0.165;
    const prevX = armX;
    const prevY = armY;
    const prevGrip = armGrip;
    armX = clamp(armX + dx * xyGain, 0.08, 0.92);
    armY = clamp(armY + dy * xyGain, 0.16, 0.9);
    armZ = clamp(armZ + dz * zGain, 0.16, 0.88);
    armGrip = clamp(armGrip + 0.78 * (gripperCmd - armGrip), 0.12, 0.95);

    if (armZ <= 0.36 && prevGrip >= 0.55 && heldObjId === null) {
      approachedOpenLow = true;
    } else if (armZ > 0.48) {
      approachedOpenLow = false;
    }

    if (heldObjId !== null) {
      const heldObj = simObjects.find((o) => o.id === heldObjId);
      if (!heldObj || armGrip > 0.76) {
        if (heldObj) heldObj.z_lift = 0.0;
        heldObjId = null;
        contact = 0.0;
        approachedOpenLow = false;
      } else {
        heldObj.x = armX;
        heldObj.y = armY;
        heldObj.z_lift = Math.max(0.0, armZ - GRASP_Z_BY_SHAPE[heldObj.shape]);
        maxLiftedHeight = Math.max(maxLiftedHeight, heldObj.z_lift);
      }
    } else {
      // Pure kinematic grasp latch
      if ((prevGrip >= 0.42 || approachedOpenLow) && gripperCmd < 0.68) {
        let bestObj: SceneObject | null = null;
        let bestD = 0.088;
        for (const obj of simObjects) {
          const d = Math.hypot(armX - obj.x, armY - obj.y);
          if (d < bestD) {
            bestD = d;
            bestObj = obj;
          }
        }
        if (bestObj !== null) {
          const graspZ = GRASP_Z_BY_SHAPE[bestObj.shape];
          const targetGrip = GRIPPER_BY_SHAPE[bestObj.shape];
          if (armZ <= graspZ + 0.075 && armGrip <= targetGrip + 0.24) {
            heldObjId = bestObj.id;
            graspedEverId = bestObj.id;
            contact = 1.0;
          }
        }
      }
      // Pure kinematic closed-jaw push contact
      if (
        heldObjId === null &&
        armGrip <= 0.52 &&
        armZ <= 0.28 &&
        Math.abs(armX - prevX) > 0.025
      ) {
        const moveDx = armX - prevX;
        for (const obj of simObjects) {
          const d = Math.hypot(prevX - obj.x, prevY - obj.y);
          const dNew = Math.hypot(armX - obj.x, armY - obj.y);
          if (Math.min(d, dNew) <= 0.125) {
            const oldOx = obj.x;
            obj.x = clamp(obj.x + moveDx * 0.95, 0.12, 0.88);
            pushedDist[obj.id] = (pushedDist[obj.id] ?? 0.0) + Math.abs(obj.x - oldOx);
            if (pushedDist[obj.id] >= 0.15) {
              contact = 1.0;
              pushComplete = true;
              pushedEver = true;
              pushedObjId = obj.id;
            }
          }
        }
      }
    }
  }

  EPISODE_CACHE.set(episodeId, {
    stepCaches,
    interventions: { ...interventions },
  });
  if (EPISODE_CACHE.size > 12) {
    const oldestKey = EPISODE_CACHE.keys().next().value;
    if (oldestKey !== undefined) EPISODE_CACHE.delete(oldestKey);
  }

  const numSteps = steps.length;
  const h1Raster = h1Labels.map((_, n) =>
    Array.from({ length: numSteps }, (__, t) => steps[t].activations.hidden_1[n])
  );
  const h2Raster = h2Labels.map((_, n) =>
    Array.from({ length: numSteps }, (__, t) => steps[t].activations.hidden_2[n])
  );
  const fusRaster = fusLabels.map((_, n) =>
    Array.from({ length: numSteps }, (__, t) => steps[t].fusion[n].value)
  );

  // Target-aware & verb-aware outcome evaluation
  let outcome: EpisodeOutcome = "INCOMPLETE";
  if (heldObjId !== null && maxLiftedHeight >= 0.35) {
    const heldObj = simObjects.find((o) => o.id === heldObjId);
    if (promptVerb === "push") {
      outcome = "WRONG_TARGET";
    } else if (heldObj && (promptColor !== null || promptShape !== null)) {
      outcome = objectMatchesPrompt(heldObj, promptColor, promptShape)
        ? "PICKED"
        : "WRONG_TARGET";
    } else {
      outcome = "PICKED";
    }
  } else if (pushedEver) {
    if (promptVerb === "pick") {
      outcome = "INCOMPLETE";
    } else {
      const pushedObj = simObjects.find((o) => o.id === pushedObjId);
      if (pushedObj && (promptColor !== null || promptShape !== null)) {
        outcome = objectMatchesPrompt(pushedObj, promptColor, promptShape)
          ? "PUSHED"
          : "WRONG_TARGET";
      } else {
        outcome = "PUSHED";
      }
    }
  } else if (steps.length > 0 && steps[steps.length - 1].phase === "HOLD") {
    outcome = "HELD";
  }

  return {
    episode_id: episodeId,
    device: "browser-ts",
    total_elapsed_ms: roundTo(totalMs, 2),
    prompt,
    interventions,
    outcome,
    grasped_object_id: graspedEverId,
    pushed_object_id: pushedObjId,
    max_lifted_height: roundTo(maxLiftedHeight, 3),
    open_loop_frozen_vision: openLoopFrozenVision,
    phase_names: PHASE_NAMES,
    motor_names: MOTOR_NAMES,
    action_names: ACTION_NAMES,
    phase_timeline: steps.map((s) => s.phase),
    neuron_labels: {
      fusion: fusLabels,
      hidden_1: h1Labels,
      hidden_2: h2Labels,
    },
    neuron_categories: categories,
    neuron_correlations: labels.correlations ?? {
      fusion: [],
      hidden_1: [],
      hidden_2: [],
    },
    neuron_causal_effects: labels.causal_effects ?? {
      fusion: [],
      hidden_1: [],
      hidden_2: [],
    },
    raster: {
      hidden_1: h1Raster,
      hidden_2: h2Raster,
      fusion: fusRaster,
    },
    steps,
  };
}

export function inspectNeuronInBrowser(
  bundle: SeqVlaBundle,
  episodeId: number,
  stepIdx: number,
  layer: NeuronLayer,
  index: number
): NeuronDetail | null {
  const cached = EPISODE_CACHE.get(episodeId);
  if (!cached || stepIdx < 0 || stepIdx >= cached.stepCaches.length) {
    return null;
  }
  // True LRU refresh
  EPISODE_CACHE.delete(episodeId);
  EPISODE_CACHE.set(episodeId, cached);

  const { weights, labels } = bundle;
  const cacheStep = cached.stepCaches[stepIdx];

  if (layer === "fusion") {
    const fusLabels = labels.fusion;
    if (index < 0 || index >= fusLabels.length) return null;
    const preVal = cacheStep.fusion_raw[index];
    let postVal = cacheStep.hidden_1[index];
    const key = `fusion:${index}`;
    const intervened = key in cached.interventions;
    if (intervened) postVal = cached.interventions[key];

    const terms: NeuronContribution[] = [];
    let bias = 0.0;
    let actFn = "Channel";
    if (index >= 15 && index <= 19) {
      const langIdx = index - 15;
      bias = weights["lang_policy_proj.bias"][langIdx];
      const words = cacheStep.tok_words;
      const contrib = cacheStep.tok_lang_contrib;
      const rawTerms = words.map((w, ti) => ({
        ti,
        w,
        val: contrib[ti][langIdx],
      }));
      rawTerms.sort((a, b) => Math.abs(b.val) - Math.abs(a.val) || a.ti - b.ti);
      for (const item of rawTerms) {
        terms.push({
          index: item.ti,
          label: `word "${item.w}"`,
          input: 1.0,
          weight: roundTo(nz(item.val), 4),
          contribution: roundTo(nz(item.val), 4),
        });
      }
      actFn = "Tanh";
    }

    return {
      layer: "fusion",
      index,
      step: stepIdx,
      label: `F-${String(index + 1).padStart(2, "0")} (${fusLabels[index]})`,
      semantic_label: fusLabels[index],
      inference_id: episodeId,
      activation_fn: actFn,
      bias: roundTo(nz(bias), 4),
      pre_activation: roundTo(nz(preVal), 4),
      activation: roundTo(nz(postVal), 4),
      intervened,
      correlation: labels.correlations?.fusion?.[index] ?? null,
      causal_effect: labels.causal_effects?.fusion?.[index] ?? null,
      contributions: terms,
    };
  }

  const specs: Record<
    Exclude<NeuronLayer, "fusion">,
    {
      weight: number[][];
      bias: number[];
      actFn: string;
      inputLabels: string[];
      outLabels: string[];
      prefix: string;
    }
  > = {
    hidden_1: {
      weight: weights["policy_hidden_1.weight"],
      bias: weights["policy_hidden_1.bias"],
      actFn: "LeakyReLU",
      inputLabels: labels.fusion,
      outLabels: labels.hidden_1,
      prefix: "H1",
    },
    hidden_2: {
      weight: weights["policy_hidden_2.weight"],
      bias: weights["policy_hidden_2.bias"],
      actFn: "LeakyReLU",
      inputLabels: labels.hidden_1,
      outLabels: labels.hidden_2,
      prefix: "H2",
    },
    phase_head: {
      weight: weights["phase_head.weight"],
      bias: weights["phase_head.bias"],
      actFn: "Linear",
      inputLabels: labels.hidden_2,
      outLabels: PHASE_NAMES,
      prefix: "Phase",
    },
    motor_head: {
      weight: weights["motor_head.weight"],
      bias: weights["motor_head.bias"],
      actFn: "Tanh/Sigmoid",
      inputLabels: labels.hidden_2,
      outLabels: MOTOR_NAMES,
      prefix: "Motor",
    },
    action_head: {
      weight: weights["action_type_head.weight"],
      bias: weights["action_type_head.bias"],
      actFn: "Linear",
      inputLabels: labels.hidden_2,
      outLabels: ACTION_NAMES,
      prefix: "Action",
    },
  };

  const spec = specs[layer];
  if (!spec || index < 0 || index >= spec.weight.length) {
    return null;
  }

  const x = cacheStep[layer];
  const wRow = spec.weight[index];
  const bias = spec.bias[index];

  const rawTerms = wRow.map((wi, i) => ({ i, xi: x[i], wi, rawC: x[i] * wi }));
  rawTerms.sort((a, b) => Math.abs(b.rawC) - Math.abs(a.rawC) || a.i - b.i);
  const terms: NeuronContribution[] = rawTerms.map((item) => ({
    index: item.i,
    label: spec.inputLabels[item.i],
    input: roundTo(nz(item.xi), 4),
    weight: roundTo(nz(item.wi), 4),
    contribution: roundTo(nz(item.rawC), 4),
  }));

  let preVal = bias;
  for (let i = 0; i < wRow.length; i++) {
    preVal += wRow[i] * x[i];
  }

  let actFn = spec.actFn;
  let postVal = preVal;
  if (actFn === "LeakyReLU") {
    postVal = leakyRelu(preVal);
  } else if (actFn === "Tanh/Sigmoid") {
    postVal = index === 3 ? sigmoid(preVal) : Math.tanh(preVal);
    actFn = index === 3 ? "Sigmoid" : "Tanh";
  }

  const key = `${layer}:${index}`;
  const intervened = GATED_LAYERS.has(layer) && key in cached.interventions;
  if (intervened) {
    postVal = cached.interventions[key];
  }

  const isHead =
    layer === "action_head" || layer === "phase_head" || layer === "motor_head";
  const code = isHead
    ? spec.outLabels[index]
    : `${spec.prefix}-${String(index + 1).padStart(2, "0")}`;
  const labelStr = isHead ? code : `${code} (${spec.outLabels[index]})`;

  const corrList =
    layer === "hidden_1"
      ? labels.correlations?.hidden_1
      : layer === "hidden_2"
        ? labels.correlations?.hidden_2
        : undefined;
  const causalList =
    layer === "hidden_1"
      ? labels.causal_effects?.hidden_1
      : layer === "hidden_2"
        ? labels.causal_effects?.hidden_2
        : undefined;

  return {
    layer,
    index,
    step: stepIdx,
    label: labelStr,
    semantic_label: spec.outLabels[index],
    inference_id: episodeId,
    activation_fn: actFn,
    bias: roundTo(nz(bias), 4),
    pre_activation: roundTo(nz(preVal), 4),
    activation: roundTo(nz(postVal), 4),
    intervened,
    correlation: corrList?.[index] ?? null,
    causal_effect: causalList?.[index] ?? null,
    contributions: terms,
  };
}
