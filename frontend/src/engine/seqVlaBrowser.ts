import type {
  EdgeLink,
  EpisodeResponse,
  EpisodeStep,
  NeuronContribution,
  NeuronDetail,
  NeuronLayer,
  ObjectColor,
  ObjectShape,
  PhaseName,
  SceneObject,
  TokenInfo,
} from "../types";

const IMAGE_SIZE = 32;
const GRID_SIZE = 8;
const MAX_TOKENS = 8;
const NUM_HEADS = 2;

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
    fusion: number[];
    hidden_1: number[];
    hidden_2: number[];
  };
};

export type SeqVlaBundle = {
  format: string;
  param_count: number;
  weights: BundleWeights;
  labels: BundleLabels;
};

type StepCache = Record<string, number[]>;

type CachedEpisode = {
  stepCaches: StepCache[];
  interventions: Record<string, number>;
};

const EPISODE_CACHE = new Map<number, CachedEpisode>();
let NEXT_EPISODE_ID = 1000;
let BUNDLE_PROMISE: Promise<SeqVlaBundle> | null = null;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function roundTo(v: number, decimals: number): number {
  const f = 10 ** decimals;
  return Math.round(v * f) / f;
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
  input: number[][][], // [C_in][H][W]
  weight: number[][][][], // [C_out][C_in][K][K]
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
    const idx = Number(key.slice(prefix.length));
    if (Number.isInteger(idx) && idx >= 0 && idx < vec.length) {
      if (out === null) out = vec.slice();
      out[idx] = Number(val);
    }
  }
  return out ?? vec;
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

function renderTabletopClean(objects: SceneObject[]): number[][][] {
  const h = IMAGE_SIZE;
  const w = IMAGE_SIZE;
  const { top, bot } = TABLE_STYLE_0;
  const wallCut = 0.14;

  // HWC flat buffer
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

  // Transpose to CHW [3][32][32]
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
  armState: number[],
  interventions: Record<string, number>
) {
  // 1. Vision Encoder -> (8, 16, 16) then (16, 8, 8)
  const v1 = reluMaxPool2x2(
    conv2d(imageChw, weights["vision_conv1.weight"], weights["vision_conv1.bias"], 1)
  );
  const v2 = reluMaxPool2x2(
    conv2d(v1, weights["vision_conv2.weight"], weights["vision_conv2.bias"], 2)
  );
  const vKeys = conv2d(v2, weights["visual_key.weight"], weights["visual_key.bias"], 0); // 16 x 8 x 8
  const vVals = conv2d(v2, weights["visual_val.weight"], weights["visual_val.bias"], 0); // 12 x 8 x 8

  // 2. Language Encoder
  const emb = tokenIds.map((tid) => weights["lang_embed.weight"][tid]); // T x 16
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

  // 3. Multi-head Vision-Language Cross-Attention (2 heads, 8 dims each)
  const query = linear(
    langVec,
    weights["lang_visual_query.weight"],
    weights["lang_visual_query.bias"]
  );
  const scales = weights.attn_scale.map(softplus);
  const invSqrt8 = 1.0 / Math.sqrt(8.0);
  const headAttnMaps: number[][][] = [];
  const headLogitsMax: number[] = [];

  for (let h = 0; h < NUM_HEADS; h++) {
    const logits64 = new Array<number>(GRID_SIZE * GRID_SIZE);
    let maxLogit = -Infinity;
    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        let dot = 0;
        for (let d = 0; d < 8; d++) {
          const kCh = h * 8 + d;
          dot += vKeys[kCh][y][x] * query[kCh];
        }
        const val = dot * invSqrt8 * scales[h];
        logits64[y * GRID_SIZE + x] = val;
        if (val > maxLogit) maxLogit = val;
      }
    }
    headLogitsMax.push(maxLogit);
    const probs = softmax(logits64);
    const grid: number[][] = Array.from({ length: GRID_SIZE }, (_, y) =>
      probs.slice(y * GRID_SIZE, (y + 1) * GRID_SIZE)
    );
    headAttnMaps.push(grid);
  }

  const attnMap: number[][] = Array.from({ length: GRID_SIZE }, (_, y) =>
    Array.from(
      { length: GRID_SIZE },
      (_, x) => 0.5 * (headAttnMaps[0][y][x] + headAttnMaps[1][y][x])
    )
  );

  // Per-token spatial cross-attention
  const avgScale = softplus(0.5 * (weights.attn_scale[0] + weights.attn_scale[1]));
  const invSqrt16 = 1.0 / Math.sqrt(16.0);
  const tokenAttnMaps: number[][][] = emb.map((e) => {
    const tq = linear(e, weights["lang_visual_query.weight"], weights["lang_visual_query.bias"]);
    const logits64 = new Array<number>(GRID_SIZE * GRID_SIZE);
    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        let dot = 0;
        for (let d = 0; d < 16; d++) {
          dot += tq[d] * vKeys[d][y][x];
        }
        logits64[y * GRID_SIZE + x] = dot * invSqrt16 * avgScale;
      }
    }
    const probs = softmax(logits64);
    return Array.from({ length: GRID_SIZE }, (_, y) =>
      probs.slice(y * GRID_SIZE, (y + 1) * GRID_SIZE)
    );
  });

  // Attended visual features (12 dims = 2 heads * 6 channels)
  const attendedVisual = new Array<number>(12).fill(0);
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
  const matchConf = sigmoid(0.5 * (headLogitsMax[0] + headLogitsMax[1]) * 0.5);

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

  // 5. Policy Layers (25 -> 24 -> 16)
  const h1Pre = linear(
    fusion,
    weights["policy_hidden_1.weight"],
    weights["policy_hidden_1.bias"]
  );
  const h1 = applyInterventions(
    h1Pre.map((v) => (v > 0 ? v : 0)),
    "hidden_1",
    interventions
  );

  const h2Pre = linear(h1, weights["policy_hidden_2.weight"], weights["policy_hidden_2.bias"]);
  const h2 = applyInterventions(
    h2Pre.map((v) => (v > 0 ? v : 0)),
    "hidden_2",
    interventions
  );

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
    headAttnMaps,
    attnMap,
    attendedX,
    attendedY,
    matchConf,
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
      hidden_1: fusion,
      hidden_2: h1,
      phase_head: h2,
      motor_head: h2,
      action_head: h2,
    } as StepCache,
  };
}

function topIncomingEdges(
  weight: number[][],
  inputs: number[],
  k = 4
): EdgeLink[][] {
  return weight.map((row) => {
    const pairs = row.map((w, src) => ({
      src,
      contribution: roundTo(w * inputs[src], 4),
    }));
    pairs.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
    return pairs.slice(0, k);
  });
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
  const fmtSigned = (n: number) => `${n >= 0 ? "+" : ""}${n.toFixed(2)}`;
  if (phase === "NAVIGATE") {
    return `NAVIGATE Δ(${fmtSigned(dx)}, ${fmtSigned(dy)}, ${fmtSigned(dz)}) → target (${ax.toFixed(2)}, ${ay.toFixed(2)})`;
  }
  if (phase === "DESCEND") {
    return `DESCEND Δz=${fmtSigned(dz)} · gripper open (${gripper.toFixed(2)})`;
  }
  if (phase === "GRASP") {
    return `CLOSE_GRIPPER width=${gripper.toFixed(2)}`;
  }
  if (phase === "LIFT") {
    return `LIFT Δz=${fmtSigned(dz)} · hold width=${gripper.toFixed(2)}`;
  }
  if (phase === "PUSH_SLIDE") {
    return `PUSH_SLIDE Δx=${fmtSigned(dx)} · width=${gripper.toFixed(2)}`;
  }
  if (phase === "DONE") {
    return `TASK_COMPLETE · hold width=${gripper.toFixed(2)}`;
  }
  return "HOLD_POSITION · gripper open (0.90)";
}

function buildStepExplanation(args: {
  stepIdx: number;
  phase: PhaseName;
  displayWords: string[];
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
  topRoles: string[];
}): string {
  const {
    stepIdx,
    phase,
    displayWords,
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
    holding,
    topRoles,
  } = args;
  const targetPhrase = displayWords.slice(0, 4).join(" ");
  const distXy = Math.hypot(ax - armX, ay - armY);
  const rolesTxt = topRoles.length > 0 ? topRoles.slice(0, 2).join(" + ") : "policy circuit";
  const fmtSigned = (n: number) => `${n >= 0 ? "+" : ""}${n.toFixed(2)}`;

  if (phase === "HOLD") {
    if (matchConf < 0.45) {
      return `Step ${stepIdx + 1} · HOLD: "${targetPhrase}" not matched on desk (${Math.trunc(matchConf * 100)}%). Firing [${rolesTxt}] → staying parked.`;
    }
    return `Step ${stepIdx + 1} · HOLD: Instruction requests pause. Firing [${rolesTxt}] → holding position.`;
  }
  if (phase === "NAVIGATE") {
    const dirs: string[] = [];
    if (dx > 0.12) dirs.push("right");
    else if (dx < -0.12) dirs.push("left");
    if (dy > 0.12) dirs.push("forward");
    else if (dy < -0.12) dirs.push("back");
    const dirStr = dirs.length > 0 ? dirs.join(" & ") : "toward target";
    return `Step ${stepIdx + 1} · NAVIGATE: Cross-attention locked on "${targetPhrase}" at (${ax.toFixed(2)}, ${ay.toFixed(2)}) (dist ${distXy.toFixed(2)}). Neurons [${rolesTxt}] steer ${dirStr}.`;
  }
  if (phase === "DESCEND") {
    return `Step ${stepIdx + 1} · DESCEND: Arm aligned above "${targetPhrase}" (err ${distXy.toFixed(2)}, Z=${armZ.toFixed(2)}). Neurons [${rolesTxt}] command descent (Δz=${fmtSigned(dz)}) with jaws open.`;
  }
  if (phase === "GRASP") {
    return `Step ${stepIdx + 1} · GRASP: Gripper positioned around "${targetPhrase}" at Z=${armZ.toFixed(2)}. Neurons [${rolesTxt}] trigger grasp (width→${gripperCmd.toFixed(2)}).`;
  }
  if (phase === "LIFT") {
    if (holding) {
      return `Step ${stepIdx + 1} · LIFT: Tactile contact confirmed on "${targetPhrase}". Neurons [${rolesTxt}] lift upward (Δz=${fmtSigned(dz)}, Z=${armZ.toFixed(2)}).`;
    }
    return `Step ${stepIdx + 1} · RETRACT: Push impulse finished. Neurons [${rolesTxt}] retract arm safely upward (Δz=${fmtSigned(dz)}).`;
  }
  if (phase === "PUSH_SLIDE") {
    const side = dx >= 0 ? "right" : "left";
    return `Step ${stepIdx + 1} · PUSH: Aligned behind "${targetPhrase}" at table height. Neurons [${rolesTxt}] slide object ${side} (Δx=${fmtSigned(dx)}).`;
  }
  return `Step ${stepIdx + 1} · COMPLETE: "${targetPhrase}" reached target state (Z=${armZ.toFixed(2)}). Neurons [${rolesTxt}] stabilize arm.`;
}

function roundMatrix2D(mat: number[][], decimals: number): number[][] {
  return mat.map((row) => row.map((v) => roundTo(v, decimals)));
}

function roundTensor3D(t: number[][][], decimals: number): number[][][] {
  return t.map((plane) => roundMatrix2D(plane, decimals));
}

export async function loadSeqVlaBundle(): Promise<SeqVlaBundle> {
  if (!BUNDLE_PROMISE) {
    const base = import.meta.env.BASE_URL || "./";
    const url = `${base.endsWith("/") ? base : `${base}/`}seqvla_bundle.json`;
    BUNDLE_PROMISE = fetch(url).then((res) => {
      if (!res.ok) {
        throw new Error(`Failed to load SeqVLA weights bundle (${res.status})`);
      }
      return res.json() as Promise<SeqVlaBundle>;
    });
  }
  return BUNDLE_PROMISE;
}

export function runEpisodeInBrowser(
  bundle: SeqVlaBundle,
  prompt: string,
  objectsRaw: SceneObject[],
  interventions: Record<string, number> = {},
  maxSteps = 18
): EpisodeResponse {
  const episodeId = NEXT_EPISODE_ID++;
  const { weights, labels } = bundle;

  const simObjects: SceneObject[] = objectsRaw.map((o, idx) => ({
    id: o.id || `obj-${idx}`,
    color: o.color,
    shape: o.shape,
    x: o.x,
    y: o.y,
    scale: o.scale ?? 0.145,
    z_lift: 0.0,
  }));

  let [armX, armY, armZ, armGrip] = DEFAULT_ARM_STATE;
  let contact = 0.0;
  let heldObjId: string | null = null;
  const pushedDist: Record<string, number> = Object.fromEntries(
    simObjects.map((o) => [o.id, 0.0])
  );

  const { tokenIds, displayWords, canonicalWords } = tokenizePrompt(prompt);

  const steps: EpisodeStep[] = [];
  const stepCaches: StepCache[] = [];
  let doneStreak = 0;
  let holdStreak = 0;
  let totalMs = 0;
  let maxLiftedHeight = 0;
  let graspedEverId: string | null = null;
  let pushedEver = false;

  const h1Labels = labels.hidden_1;
  const h2Labels = labels.hidden_2;
  const fusLabels = labels.fusion;
  const categories = labels.categories ?? {
    fusion: new Array(fusLabels.length).fill("other"),
    hidden_1: new Array(h1Labels.length).fill("other"),
    hidden_2: new Array(h2Labels.length).fill("other"),
  };

  for (let stepIdx = 0; stepIdx < maxSteps; stepIdx++) {
    const frameChw = renderTabletopClean(simObjects);
    const t0 = performance.now();
    const out = forwardStep(
      weights,
      frameChw,
      tokenIds,
      [armX, armY, armZ, armGrip, contact],
      interventions
    );
    const elapsedMs = performance.now() - t0;
    totalMs += elapsedMs;

    stepCaches.push(out.inputsCache);

    const phaseProbs = softmax(out.phaseLogits);
    const phaseIdx = argmax(phaseProbs);
    const phaseName = PHASE_NAMES[phaseIdx];

    const actProbs = softmax(out.actionLogits);
    const actIdx = argmax(actProbs);
    const actionName = ACTION_NAMES[actIdx];

    const dx = roundTo(out.deltaXyz[0], 4);
    const dy = roundTo(out.deltaXyz[1], 4);
    const dz = roundTo(out.deltaXyz[2], 4);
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
    }));

    const edgesH1 = topIncomingEdges(weights["policy_hidden_1.weight"], out.inputsCache.hidden_1, 4);
    const edgesH2 = topIncomingEdges(weights["policy_hidden_2.weight"], out.inputsCache.hidden_2, 4);
    const edgesPhase = topIncomingEdges(weights["phase_head.weight"], out.inputsCache.phase_head, 4);
    const edgesMotor = topIncomingEdges(weights["motor_head.weight"], out.inputsCache.motor_head, 4);
    const edgesAction = topIncomingEdges(weights["action_type_head.weight"], out.inputsCache.action_head, 4);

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
        .sort((a, b) => b.val - a.val)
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
      phase_logits: out.phaseLogits.map((v) => roundTo(v, 4)),
      action_name: actionName,
      action_index: actIdx,
      action_probabilities: actProbs.map((v) => roundTo(v, 4)),
      action_logits: out.actionLogits.map((v) => roundTo(v, 4)),
      delta: { dx, dy, dz },
      gripper_cmd: gripperCmd,
      pose: { x: px, y: py, z: pz },
      command: formatStepCommand(phaseName, dx, dy, dz, gripperCmd, ax, ay),
      explanation,
      arm: {
        x: roundTo(armX, 4),
        y: roundTo(armY, 4),
        z: roundTo(armZ, 4),
        gripper: roundTo(armGrip, 4),
        contact: roundTo(contact, 2),
        holding_id: heldObjId,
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
        value: roundTo(val, 4),
      })),
      activations: {
        hidden_1: out.h1.map((v) => roundTo(v, 4)),
        hidden_2: out.h2.map((v) => roundTo(v, 4)),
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
        action: edgesAction,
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

    // Physics integration
    const xyGain = 0.145;
    const zGain = 0.165;
    const prevX = armX;
    const prevY = armY;
    armX = clamp(armX + dx * xyGain, 0.08, 0.92);
    armY = clamp(armY + dy * xyGain, 0.16, 0.9);
    armZ = clamp(armZ + dz * zGain, 0.16, 0.88);
    armGrip = clamp(armGrip + 0.78 * (gripperCmd - armGrip), 0.12, 0.95);

    if (heldObjId !== null) {
      const heldObj = simObjects.find((o) => o.id === heldObjId);
      if (!heldObj || armGrip > 0.76) {
        if (heldObj) heldObj.z_lift = 0.0;
        heldObjId = null;
        contact = 0.0;
      } else {
        heldObj.x = armX;
        heldObj.y = armY;
        heldObj.z_lift = Math.max(0.0, armZ - GRASP_Z_BY_SHAPE[heldObj.shape]);
        maxLiftedHeight = Math.max(maxLiftedHeight, heldObj.z_lift);
      }
    } else {
      if (actionName === "PICK" || phaseName === "GRASP") {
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
          if (
            armZ <= graspZ + 0.075 &&
            armGrip <= targetGrip + 0.24 &&
            gripperCmd < 0.68
          ) {
            heldObjId = bestObj.id;
            graspedEverId = bestObj.id;
            contact = 1.0;
          }
        }
      }
      if (heldObjId === null && armZ <= 0.28 && Math.abs(armX - prevX) > 0.025) {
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
              pushedEver = true;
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

  let outcome: EpisodeResponse["outcome"] = "INCOMPLETE";
  if (heldObjId !== null && maxLiftedHeight >= 0.35) outcome = "PICKED";
  else if (pushedEver) outcome = "PUSHED";
  else if (steps.length > 0 && steps[steps.length - 1].phase === "HOLD") outcome = "HELD";

  return {
    episode_id: episodeId,
    device: "browser-ts",
    total_elapsed_ms: roundTo(totalMs, 2),
    prompt,
    interventions,
    outcome,
    grasped_object_id: graspedEverId,
    max_lifted_height: roundTo(maxLiftedHeight, 3),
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

  const { weights, labels } = bundle;
  const specs: Record<
    NeuronLayer,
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
      actFn: "ReLU",
      inputLabels: labels.fusion,
      outLabels: labels.hidden_1,
      prefix: "H1",
    },
    hidden_2: {
      weight: weights["policy_hidden_2.weight"],
      bias: weights["policy_hidden_2.bias"],
      actFn: "ReLU",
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
  const x = cached.stepCaches[stepIdx][layer];
  const wRow = spec.weight[index];
  const bias = spec.bias[index];

  const terms: NeuronContribution[] = wRow.map((wi, i) => ({
    index: i,
    label: spec.inputLabels[i],
    input: roundTo(x[i], 4),
    weight: roundTo(wi, 4),
    contribution: roundTo(x[i] * wi, 4),
  }));
  terms.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

  let preVal = bias;
  for (let i = 0; i < wRow.length; i++) {
    preVal += wRow[i] * x[i];
  }

  let actFn = spec.actFn;
  let postVal = preVal;
  if (actFn === "ReLU") {
    postVal = Math.max(0.0, preVal);
  } else if (actFn === "Tanh/Sigmoid") {
    postVal = index === 3 ? sigmoid(preVal) : Math.tanh(preVal);
    actFn = index === 3 ? "Sigmoid" : "Tanh";
  }

  const key = `${layer}:${index}`;
  const intervened = key in cached.interventions;
  if (intervened) {
    postVal = cached.interventions[key];
  }

  const isHead =
    layer === "action_head" || layer === "phase_head" || layer === "motor_head";
  const code = isHead
    ? spec.outLabels[index]
    : `${spec.prefix}-${String(index + 1).padStart(2, "0")}`;
  const labelStr = isHead ? code : `${code} (${spec.outLabels[index]})`;

  return {
    layer,
    index,
    step: stepIdx,
    label: labelStr,
    semantic_label: spec.outLabels[index],
    inference_id: episodeId,
    activation_fn: actFn,
    bias: roundTo(bias, 4),
    pre_activation: roundTo(preVal, 4),
    activation: roundTo(postVal, 4),
    intervened,
    contributions: terms,
  };
}
