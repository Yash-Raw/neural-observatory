import type { AttentionSource, NeuronLayer } from "../types";

export type PaperCategory = "vlm" | "control" | "vla" | "data";

export type PaperRef = {
  id: string;
  citeLabel: string;
  title: string;
  authors: string;
  year: number;
  arxivId?: string;
  url: string;
  category: PaperCategory;
  takeaway: string;
};

export type ChapterId = "vlm" | "vla" | "robotics" | "lab" | "papers";

export type SceneKey = "single_cup" | "cluttered" | "cup_vs_bowl";

export type LabPreset = {
  id: string;
  title: string;
  tag: string;
  scene: SceneKey;
  prompt: string;
  attentionSource?: AttentionSource;
  interventions?: Record<string, number>;
  inspectNeuron?: { layer: NeuronLayer; index: number };
  watchFor: string;
  conceptSummary: string;
  paperIds: string[];
};

export type ChapterPoint = {
  label: string;
  title: string;
  body: string;
  paperIds: string[];
};

export type ChapterSpec = {
  id: Exclude<ChapterId, "papers">;
  index: string;
  navTitle: string;
  readTime: string;
  headline: string;
  lead: string;
  points: ChapterPoint[];
  deepDiveTitle: string;
  deepDiveItems: { heading: string; body: string; paperIds?: string[] }[];
  bridgePresetId: string;
  bridgeCta: string;
};

export type VlaModelRow = {
  name: string;
  year: string;
  backbone: string;
  actionHead: string;
  speedOrScale: string;
  openWeights: "Open" | "Closed";
  paperId: string;
};

export const PAPERS: Record<string, PaperRef> = {
  vit: {
    id: "vit",
    citeLabel: "Dosovitskiy '20",
    title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
    authors: "Dosovitskiy, Beyer, Kolesnikov et al.",
    year: 2020,
    arxivId: "2010.11929",
    url: "https://arxiv.org/abs/2010.11929",
    category: "vlm",
    takeaway: "Splits images into 16×16 patch tokens so standard Transformers can process vision without CNNs.",
  },
  clip: {
    id: "clip",
    citeLabel: "Radford '21",
    title: "Learning Transferable Visual Models From Natural Language Supervision",
    authors: "Radford, Kim, Hallacy et al. (OpenAI)",
    year: 2021,
    arxivId: "2103.00020",
    url: "https://arxiv.org/abs/2103.00020",
    category: "vlm",
    takeaway: "Aligns images and captions into a shared embedding space via contrastive learning on 400M web pairs.",
  },
  flamingo: {
    id: "flamingo",
    citeLabel: "Alayrac '22",
    title: "Flamingo: a Visual Language Model for Few-Shot Learning",
    authors: "Alayrac, Donahue, Luc et al. (DeepMind)",
    year: 2022,
    arxivId: "2204.14198",
    url: "https://arxiv.org/abs/2204.14198",
    category: "vlm",
    takeaway: "Bridges frozen vision encoders and LLMs using a Perceiver Resampler and gated cross-attention layers.",
  },
  blip2: {
    id: "blip2",
    citeLabel: "Li '23",
    title: "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and LLMs",
    authors: "Li, Li, Savarese, Hoi (Salesforce)",
    year: 2023,
    arxivId: "2301.12597",
    url: "https://arxiv.org/abs/2301.12597",
    category: "vlm",
    takeaway: "Introduces a lightweight Q-Former with learnable queries to distill visual features for a frozen LLM.",
  },
  siglip: {
    id: "siglip",
    citeLabel: "Zhai '23",
    title: "Sigmoid Loss for Language Image Pre-Training",
    authors: "Zhai, Mustafa, Kolesnikov, Beyer (Google)",
    year: 2023,
    arxivId: "2303.15343",
    url: "https://arxiv.org/abs/2303.15343",
    category: "vlm",
    takeaway: "Replaces global softmax contrastive loss with pairwise sigmoid loss; powers modern VLAs like OpenVLA and π₀.",
  },
  dinov2: {
    id: "dinov2",
    citeLabel: "Oquab '23",
    title: "DINOv2: Learning Robust Visual Features without Supervision",
    authors: "Oquab, Darcet, Moutakanni et al. (Meta)",
    year: 2023,
    arxivId: "2304.07193",
    url: "https://arxiv.org/abs/2304.07193",
    category: "vlm",
    takeaway: "Self-supervised vision encoder capturing fine spatial geometry—paired with SigLIP for robotic manipulation.",
  },
  llava: {
    id: "llava",
    citeLabel: "Liu '23",
    title: "Visual Instruction Tuning (LLaVA)",
    authors: "Liu, Li, Wu, Lee",
    year: 2023,
    arxivId: "2304.08485",
    url: "https://arxiv.org/abs/2304.08485",
    category: "vlm",
    takeaway: "Shows a simple linear/MLP projector plus visual instruction tuning cleanly connects a vision encoder to an LLM.",
  },
  paligemma: {
    id: "paligemma",
    citeLabel: "Beyer '24",
    title: "PaliGemma: A versatile 3B VLM for transfer",
    authors: "Beyer, Steiner, Susano Pinto et al. (Google)",
    year: 2024,
    arxivId: "2407.07726",
    url: "https://arxiv.org/abs/2407.07726",
    category: "vlm",
    takeaway: "Compact 3B open VLM (SigLIP-So400m + Gemma-2B) engineered for transfer to localization and robot VLAs.",
  },
  siglip2: {
    id: "siglip2",
    citeLabel: "Tschannen '25",
    title: "SigLIP 2: Multilingual Vision-Language Encoders with Improved Localization and Dense Features",
    authors: "Tschannen, Gritsenko, Wang et al. (Google)",
    year: 2025,
    arxivId: "2502.14786",
    url: "https://arxiv.org/abs/2502.14786",
    category: "vlm",
    takeaway: "Adds captioning and self-distillation to SigLIP for sharper spatial localization and dense visual features.",
  },
  rt1: {
    id: "rt1",
    citeLabel: "Brohan '22",
    title: "RT-1: Robotics Transformer for Real-World Control at Scale",
    authors: "Brohan, Brown, Carbajal et al. (Google)",
    year: 2022,
    arxivId: "2212.06817",
    url: "https://arxiv.org/abs/2212.06817",
    category: "control",
    takeaway: "Proved multi-task Transformers trained on 17 months of real robot data generalize across unseen objects.",
  },
  diffusion_policy: {
    id: "diffusion_policy",
    citeLabel: "Chi '23",
    title: "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion",
    authors: "Chi, Xu, Feng et al. (Columbia / MIT / TRI)",
    year: 2023,
    arxivId: "2303.04137",
    url: "https://arxiv.org/abs/2303.04137",
    category: "control",
    takeaway: "Generates actions via conditional denoising (+46.9% avg. gain), cleanly handling multimodal trajectories.",
  },
  act: {
    id: "act",
    citeLabel: "Zhao '23",
    title: "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT / ALOHA)",
    authors: "Zhao, Kumar, Levine, Finn (Stanford)",
    year: 2023,
    arxivId: "2304.13705",
    url: "https://arxiv.org/abs/2304.13705",
    category: "control",
    takeaway: "Introduces Action Chunking at 50 Hz with temporal ensembling, curbing compounding imitation errors.",
  },
  rt2: {
    id: "rt2",
    citeLabel: "Brohan '23",
    title: "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control",
    authors: "Brohan, Brown, Carbajal et al. (Google DeepMind)",
    year: 2023,
    arxivId: "2307.15818",
    url: "https://arxiv.org/abs/2307.15818",
    category: "vla",
    takeaway: "Coined 'VLA': expresses 256-bin robot actions as text tokens inside a 55B web-pretrained VLM (1–5 Hz).",
  },
  oxe: {
    id: "oxe",
    citeLabel: "O'Neill '23",
    title: "Open X-Embodiment: Robotic Learning Datasets and RT-X Models",
    authors: "Open X-Embodiment Collaboration (30+ institutions)",
    year: 2023,
    arxivId: "2310.08864",
    url: "https://arxiv.org/abs/2310.08864",
    category: "data",
    takeaway: "Unified 1M+ trajectories across 22 robot embodiments, demonstrating positive cross-robot transfer.",
  },
  droid: {
    id: "droid",
    citeLabel: "Khazatsky '24",
    title: "DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset",
    authors: "Khazatsky, Pertsch, Nair et al.",
    year: 2024,
    arxivId: "2403.12945",
    url: "https://arxiv.org/abs/2403.12945",
    category: "data",
    takeaway: "76k real trajectories (350 hours) across 564 everyday scenes to overcome narrow lab-tabletop overfitting.",
  },
  octo: {
    id: "octo",
    citeLabel: "Ghosh '24",
    title: "Octo: An Open-Source Generalist Robot Policy",
    authors: "Octo Model Team (UC Berkeley / Stanford / CMU)",
    year: 2024,
    arxivId: "2405.12213",
    url: "https://arxiv.org/abs/2405.12213",
    category: "vla",
    takeaway: "Open Transformer policy trained on 800k OXE episodes with modular diffusion/discrete action heads.",
  },
  openvla: {
    id: "openvla",
    citeLabel: "Kim '24",
    title: "OpenVLA: An Open-Source Vision-Language-Action Model",
    authors: "Kim, Pertsch, Karamcheti et al. (Stanford / Berkeley)",
    year: 2024,
    arxivId: "2406.09246",
    url: "https://arxiv.org/abs/2406.09246",
    category: "vla",
    takeaway: "7B open VLA fusing SigLIP + DINOv2 with Llama 2 (970k episodes, ~6 Hz); beat 55B RT-2-X by +16.5%.",
  },
  pi0: {
    id: "pi0",
    citeLabel: "Black '24",
    title: "π₀: A Vision-Language-Action Flow Model for General Robot Control",
    authors: "Black, Brown, Driess et al. (Physical Intelligence)",
    year: 2024,
    arxivId: "2410.24164",
    url: "https://arxiv.org/abs/2410.24164",
    category: "vla",
    takeaway: "Pairs PaliGemma-3B with a 300M continuous flow-matching Action Expert for 50 Hz dexterous manipulation.",
  },
  fast: {
    id: "fast",
    citeLabel: "Pertsch '25",
    title: "FAST: Efficient Action Tokenization for Vision-Language-Action Models",
    authors: "Pertsch, Stachowicz, Ichter et al. (PI / Berkeley / Stanford)",
    year: 2025,
    arxivId: "2501.09747",
    url: "https://arxiv.org/abs/2501.09747",
    category: "control",
    takeaway: "Compresses action chunks with DCT + BPE tokens, matching diffusion dexterity at up to 5× faster training.",
  },
  openvla_oft: {
    id: "openvla_oft",
    citeLabel: "Kim '25",
    title: "Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success (OpenVLA-OFT)",
    authors: "Kim, Finn, Liang (Stanford)",
    year: 2025,
    arxivId: "2502.19645",
    url: "https://arxiv.org/abs/2502.19645",
    category: "control",
    takeaway: "Parallel decoding + chunking + continuous outputs raised OpenVLA LIBERO success 76.5%→97.1% at 26× speed.",
  },
  groot_n1: {
    id: "groot_n1",
    citeLabel: "NVIDIA '25",
    title: "GR00T N1: An Open Foundation Model for Generalist Humanoid Robots",
    authors: "Bjorck et al. (NVIDIA)",
    year: 2025,
    arxivId: "2503.14734",
    url: "https://arxiv.org/abs/2503.14734",
    category: "vla",
    takeaway: "Dual-system 2.2B humanoid VLA: Eagle-2 VLM (System 2, 10 Hz) + DiT flow-matching action module (System 1).",
  },
  gemini_robotics: {
    id: "gemini_robotics",
    citeLabel: "DeepMind '25",
    title: "Gemini Robotics: Bringing AI into the Physical World",
    authors: "Gemini Robotics Team (Google DeepMind)",
    year: 2025,
    arxivId: "2503.20020",
    url: "https://arxiv.org/abs/2503.20020",
    category: "vla",
    takeaway: "Gemini 2.0 Embodied Reasoning (3D pointing & grasp planning) paired with a local 50 Hz action decoder.",
  },
  pi05: {
    id: "pi05",
    citeLabel: "Black '25a",
    title: "π₀.₅: a Vision-Language-Action Model with Open-World Generalization",
    authors: "Black, Brown et al. (Physical Intelligence)",
    year: 2025,
    arxivId: "2504.16054",
    url: "https://arxiv.org/abs/2504.16054",
    category: "vla",
    takeaway: "Co-trains across multi-robot trajectories, web VQA, and subtask prediction to generalize to unseen homes.",
  },
  smolvla: {
    id: "smolvla",
    citeLabel: "Shukor '25",
    title: "SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics",
    authors: "Shukor, Aubakirova, Capuano et al. (Hugging Face)",
    year: 2025,
    arxivId: "2506.01844",
    url: "https://arxiv.org/abs/2506.01844",
    category: "vla",
    takeaway: "450M compact VLA (frozen 16-layer VLM + 100M flow expert + async inference) trained on community LeRobot data.",
  },
  rtc: {
    id: "rtc",
    citeLabel: "Black '25b",
    title: "Real-Time Execution of Action Chunking Flow Policies (RTC)",
    authors: "Black, Galliker, Levine (Physical Intelligence / UC Berkeley)",
    year: 2025,
    arxivId: "2506.07339",
    url: "https://arxiv.org/abs/2506.07339",
    category: "control",
    takeaway: "Inference-time async chunking that freezes imminent steps and inpaints the rest to eliminate latency pauses.",
  },
  helix: {
    id: "helix",
    citeLabel: "Figure AI '25",
    title: "Helix: A Vision-Language-Action Model for Generalist Humanoid Control",
    authors: "Figure AI Engineering Team",
    year: 2025,
    url: "https://www.figure.ai/news/helix",
    category: "vla",
    takeaway: "Onboard dual-system humanoid VLA pairing a 7B System 2 VLM (7–9 Hz) with an 80M System 1 policy (200 Hz).",
  },
};

export const PAPER_LIST: PaperRef[] = Object.values(PAPERS);

export const LAB_PRESETS: Record<string, LabPreset> = {
  grounding: {
    id: "grounding",
    title: "Watch Language Grounding in Clutter",
    tag: "VLM CROSS-ATTENTION",
    scene: "cluttered",
    prompt: "Pick up the red cup",
    attentionSource: { kind: "token", index: 1 },
    watchFor:
      "Notice two red objects on the desk (cup & block). Switch token tabs between \"red\" and \"cup\" in Panel 01 to see how cross-attention isolates the cup.",
    conceptSummary:
      "Demonstrates how visual patch features and language tokens intersect in cross-attention to disambiguate color vs. shape.",
    paperIds: ["vit", "clip", "flamingo"],
  },
  target_switch: {
    id: "target_switch",
    title: "Same Pixels, Different Motor Policy",
    tag: "VLA ACTION CONTROL",
    scene: "cluttered",
    prompt: "Push the blue block",
    attentionSource: { kind: "combined" },
    watchFor:
      "The desk layout is identical, yet the instruction re-routes attention to the blue block and shifts the phase sequence from GRASP/LIFT to PUSH_SLIDE.",
    conceptSummary:
      "Shows how language conditioning steers both spatial attention and continuous motor trajectories (ΔX, ΔY, ΔZ, Gripper).",
    paperIds: ["rt2", "openvla", "pi0"],
  },
  closed_loop: {
    id: "closed_loop",
    title: "Follow a Closed-Loop Grasp Cycle",
    tag: "PROPRIOCEPTION & PHASES",
    scene: "single_cup",
    prompt: "Pick up the red cup",
    attentionSource: { kind: "combined" },
    watchFor:
      "Switch Panel 01 to Wrist POV and step through NAVIGATE → DESCEND → GRASP → LIFT. Watch arm_z and contact sensors flip downstream policy neurons.",
    conceptSummary:
      "Illustrates closed-loop embodied control: every step re-encodes updated vision and arm proprioception before choosing the next delta.",
    paperIds: ["act", "pi0", "rtc"],
  },
  ablation: {
    id: "ablation",
    title: "Break a Neuron: Causal Failure Mode",
    tag: "MECHANISTIC ABLATION",
    scene: "cluttered",
    prompt: "Pick up the red cup",
    interventions: { "hidden_2:12": 0.0 },
    inspectNeuron: { layer: "hidden_2", index: 12 },
    watchFor:
      "Neuron H2-13 ('lift upward +ΔZ') is clamped to 0.0. Watch the arm reach and grasp, then compare the trajectory when you click 'Restore natural weights'.",
    conceptSummary:
      "Proves causal specialization inside a neural policy—and why safety guards matter when a single internal pathway malfunctions.",
    paperIds: ["openvla", "groot_n1"],
  },
};

export const LAB_PRESET_LIST: LabPreset[] = [
  LAB_PRESETS.grounding,
  LAB_PRESETS.target_switch,
  LAB_PRESETS.closed_loop,
  LAB_PRESETS.ablation,
];

export const VLA_MODEL_TABLE: VlaModelRow[] = [
  {
    name: "RT-2 (PaLI-X)",
    year: "2023",
    backbone: "PaLI-X 55B VLM",
    actionHead: "256-bin text tokens",
    speedOrScale: "1–3 Hz (55B) · 5 Hz (5B)",
    openWeights: "Closed",
    paperId: "rt2",
  },
  {
    name: "Octo",
    year: "2024",
    backbone: "Custom Transformer (93M)",
    actionHead: "Modular diffusion / discrete",
    speedOrScale: "800k OXE episodes",
    openWeights: "Open",
    paperId: "octo",
  },
  {
    name: "OpenVLA",
    year: "2024",
    backbone: "SigLIP + DINOv2 + Llama 2 7B",
    actionHead: "256-bin tokens (OFT: parallel)",
    speedOrScale: "~6 Hz (RTX 4090) · 26× w/ OFT",
    openWeights: "Open",
    paperId: "openvla",
  },
  {
    name: "π₀ / π₀.₅",
    year: "2024–25",
    backbone: "PaliGemma-3B",
    actionHead: "300M Flow-Matching Expert",
    speedOrScale: "Up to 50 Hz · 50-step chunks",
    openWeights: "Open",
    paperId: "pi0",
  },
  {
    name: "GR00T N1",
    year: "2025",
    backbone: "Eagle-2 VLM (1.34B S2)",
    actionHead: "DiT Flow Matching (S1)",
    speedOrScale: "10 Hz S2 · 63.9 ms / 16-chunk",
    openWeights: "Open",
    paperId: "groot_n1",
  },
  {
    name: "Gemini Robotics",
    year: "2025",
    backbone: "Gemini 2.0 + ER (Cloud)",
    actionHead: "Onboard Action Decoder",
    speedOrScale: "50 Hz effective chunk control",
    openWeights: "Closed",
    paperId: "gemini_robotics",
  },
  {
    name: "SmolVLA",
    year: "2025",
    backbone: "Frozen 16-layer VLM (450M)",
    actionHead: "100M Flow Expert + Async",
    speedOrScale: "Consumer GPU · LeRobot data",
    openWeights: "Open",
    paperId: "smolvla",
  },
  {
    name: "Figure Helix",
    year: "2025",
    backbone: "~7B VLM (System 2)",
    actionHead: "80M Visuomotor Policy (S1)",
    speedOrScale: "7–9 Hz S2 · 200 Hz S1 onboard",
    openWeights: "Closed",
    paperId: "helix",
  },
];

export const CHAPTERS: ChapterSpec[] = [
  {
    id: "vlm",
    index: "01",
    navTitle: "How VLMs See & Read",
    readTime: "3 min",
    headline: "How a Vision-Language Model turns pixels into words",
    lead: "A VLM slices an image into patch tokens and projects them into the same vector space as text so a single Transformer can attend across what it sees and what you ask.",
    points: [
      {
        label: "STEP 1 · PATCHES",
        title: "Images become visual token sequences",
        body: "Vision Transformers cut a camera frame into fixed grid patches (e.g., 16×16 pixels) and embed each patch with its spatial position—turning an image into a sentence of visual tokens.",
        paperIds: ["vit", "dinov2"],
      },
      {
        label: "STEP 2 · ALIGNMENT",
        title: "Contrastive pretraining links concepts to pixels",
        body: "Training on hundreds of millions of web image–caption pairs pulls matching visual and text vectors together. Replacing global softmax (CLIP) with pairwise sigmoid loss (SigLIP) scales cleanly to modern VLAs.",
        paperIds: ["clip", "siglip", "siglip2"],
      },
      {
        label: "STEP 3 · FUSION",
        title: "A connector bridges vision into the LLM",
        body: "Either a compact MLP projects image patches straight into the LLM token prefix (LLaVA, PaliGemma), or cross-attention layers let text queries pull only the visual patches they need (Flamingo, BLIP-2).",
        paperIds: ["llava", "paligemma", "flamingo", "blip2"],
      },
    ],
    deepDiveTitle: "Why robotics VLAs often fuse two vision encoders",
    deepDiveItems: [
      {
        heading: "Semantics vs. 3D Geometry",
        body: "Contrastive encoders like SigLIP know what a 'ceramic mug' means, but can blur fine spatial geometry. OpenVLA concatenates SigLIP with self-supervised DINOv2 patches so the robot knows both object identity and exact table coordinates.",
        paperIds: ["siglip", "dinov2", "openvla"],
      },
      {
        heading: "How this maps to SeqVLA in our Live Lab",
        body: "SeqVLA runs a compact CNN down to an 8×8 patch grid (64 patches) and uses 2-head language-to-vision cross-attention—letting you click every word ('red', 'cup') and inspect exactly where it attends on the 3D desk.",
      },
    ],
    bridgePresetId: "grounding",
    bridgeCta: "Inspect live cross-attention on 'red cup'",
  },
  {
    id: "vla",
    index: "02",
    navTitle: "From VLM to VLA",
    readTime: "4 min",
    headline: "Turning visual understanding into physical motor commands",
    lead: "A Vision-Language-Action model keeps the VLM's semantic brain, feeds in the robot's body state (proprioception), and outputs continuous arm and gripper motions every tick.",
    points: [
      {
        label: "INPUT · EMBODIMENT",
        title: "Vision + language + proprioception enter together",
        body: "Unlike chatbots, a robot must know where its own arm is. VLAs combine camera frames and your prompt with joint angles, end-effector pose, and gripper state so the next move is physically grounded.",
        paperIds: ["rt2", "pi0"],
      },
      {
        label: "OUTPUT · ACTION SPACE",
        title: "Discrete action bins vs. continuous flow experts",
        body: "Early VLAs (RT-2, OpenVLA) quantized each motor axis into 256 text tokens. Newer models either compress trajectories in frequency space (FAST) or attach a flow-matching Action Expert (π₀) for smooth 50 Hz dexterity.",
        paperIds: ["rt2", "openvla", "pi0", "fast"],
      },
      {
        label: "TEMPORAL · CHUNKING",
        title: "Predict a short trajectory chunk, not one fragile step",
        body: "Single-step imitation drifts and stutters under VLM latency. Predicting a chunk of 16–50 future actions (ACT, OpenVLA-OFT) and inpainting asynchronously (RTC) yields fluid, reactive motion.",
        paperIds: ["act", "openvla_oft", "rtc"],
      },
    ],
    deepDiveTitle: "Why naive regression fails on grasps (the multimodal trap)",
    deepDiveItems: [
      {
        heading: "Averaging two good paths creates one collision",
        body: "If demonstrations go either left OR right around an obstacle, standard MSE regression outputs their average—straight into the obstacle. Diffusion Policy and Flow Matching learn a full conditional distribution and commit cleanly to one valid trajectory (+46.9% average gain).",
        paperIds: ["diffusion_policy", "pi0"],
      },
      {
        heading: "Closed-loop readouts in SeqVLA",
        body: "At every timestep, SeqVLA concatenates attended visual features, language intent, and 5-dim arm state [x, y, z, gripper, contact] into a 25-dim vector, then emits both a discrete phase (NAVIGATE → GRASP → LIFT) and continuous motor deltas (ΔX, ΔY, ΔZ, Gripper).",
      },
    ],
    bridgePresetId: "target_switch",
    bridgeCta: "Watch prompt swap change the motor trajectory",
  },
  {
    id: "robotics",
    index: "03",
    navTitle: "VLAs in Real Robotics",
    readTime: "4 min",
    headline: "How billion-parameter models control real hardware at 50–200 Hz",
    lead: "Large VLMs think at 2–10 Hz, while real arms and humanoids need smooth 50–200 Hz reflexes. Modern robotics bridges this gap with dual-system architectures and cross-robot datasets.",
    points: [
      {
        label: "ARCHITECTURE · FAST & SLOW",
        title: "System 2 reasons slowly; System 1 moves fast",
        body: "A pretrained VLM (System 2, 2–10 Hz) interprets scenes and plans subtasks, sending latent intent down to a compact motor policy (System 1, 50–200 Hz) that runs continuous hand-eye coordination.",
        paperIds: ["groot_n1", "helix", "gemini_robotics"],
      },
      {
        label: "DATA · CROSS-EMBODIMENT",
        title: "Robots learn from other robots—and the web",
        body: "Pooling 1M+ trajectories across 22 robot bodies (Open X-Embodiment) and 564 real homes/offices (DROID), plus web VQA and synthetic data (π₀.₅, GR00T N1), unlocks zero-shot transfer to new scenes.",
        paperIds: ["oxe", "droid", "pi05", "groot_n1"],
      },
      {
        label: "REALITY · EDGE & LIMITS",
        title: "Compact models, latency, and physical failure modes",
        body: "Small VLAs like SmolVLA (450M) now run on single consumer GPUs. Yet open challenges remain: occlusion, lighting shifts, contact-rich slip without tactile skin, and hard safety bounds.",
        paperIds: ["smolvla", "rtc"],
      },
    ],
    deepDiveTitle: "Compare 8 landmark VLA systems (verified specs)",
    deepDiveItems: [
      {
        heading: "How the field evolved (2023 → 2026)",
        body: "In three years, VLAs shifted from 55B closed 1–3 Hz tokenizers (RT-2) to compact dual-system and flow-matching architectures (π₀, GR00T N1, Helix, SmolVLA) running smoothly at 50–200 Hz—many with open weights.",
        paperIds: ["rt2", "openvla", "pi0", "groot_n1", "smolvla"],
      },
    ],
    bridgePresetId: "closed_loop",
    bridgeCta: "Step through closed-loop control & Wrist POV",
  },
  {
    id: "lab",
    index: "04",
    navTitle: "Guided Lab Experiments",
    readTime: "Hands-on",
    headline: "Test every concept live inside the SeqVLA microscope",
    lead: "Pick any guided experiment below to open the Live 3D Lab pre-configured with a real PyTorch forward pass, spatial attention overlay, or causal neuron knockout.",
    points: [],
    deepDiveTitle: "Honest scope note: SeqVLA vs. billion-parameter production VLAs",
    deepDiveItems: [
      {
        heading: "A transparent glass-box miniature",
        body: "Production VLAs (OpenVLA 7B, π₀ 3.3B, GR00T N1 2.2B) have billions of opaque weights. SeqVLA uses the same structural stages—visual patches, multi-head vision-language cross-attention, proprioception fusion, policy layers, and closed-loop motor heads—compressed to 40 policy neurons so you can inspect every single wᵢ·xᵢ term and knock out units causally.",
      },
    ],
    bridgePresetId: "ablation",
    bridgeCta: "Launch Causal Neuron Knockout Lab",
  },
];
