import type { AttentionSource, NeuronLayer, PerturbationSpec } from "../types";

export type PaperCategory = "vlm" | "control" | "vla" | "reasoning" | "data";
export type PaperVenue = "Peer-Reviewed" | "arXiv Preprint" | "Tech Blog";

export type PaperRef = {
  id: string;
  citeLabel: string;
  title: string;
  authors: string;
  year: number;
  venue: PaperVenue;
  arxivId?: string;
  url: string;
  category: PaperCategory;
  takeaway: string;
};

export type ChapterId = "vlm" | "vla" | "solving" | "robotics" | "lab" | "papers";

export type SceneKey = "single_cup" | "cluttered" | "cup_vs_bowl";

export type LabPreset = {
  id: string;
  title: string;
  tag: string;
  scene: SceneKey;
  prompt: string;
  attentionSource?: AttentionSource;
  interventions?: Record<string, number>;
  perturbations?: PerturbationSpec[];
  openLoopFrozenVision?: boolean;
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

export type DeepDiveItem = {
  heading: string;
  formula?: string;
  body: string;
  paperIds?: string[];
};

export type DeepDiveTab = {
  id: string;
  label: string;
  items: DeepDiveItem[];
  showModelTable?: boolean;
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
  deepDiveTabs: DeepDiveTab[];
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
    venue: "Peer-Reviewed",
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
    venue: "Peer-Reviewed",
    arxivId: "2103.00020",
    url: "https://arxiv.org/abs/2103.00020",
    category: "vlm",
    takeaway: "Aligns images and captions into a shared embedding space via contrastive learning on 400M web pairs.",
  },
  saycan: {
    id: "saycan",
    citeLabel: "Ahn '22",
    title: "Do As I Can, Not As I Say: Grounding Language in Robotic Affordances (SayCan)",
    authors: "Ahn, Brohan, Brown et al. (Google)",
    year: 2022,
    venue: "Peer-Reviewed",
    arxivId: "2204.01691",
    url: "https://arxiv.org/abs/2204.01691",
    category: "reasoning",
    takeaway: "Grounds high-level LLM plans in physical robot feasibility by multiplying language scores with learned affordance values.",
  },
  flamingo: {
    id: "flamingo",
    citeLabel: "Alayrac '22",
    title: "Flamingo: a Visual Language Model for Few-Shot Learning",
    authors: "Alayrac, Donahue, Luc et al. (DeepMind)",
    year: 2022,
    venue: "Peer-Reviewed",
    arxivId: "2204.14198",
    url: "https://arxiv.org/abs/2204.14198",
    category: "vlm",
    takeaway: "Bridges frozen vision encoders and LLMs using a Perceiver Resampler and gated cross-attention layers.",
  },
  rt1: {
    id: "rt1",
    citeLabel: "Brohan '22",
    title: "RT-1: Robotics Transformer for Real-World Control at Scale",
    authors: "Brohan, Brown, Carbajal et al. (Google)",
    year: 2022,
    venue: "Peer-Reviewed",
    arxivId: "2212.06817",
    url: "https://arxiv.org/abs/2212.06817",
    category: "control",
    takeaway: "Proved multi-task Transformers trained on 17 months of real robot data generalize across unseen objects.",
  },
  blip2: {
    id: "blip2",
    citeLabel: "Li '23",
    title: "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models",
    authors: "Li, Li, Savarese, Hoi (Salesforce)",
    year: 2023,
    venue: "Peer-Reviewed",
    arxivId: "2301.12597",
    url: "https://arxiv.org/abs/2301.12597",
    category: "vlm",
    takeaway: "Introduces a lightweight Q-Former with learnable queries to distill visual features for a frozen LLM.",
  },
  palme: {
    id: "palme",
    citeLabel: "Driess '23",
    title: "PaLM-E: An Embodied Multimodal Language Model",
    authors: "Driess, Xia, Sajjadi et al. (Google / TU Berlin)",
    year: 2023,
    venue: "Peer-Reviewed",
    arxivId: "2303.03378",
    url: "https://arxiv.org/abs/2303.03378",
    category: "reasoning",
    takeaway: "Injects continuous visual and robot state sensors directly into a large LLM token stream for embodied sequential planning.",
  },
  diffusion_policy: {
    id: "diffusion_policy",
    citeLabel: "Chi '23",
    title: "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion",
    authors: "Chi, Xu, Feng et al. (Columbia / MIT / TRI)",
    year: 2023,
    venue: "Peer-Reviewed",
    arxivId: "2303.04137",
    url: "https://arxiv.org/abs/2303.04137",
    category: "control",
    takeaway: "Generates actions via conditional denoising (+46.9% avg. gain across 15 tasks / 4 benchmarks), cleanly handling multimodal trajectories.",
  },
  siglip: {
    id: "siglip",
    citeLabel: "Zhai '23",
    title: "Sigmoid Loss for Language Image Pre-Training",
    authors: "Zhai, Mustafa, Kolesnikov, Beyer (Google)",
    year: 2023,
    venue: "Peer-Reviewed",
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
    venue: "Peer-Reviewed",
    arxivId: "2304.07193",
    url: "https://arxiv.org/abs/2304.07193",
    category: "vlm",
    takeaway: "Self-supervised vision encoder capturing fine spatial geometry—paired with SigLIP for robotic manipulation.",
  },
  llava: {
    id: "llava",
    citeLabel: "Liu '23a",
    title: "Visual Instruction Tuning (LLaVA)",
    authors: "Liu, Li, Wu, Lee",
    year: 2023,
    venue: "Peer-Reviewed",
    arxivId: "2304.08485",
    url: "https://arxiv.org/abs/2304.08485",
    category: "vlm",
    takeaway: "Shows a single linear projection matrix plus visual instruction tuning cleanly connects a vision encoder to an LLM.",
  },
  llava15: {
    id: "llava15",
    citeLabel: "Liu '23b",
    title: "Improved Baselines with Visual Instruction Tuning (LLaVA-1.5)",
    authors: "Liu, Li, Li, Lee",
    year: 2023,
    venue: "Peer-Reviewed",
    arxivId: "2310.03744",
    url: "https://arxiv.org/abs/2310.03744",
    category: "vlm",
    takeaway: "Upgrades LLaVA's linear connector to a 2-layer GELU MLP projector, establishing the modern prefix-MLP recipe.",
  },
  act: {
    id: "act",
    citeLabel: "Zhao '23",
    title: "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT / ALOHA)",
    authors: "Zhao, Kumar, Levine, Finn (Stanford)",
    year: 2023,
    venue: "Peer-Reviewed",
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
    venue: "Peer-Reviewed",
    arxivId: "2307.15818",
    url: "https://arxiv.org/abs/2307.15818",
    category: "vla",
    takeaway: "Coined 'VLA': expresses 256-bin robot actions as text tokens inside PaLI-X 55B (1–3 Hz) and 5B (5 Hz) VLMs.",
  },
  oxe: {
    id: "oxe",
    citeLabel: "O'Neill '23",
    title: "Open X-Embodiment: Robotic Learning Datasets and RT-X Models",
    authors: "Open X-Embodiment Collaboration (30+ institutions)",
    year: 2023,
    venue: "Peer-Reviewed",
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
    venue: "Peer-Reviewed",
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
    venue: "Peer-Reviewed",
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
    venue: "Peer-Reviewed",
    arxivId: "2406.09246",
    url: "https://arxiv.org/abs/2406.09246",
    category: "vla",
    takeaway: "7B open VLA fusing SigLIP + DINOv2 with Llama 2 (970k episodes, ~6 Hz); beat 55B RT-2-X by +16.5%.",
  },
  paligemma: {
    id: "paligemma",
    citeLabel: "Beyer '24",
    title: "PaliGemma: A versatile 3B VLM for transfer",
    authors: "Beyer, Steiner, Susano Pinto et al. (Google)",
    year: 2024,
    venue: "arXiv Preprint",
    arxivId: "2407.07726",
    url: "https://arxiv.org/abs/2407.07726",
    category: "vlm",
    takeaway: "Compact 3B open VLM (SigLIP-So400m + single linear projection + Gemma-2B) engineered for transfer to localization and robot VLAs.",
  },
  ecot: {
    id: "ecot",
    citeLabel: "Zawalski '24",
    title: "Robotic Control via Embodied Chain-of-Thought Reasoning (ECoT)",
    authors: "Zawalski, Chen, Pertsch et al. (UC Berkeley / Stanford)",
    year: 2024,
    venue: "Peer-Reviewed",
    arxivId: "2407.08693",
    url: "https://arxiv.org/abs/2407.08693",
    category: "reasoning",
    takeaway: "Trains VLAs to reason through plans, sub-tasks, and object bounding boxes before acting—boosting OpenVLA by +28% with zero extra robot data.",
  },
  rdt1b: {
    id: "rdt1b",
    citeLabel: "Liu '24",
    title: "RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation",
    authors: "Liu, Wu, Li et al. (Tsinghua)",
    year: 2024,
    venue: "Peer-Reviewed",
    arxivId: "2410.07864",
    url: "https://arxiv.org/abs/2410.07864",
    category: "vla",
    takeaway: "1.2B Robotics Diffusion Transformer (+ frozen SigLIP & T5-XXL encoders) with a unified physical action space for dual-arm dexterity.",
  },
  pi0: {
    id: "pi0",
    citeLabel: "Black '24",
    title: "π₀: A Vision-Language-Action Flow Model for General Robot Control",
    authors: "Black, Brown, Driess et al. (Physical Intelligence)",
    year: 2024,
    venue: "Peer-Reviewed",
    arxivId: "2410.24164",
    url: "https://arxiv.org/abs/2410.24164",
    category: "vla",
    takeaway: "Pairs PaliGemma-3B with a 300M continuous flow-matching Action Expert for 50 Hz dexterous manipulation (open checkpoints via openpi).",
  },
  fast: {
    id: "fast",
    citeLabel: "Pertsch '25",
    title: "FAST: Efficient Action Tokenization for Vision-Language-Action Models",
    authors: "Pertsch, Stachowicz, Ichter et al. (PI / Berkeley / Stanford)",
    year: 2025,
    venue: "Peer-Reviewed",
    arxivId: "2501.09747",
    url: "https://arxiv.org/abs/2501.09747",
    category: "control",
    takeaway: "Compresses action chunks with DCT + 1,024-token BPE vocabulary, matching diffusion dexterity at up to 5× faster training.",
  },
  siglip2: {
    id: "siglip2",
    citeLabel: "Tschannen '25",
    title: "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features",
    authors: "Tschannen, Gritsenko, Wang et al. (Google)",
    year: 2025,
    venue: "arXiv Preprint",
    arxivId: "2502.14786",
    url: "https://arxiv.org/abs/2502.14786",
    category: "vlm",
    takeaway: "Adds captioning and self-distillation to SigLIP for sharper spatial localization and dense visual features.",
  },
  openvla_oft: {
    id: "openvla_oft",
    citeLabel: "Kim '25",
    title: "Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success (OpenVLA-OFT)",
    authors: "Kim, Finn, Liang (Stanford)",
    year: 2025,
    venue: "Peer-Reviewed",
    arxivId: "2502.19645",
    url: "https://arxiv.org/abs/2502.19645",
    category: "control",
    takeaway: "Parallel decoding + chunking (K=8 on LIBERO) + continuous L1 outputs raised OpenVLA LIBERO success 76.5%→97.1% at 26× speed.",
  },
  groot_n1: {
    id: "groot_n1",
    citeLabel: "NVIDIA '25",
    title: "GR00T N1: An Open Foundation Model for Generalist Humanoid Robots",
    authors: "Bjorck et al. (NVIDIA)",
    year: 2025,
    venue: "arXiv Preprint",
    arxivId: "2503.14734",
    url: "https://arxiv.org/abs/2503.14734",
    category: "vla",
    takeaway: "Dual-system 2.2B humanoid VLA: Eagle-2 VLM (System 2, 1.34B @ 10 Hz) + DiT flow-matching action module (63.9 ms / 16-chunk).",
  },
  gemini_robotics: {
    id: "gemini_robotics",
    citeLabel: "DeepMind '25",
    title: "Gemini Robotics: Bringing AI into the Physical World",
    authors: "Gemini Robotics Team (Google DeepMind)",
    year: 2025,
    venue: "arXiv Preprint",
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
    venue: "arXiv Preprint",
    arxivId: "2504.16054",
    url: "https://arxiv.org/abs/2504.16054",
    category: "vla",
    takeaway: "Co-trains across multi-robot trajectories, web VQA, and subtask prediction to generalize to unseen homes (open weights in openpi).",
  },
  smolvla: {
    id: "smolvla",
    citeLabel: "Shukor '25",
    title: "SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics",
    authors: "Shukor, Aubakirova, Capuano et al. (Hugging Face)",
    year: 2025,
    venue: "arXiv Preprint",
    arxivId: "2506.01844",
    url: "https://arxiv.org/abs/2506.01844",
    category: "vla",
    takeaway: "450M total compact VLA (~350M frozen 16-layer SmolVLM-2 backbone + ~100M flow expert + async inference) trained on LeRobot data.",
  },
  rtc: {
    id: "rtc",
    citeLabel: "Black '25b",
    title: "Real-Time Execution of Action Chunking Flow Policies (RTC)",
    authors: "Black, Galliker, Levine (Physical Intelligence / UC Berkeley)",
    year: 2025,
    venue: "arXiv Preprint",
    arxivId: "2506.07339",
    url: "https://arxiv.org/abs/2506.07339",
    category: "control",
    takeaway: "Inference-time async chunking that freezes imminent steps and inpaints the rest to eliminate latency pauses.",
  },
  vla_mech_interp: {
    id: "vla_mech_interp",
    citeLabel: "Häon '25",
    title: "Mechanistic Interpretability for Steering Vision-Language-Action Models",
    authors: "Häon, Tazi, Bajcsy et al. (UC Berkeley)",
    year: 2025,
    venue: "Peer-Reviewed",
    arxivId: "2509.00328",
    url: "https://arxiv.org/abs/2509.00328",
    category: "reasoning",
    takeaway: "CoRL 2025 study showing how internal VLA activations encode interpretable motor/semantic features that can be causally steered at inference.",
  },
  pi06: {
    id: "pi06",
    citeLabel: "Amin '25",
    title: "π*₀.₆: a VLA That Learns From Experience (RECAP)",
    authors: "Physical Intelligence, Amin, Aniceto et al.",
    year: 2025,
    venue: "arXiv Preprint",
    arxivId: "2511.14759",
    url: "https://arxiv.org/abs/2511.14759",
    category: "reasoning",
    takeaway: "Closed-weight Gemma 3 4B + 860M Flow Expert + ~670M Value Net trained with advantage-conditioned RL (RECAP)—more than doubling throughput and halving failures.",
  },
  helix: {
    id: "helix",
    citeLabel: "Figure AI '25",
    title: "Helix: A Vision-Language-Action Model for Generalist Humanoid Control",
    authors: "Figure AI Engineering Team",
    year: 2025,
    venue: "Tech Blog",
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
    title: "Closed-Loop Recovery: Live Step-4 Cup Nudge",
    tag: "PERTURBATION RECOVERY",
    scene: "single_cup",
    prompt: "Pick up the red cup",
    attentionSource: { kind: "combined" },
    perturbations: [{ step: 4, object_id: "cup-red", x: 0.65, y: 0.52 }],
    watchFor:
      "At Step 5, the red cup is nudged across the desk (x: 0.34 → 0.65). Watch the Model-Eye 32×32 inset flash PIXELS SHIFTED as SeqVLA aborts DESCEND, re-enters NAVIGATE, and grasps the moved cup—unlike the dashed frozen-vision open-loop ghost.",
    conceptSummary:
      "Demonstrates true closed-loop visuomotor feedback: re-encoding fresh camera frames mid-reach lets the policy recover automatically from external perturbations.",
    paperIds: ["act", "pi0", "rtc"],
  },
  ablation: {
    id: "ablation",
    title: "Break a Channel: Tactile Blindness Knockout",
    tag: "MECHANISTIC ABLATION",
    scene: "cluttered",
    prompt: "Pick up the red cup",
    interventions: { "fusion:24": 0.0 },
    inspectNeuron: { layer: "fusion", index: 24 },
    watchFor:
      "Channel F-25 ('contact sensor', fusion:24) is clamped to 0.0 via fusion_gate. Watch the arm reach and grasp the red cup, then stall before lifting—compare against the dashed teal natural baseline, or switch failure-mode chips in the strip.",
    conceptSummary:
      "Proves causal necessity inside a closed-loop policy (mirroring real VLA activation steering, Häon et al., CoRL 2025)—and why tactile feedback & safety guards matter.",
    paperIds: ["vla_mech_interp", "openvla", "groot_n1"],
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
    actionHead: "256-bin (OFT: parallel L1)",
    speedOrScale: "~6 Hz (4090) · 26× w/ OFT",
    openWeights: "Open",
    paperId: "openvla",
  },
  {
    name: "RDT-1B",
    year: "2024",
    backbone: "1.2B DiT (+ frozen SigLIP & T5-XXL)",
    actionHead: "Bimanual Diffusion Transformer",
    speedOrScale: "Unified physical action space",
    openWeights: "Open",
    paperId: "rdt1b",
  },
  {
    name: "π₀ / π₀.₅",
    year: "2024–25",
    backbone: "PaliGemma-3B",
    actionHead: "300M Flow Expert",
    speedOrScale: "50 Hz · openpi checkpoints",
    openWeights: "Open",
    paperId: "pi0",
  },
  {
    name: "π*₀.₆ (RECAP)",
    year: "2025",
    backbone: "Gemma 3 4B + SigLIP",
    actionHead: "860M Flow Expert + 670M Value Net",
    speedOrScale: "50 Hz · >2× throughput w/ RL",
    openWeights: "Closed",
    paperId: "pi06",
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
    backbone: "SmolVLM-2 (16L, ~350M · 450M total)",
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
        body: "Either a linear (LLaVA-1.0, PaliGemma) or 2-layer MLP (LLaVA-1.5) projector maps image patches straight into the LLM token prefix, or cross-attention layers let text queries pull only the visual patches they need (Flamingo, BLIP-2).",
        paperIds: ["llava", "llava15", "paligemma", "flamingo", "blip2"],
      },
    ],
    deepDiveTitle: "Math, dual vision encoders & SeqVLA tensor shapes",
    deepDiveTabs: [
      {
        id: "math",
        label: "Math & Loss",
        items: [
          {
            heading: "Patch Tokenization Shapes",
            formula: "Image (H × W × 3)  →  N = (H/P)·(W/P) patches  →  z₀ = [x_p·E] + E_pos",
            body: "A 224×224 RGB image split into 16×16 patches produces 196 visual tokens. High-resolution robotics cameras (e.g. 384×384 or multi-view) quickly generate 500–1,000+ visual tokens, making visual token compression critical for control latency.",
            paperIds: ["vit"],
          },
          {
            heading: "Why SigLIP Replaced CLIP in Modern VLAs",
            formula: "L_SigLIP = −(1/|B|) Σ_{i,j} log σ( y_ij · (t · x_i·y_j + b) ),  y_ij ∈ {−1, +1}",
            body: "CLIP normalizes softmax across every image-text pair in a giant global batch. SigLIP treats each pair as an independent binary classification problem—eliminating cross-GPU all-gather bottlenecks and yielding stronger dense transfer.",
            paperIds: ["clip", "siglip", "siglip2"],
          },
        ],
      },
      {
        id: "spatial",
        label: "Spatial Vision",
        items: [
          {
            heading: "The Semantics vs. 3D Geometry Split",
            body: "Contrastive encoders like SigLIP recognize what a 'ceramic mug' is, but language supervision alone blurs exact 3D boundaries and surface normals. OpenVLA concatenates SigLIP with self-supervised DINOv2 patches channel-wise so the policy sees both object identity and precise grasp geometry.",
            paperIds: ["siglip", "dinov2", "openvla"],
          },
          {
            heading: "Prefix Projection vs. Query Bottlenecks",
            body: "LLaVA and PaliGemma feed every patch token directly into LLM self-attention (high spatial fidelity, higher compute). Flamingo and BLIP-2 compress frames through cross-attention or learned queries—ideal when ingesting long multi-frame video histories.",
            paperIds: ["llava", "paligemma", "flamingo", "blip2"],
          },
        ],
      },
      {
        id: "seqvla",
        label: "In SeqVLA",
        items: [
          {
            heading: "Transparent 8×8 Causal Per-Token Cross-Attention",
            formula: "3×32×32 2D RGB → Conv1 (8×16×16) → Conv2 (16×8×8) = 64 patches → PoE(Q_w·K / √8)",
            body: "SeqVLA runs two specialized attention heads (Head 1 = Color, Head 2 = Shape) over 64 spatial patches using per-word queries Q_w and combines them via causal Product-of-Experts intersection—so clicking 'red' vs 'cup' or 'block' inspects the actual spatial maps feeding downstream layers.",
          },
        ],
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
    deepDiveTitle: "Flow-matching math, multimodal traps & chunking equations",
    deepDiveTabs: [
      {
        id: "math",
        label: "Action Math",
        items: [
          {
            heading: "Quantile Binning (OpenVLA) vs. DCT+BPE Compression (FAST)",
            formula: "bin(a) = clip( ⌊256 · (a − q₀.₀₁) / (q₀.₉₉ − q₀.₀₁)⌋, 0, 255 )",
            body: "OpenVLA maps the 1st–99th training quantiles into 256 equal-width bins (ignoring outlier spikes) and repurposes 256 rare Llama 2 tokens. For 50 Hz trajectories, FAST replaces per-step binning with Discrete Cosine Transform + 1,024-token BPE compression—cutting training time up to 5×.",
            paperIds: ["openvla", "fast"],
          },
          {
            heading: "Conditional Flow Matching Objective (π₀)",
            formula: "L_FM = E[ ‖ v_θ(A^τ, τ | o_t, l, q_t) − (A − ε) ‖² ],  A^τ = τ·A + (1−τ)·ε  (τ: 0→1)",
            body: "Instead of discretizing motors, π₀ trains a 300M Action Expert to predict the continuous velocity vector transporting Gaussian noise ε into a smooth 50-step action chunk A over 10 Euler steps. (Forward τ: 0→1 shown; arXiv:2410.24164 & openpi use the equivalent opposite sign u = ε − A with shifted Beta(1.5, 1) time sampling.)",
            paperIds: ["pi0"],
          },
        ],
      },
      {
        id: "multimodal",
        label: "Multimodal & Chunking",
        items: [
          {
            heading: "The Mode-Averaging Collision Trap",
            body: "When human demos go either left OR right around an obstacle, standard MSE regression outputs their mathematical average—driving straight into the obstacle. Diffusion Policy and Flow Matching sample from the true multi-modal distribution (+46.9% average gain).",
            paperIds: ["diffusion_policy", "pi0"],
          },
          {
            heading: "Temporal Ensembling (ACT) & Async Inpainting (RTC)",
            formula: "a_t = Σ w_i · â_{t|t−i} / Σ w_i,   w_i = exp(−m · i)  (i = 0 is oldest prediction)",
            body: "ACT blends overlapping predicted action chunks with exponential weighting (putting highest weight on older, consistent chunks when m > 0), while Real-Time Chunking (RTC) freezes actions guaranteed to execute during inference latency and inpaints the rest asynchronously—removing chunk-boundary jerks with zero retraining.",
            paperIds: ["act", "openvla_oft", "rtc"],
          },
        ],
      },
      {
        id: "seqvla",
        label: "In SeqVLA",
        items: [
          {
            heading: "25-Dim Embodied Fusion → Continuous Motor Readout",
            formula: "[12 visual + 2 target_xy + 1 conf + 5 lang + 5 arm_state] → 24 → 16 → (ΔX, ΔY, ΔZ, Grip)",
            body: "Every step re-renders the 2D 32×32 tabletop input (shown in the Model-Eye inset) and feeds live proprioception [x, y, z, gripper, contact] through two LeakyReLU policy layers with live causal knockout gates—letting you inspect every exact wᵢ·xᵢ term while a separate Three.js 3D Replay renders the arm.",
          },
        ],
      },
    ],
    bridgePresetId: "target_switch",
    bridgeCta: "Watch prompt swap change the motor trajectory",
  },
  {
    id: "solving",
    index: "03",
    navTitle: "How VLAs Solve Robotics",
    readTime: "4 min",
    headline: "How VLMs and VLAs break the five bottlenecks of classical robotics",
    lead: "For decades, robots only thrived inside caged factories with known CAD meshes. VLAs replace brittle modular pipelines with unified visual-semantic policies that adapt to clutter, deformables, and unseen homes.",
    points: [
      {
        label: "BREAKTHROUGH 1 · SEMANTICS",
        title: "Open-world reasoning instead of brittle state machines",
        body: "Pretrained VLMs bring web-scale common sense straight into physical planning. Adding Embodied Chain-of-Thought (ECoT) lets policies reason through subtasks and bounding boxes—lifting OpenVLA generalization +28% with zero extra robot data.",
        paperIds: ["saycan", "palme", "rt2", "ecot"],
      },
      {
        label: "BREAKTHROUGH 2 · TRANSFER",
        title: "One foundation policy across 22+ robot bodies",
        body: "Pooling trajectories across diverse arms (Open X-Embodiment), 564 everyday scenes (DROID), and human + synthetic video pyramids (GR00T N1) breaks the old rule of collecting thousands of demos per single task and robot.",
        paperIds: ["oxe", "droid", "rdt1b", "groot_n1"],
      },
      {
        label: "BREAKTHROUGH 3 · EXPERIENCE",
        title: "Self-improvement past the imitation ceiling",
        body: "Pure behavior cloning plateaus at teleoperator quality and drifts out-of-distribution. RL fine-tuning on real rollouts and human corrections (π*₀.₆ RECAP) more than doubles throughput and halves failure rates on hard tasks.",
        paperIds: ["pi05", "pi06"],
      },
    ],
    deepDiveTitle: "Evolution from SayCan to π*₀.₆ & real tasks unlocked today",
    deepDiveTabs: [
      {
        id: "timeline",
        label: "2022 → 2026 Arc",
        items: [
          {
            heading: "Stage 1 · Language + Affordance Scoring (2022–2023)",
            body: "SayCan paired an LLM planner with learned feasibility value functions; PaLM-E injected continuous camera and state tokens directly into a large LLM—proving language models could orchestrate multi-step physical plans.",
            paperIds: ["saycan", "palme"],
          },
          {
            heading: "Stage 2 · Unified End-to-End VLAs (2023–2024)",
            body: "RT-2, Octo, OpenVLA, RDT-1B, and π₀ collapsed perception, grounding, and low-level motor prediction into a single neural architecture—eliminating manual 6D pose estimators and CAD-dependent motion planners.",
            paperIds: ["rt2", "openvla", "rdt1b", "pi0"],
          },
          {
            heading: "Stage 3 · Reasoning & Self-Improving VLAs (2024–2026)",
            body: "ECoT added grounded visual chain-of-thought; π₀.₅ generalized to completely unseen real homes via heterogeneous co-training; π*₀.₆ (RECAP) closed the loop with advantage-conditioned RL from real-world deployment experience.",
            paperIds: ["ecot", "pi05", "pi06"],
          },
        ],
      },
      {
        id: "tasks",
        label: "Tasks Unlocked",
        items: [
          {
            heading: "Deformable Objects Without CAD Models",
            body: "Folding arbitrary crumpled laundry (π₀, π*₀.₆), packing flexible grocery items (Figure Helix), and bimanual cable/box assembly (ACT, RDT-1B) were historically near-impossible for rigid pose-estimation pipelines because cloth has infinite degrees of freedom.",
            paperIds: ["pi0", "pi06", "helix", "act"],
          },
          {
            heading: "Long-Horizon Unseen Environments",
            body: "Cleaning kitchens and bedrooms in homes never seen during training (π₀.₅) and operating commercial espresso machines (π*₀.₆) combine semantic subtask planning with reactive 50 Hz closed-loop recovery when objects slip.",
            paperIds: ["pi05", "pi06", "gemini_robotics"],
          },
        ],
      },
    ],
    bridgePresetId: "closed_loop",
    bridgeCta: "Watch closed-loop recovery vs. open-loop fragility",
  },
  {
    id: "robotics",
    index: "04",
    navTitle: "Deployment & Limits",
    readTime: "4 min",
    headline: "How billion-parameter VLAs run on real hardware at 50–200 Hz",
    lead: "Large VLMs think at 2–10 Hz, while real arms and humanoids need smooth 50–200 Hz reflexes. Production robots bridge this gap with dual-system architectures—and still face four hard physical limits.",
    points: [
      {
        label: "ARCHITECTURE · FAST & SLOW",
        title: "System 2 reasons slowly; System 1 moves fast",
        body: "A pretrained VLM (System 2, 2–10 Hz) interprets scenes and plans subtasks, sending latent intent down to a compact motor expert (System 1, 50–200 Hz) for smooth continuous hand-eye control.",
        paperIds: ["groot_n1", "helix", "gemini_robotics"],
      },
      {
        label: "EFFICIENCY · EDGE COMPUTE",
        title: "From 55B cloud clusters to 450M local GPUs",
        body: "Layer skipping, visual token pruning, parallel decoding (OpenVLA-OFT 26× throughput), and compact 450M architectures (SmolVLA) now bring generalist VLAs onto affordable onboard and desktop GPUs.",
        paperIds: ["smolvla", "openvla_oft", "rtc"],
      },
      {
        label: "LIMITS · OPEN CHALLENGES",
        title: "Tactile blindness, long memory & hard safety",
        body: "Vision-only VLAs still struggle with blind slip or tight insertion without force/tactile sensing, forget hidden states over 10-minute tasks, and rely on deterministic safety envelopes around neural outputs.",
        paperIds: ["groot_n1", "gemini_robotics"],
      },
    ],
    deepDiveTitle: "10-model verified spec table, latency math & unsolved limits",
    deepDiveTabs: [
      {
        id: "models",
        label: "10-Model Spec Table",
        showModelTable: true,
        items: [
          {
            heading: "Verified Landscape (2023 → 2026)",
            body: "Click any model name below to inspect its primary paper. Notice the decisive shift from slow 55B discrete tokenizers (RT-2) toward compact flow-matching and dual-system stacks running at 50–200 Hz.",
          },
        ],
      },
      {
        id: "latency",
        label: "Latency Budget",
        items: [
          {
            heading: "Why 6 Hz Causes Physical Overshoot",
            formula: "Blind travel = v_arm · Δt_infer   →   0.6 m/s × 160 ms = 9.6 cm overshoot",
            body: "If a 7B VLM takes 160 ms per forward pass, a fast arm travels nearly 10 cm before the next correction arrives. Action chunking (16–50 steps) plus asynchronous Real-Time Chunking (RTC) hides inference latency behind smooth, continuous trajectories.",
            paperIds: ["openvla", "openvla_oft", "rtc"],
          },
          {
            heading: "Onboard vs. Cloud-Edge Split",
            body: "Figure Helix runs both S2 (7B @ 7–9 Hz) and S1 (80M @ 200 Hz) onboard embedded GPUs, whereas Gemini Robotics hosts heavy 3D Embodied Reasoning in the cloud while running a 50 Hz local action decoder directly on the robot.",
            paperIds: ["helix", "gemini_robotics", "smolvla"],
          },
        ],
      },
      {
        id: "limits",
        label: "4 Unsolved Limits",
        items: [
          {
            heading: "1. Tactile & Force Blindness",
            body: "RGB cameras cannot feel micro-slip, fragile grasp force, or tight peg-in-hole friction once fingers occlude the contact zone. Integrating tactile skin and force-torque tokens is an active frontier.",
          },
          {
            heading: "2. Visual Shift & Camera Calibration",
            body: "Harsh glare, reflective metal, cluttered backgrounds, or a bumped wrist camera mount can still pull cross-attention onto distractors.",
          },
          {
            heading: "3. Multi-Minute Episodic Memory",
            body: "Most VLAs condition only on the last 1–4 frames. Knowing whether an oven is preheating or what is inside a closed drawer requires structured working memory or hierarchical subtask state.",
          },
          {
            heading: "4. Formal Safety & Verification",
            body: "End-to-end neural policies remain probabilistic. Real deployments always wrap VLAs inside deterministic joint-torque limits, collision envelopes, and safe-hold fallback states.",
          },
        ],
      },
    ],
    bridgePresetId: "ablation",
    bridgeCta: "Test a real failure mode: knock out the tactile contact channel live",
  },
  {
    id: "lab",
    index: "05",
    navTitle: "Guided Lab Experiments",
    readTime: "Hands-on",
    headline: "Test every concept live inside the SeqVLA microscope",
    lead: "Pick any guided experiment below to open the Live Lab pre-configured with real in-browser (or local PyTorch) SeqVLA weights, causal cross-attention, mid-reach perturbation, or causal channel ablation.",
    points: [],
    deepDiveTitle: "Honest scope note: SeqVLA vs. billion-parameter production VLAs",
    deepDiveTabs: [
      {
        id: "scope",
        label: "Model Scope",
        items: [
          {
            heading: "A Transparent Glass-Box Miniature",
            body: "Production VLAs (OpenVLA 7B, π₀ 3.3B, GR00T N1 2.2B) have billions of opaque weights. SeqVLA is a 5,797-parameter glass-box miniature mirroring visual patching (2D 32×32 CNN), causal 2-head cross-attention, 5D proprioception fusion, two LeakyReLU policy layers (24→16), and continuous motor heads—letting you inspect every wᵢ·xᵢ term and perform live causal ablation (mirroring real-robot VLA activation steering in Häon et al., CoRL 2025).",
            paperIds: ["vla_mech_interp"],
          },
        ],
      },
    ],
    bridgePresetId: "ablation",
    bridgeCta: "Launch Causal Neuron Knockout Lab",
  },
];
