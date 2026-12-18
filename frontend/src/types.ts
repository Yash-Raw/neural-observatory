export type ObjectColor = "red" | "blue" | "green" | "yellow";
export type ObjectShape = "cup" | "block" | "bowl";

export type SceneObject = {
  id: string;
  color: ObjectColor;
  shape: ObjectShape;
  x: number;
  y: number;
  scale: number;
  z_lift?: number;
};

export type PerturbationSpec = {
  step: number;
  object_id: string;
  x: number;
  y: number;
};

export type PhaseName =
  | "HOLD"
  | "NAVIGATE"
  | "DESCEND"
  | "GRASP"
  | "LIFT"
  | "PUSH_SLIDE"
  | "DONE";

export type DetailTab = "neuron" | "decision";
export type NeuronLayer =
  | "fusion"
  | "hidden_1"
  | "hidden_2"
  | "phase_head"
  | "motor_head"
  | "action_head";

export type SelectedNeuron = {
  layer: NeuronLayer;
  index: number;
};

export type TraceTarget =
  | { kind: "phase"; index: number }
  | { kind: "motor"; index: number }
  | null;

export type AttentionSource =
  | { kind: "combined" }
  | { kind: "head"; index: number }
  | { kind: "token"; index: number };

export type TokenInfo = {
  word: string;
  canonical: string;
  weight: number;
  attention_map: number[][];
  lang_fusion_contrib?: number[];
};

export type FusionItem = {
  label: string;
  category: string;
  value: number;
};

export type EdgeLink = {
  src: number;
  contribution: number;
};

export type ArmState = {
  x: number;
  y: number;
  z: number;
  gripper: number;
  contact: number;
  holding_id: string | null;
  push_complete?: boolean;
};

export type CausalEffect = {
  pick_outcome: string;
  pick_grasped: string | null;
  delta_lift: number;
  push_outcome: string;
};

export type EpisodeStep = {
  step: number;
  elapsed_ms: number;
  phase: PhaseName;
  phase_index: number;
  phase_probabilities: number[];
  phase_logits: number[];
  action_name: "PICK" | "PUSH" | "HOLD";
  action_index: number;
  action_probabilities: number[];
  action_logits: number[];
  delta: { dx: number; dy: number; dz: number };
  gripper_cmd: number;
  pose: { x: number; y: number; z: number };
  command: string;
  explanation: string;
  input_frame_rgb_b64?: string;
  frame_pixel_delta?: number;
  arm: ArmState;
  objects: SceneObject[];
  tokens: TokenInfo[];
  attention_map: number[][];
  head_attention_maps: number[][][];
  attended_xy: [number, number];
  match_confidence: number;
  vision_maps: number[][][];
  fusion: FusionItem[];
  activations: {
    hidden_1: number[];
    hidden_2: number[];
  };
  active_fraction: {
    hidden_1: number;
    hidden_2: number;
  };
  edges: {
    h1: EdgeLink[][];
    h2: EdgeLink[][];
    phase: EdgeLink[][];
    motor: EdgeLink[][];
  };
};

export type EpisodeOutcome = "PICKED" | "PUSHED" | "HELD" | "WRONG_TARGET" | "INCOMPLETE";

export type EpisodeResponse = {
  episode_id: number;
  device: string;
  total_elapsed_ms: number;
  prompt: string;
  interventions: Record<string, number>;
  outcome: EpisodeOutcome;
  grasped_object_id: string | null;
  pushed_object_id?: string | null;
  max_lifted_height: number;
  open_loop_frozen_vision?: boolean;
  phase_names: PhaseName[];
  motor_names: string[];
  action_names: string[];
  phase_timeline: PhaseName[];
  neuron_labels: {
    fusion: string[];
    hidden_1: string[];
    hidden_2: string[];
  };
  neuron_categories: {
    fusion: string[];
    hidden_1: string[];
    hidden_2: string[];
  };
  neuron_correlations: {
    fusion: (number | null)[];
    hidden_1: (number | null)[];
    hidden_2: (number | null)[];
  };
  neuron_causal_effects?: {
    fusion: (CausalEffect | null)[];
    hidden_1: (CausalEffect | null)[];
    hidden_2: (CausalEffect | null)[];
  };
  raster: {
    hidden_1: number[][];
    hidden_2: number[][];
    fusion: number[][];
  };
  steps: EpisodeStep[];
};

export type NeuronContribution = {
  index: number;
  label: string;
  input: number;
  weight: number;
  contribution: number;
};

export type NeuronDetail = {
  layer: NeuronLayer;
  index: number;
  step?: number;
  label: string;
  semantic_label: string;
  inference_id: number;
  activation_fn: string;
  bias: number;
  pre_activation: number;
  activation: number;
  intervened?: boolean;
  correlation?: number | null;
  causal_effect?: CausalEffect | null;
  contributions: NeuronContribution[];
};
