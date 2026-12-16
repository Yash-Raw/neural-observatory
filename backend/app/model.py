from __future__ import annotations

import math
import re
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

IMAGE_SIZE = 32
GRID_SIZE = 8
MAX_TOKENS = 8
NUM_HEADS = 2
FUSION_DIM = 25
H1_DIM = 24
H2_DIM = 16

ACTION_NAMES = ["PICK", "PUSH", "HOLD"]
PHASE_NAMES = ["HOLD", "NAVIGATE", "DESCEND", "GRASP", "LIFT", "PUSH_SLIDE", "DONE"]
MOTOR_NAMES = ["ΔX (Left/Right)", "ΔY (Back/Front)", "ΔZ (Down/Up)", "Gripper Width"]
COLOR_NAMES = ["red", "blue", "green", "yellow"]
SHAPE_NAMES = ["cup", "block", "bowl"]

DEFAULT_ARM_STATE = [0.50, 0.84, 0.78, 0.90, 0.0]

VOCAB = [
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
]
TOKEN_TO_ID = {tok: idx for idx, tok in enumerate(VOCAB)}

SYNONYMS = {
    "grab": "pick",
    "take": "pick",
    "lift": "pick",
    "get": "pick",
    "fetch": "pick",
    "pickup": "pick",
    "grasp": "pick",
    "slide": "push",
    "move": "push",
    "nudge": "push",
    "shove": "push",
    "wait": "hold",
    "stop": "hold",
    "idle": "hold",
    "pause": "hold",
    "stay": "hold",
    "crimson": "red",
    "scarlet": "red",
    "ruby": "red",
    "navy": "blue",
    "cobalt": "blue",
    "azure": "blue",
    "emerald": "green",
    "lime": "green",
    "mint": "green",
    "gold": "yellow",
    "amber": "yellow",
    "mug": "cup",
    "glass": "cup",
    "tumbler": "cup",
    "coffee": "cup",
    "cube": "block",
    "box": "block",
    "brick": "block",
    "dish": "bowl",
    "plate": "bowl",
}

STOPWORDS = {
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
}

WEIGHTS_PATH = Path(__file__).resolve().parent / "micro_vla_weights.pt"
LABELS_PATH = Path(__file__).resolve().parent / "neuron_labels.json"


def tokenize_prompt(prompt: str, max_len: int = MAX_TOKENS) -> tuple[list[int], list[str], list[str]]:
    """Tokenizes a natural-language robot instruction into fixed-length IDs and display tokens."""
    raw_words = re.findall(r"[a-zA-Z0-9]+", prompt.lower())
    display_words: list[str] = []
    canonical_words: list[str] = []
    token_ids: list[int] = []

    for word in raw_words:
        if word in STOPWORDS:
            continue
        canon = SYNONYMS.get(word, word)
        tid = TOKEN_TO_ID.get(canon, TOKEN_TO_ID["<unk>"])
        display_words.append(word)
        canonical_words.append(canon if canon in TOKEN_TO_ID else "<unk>")
        token_ids.append(tid)
        if len(token_ids) >= max_len:
            break

    if not token_ids:
        display_words = ["hold"]
        canonical_words = ["hold"]
        token_ids = [TOKEN_TO_ID["hold"]]

    while len(token_ids) < max_len:
        token_ids.append(TOKEN_TO_ID["<pad>"])

    return token_ids, display_words, canonical_words


class InterventionGate(nn.Module):
    """Identity layer supporting causal neuron knockout/clamping during forward passes."""

    def __init__(self, layer_name: str) -> None:
        super().__init__()
        self.layer_name = layer_name

    def forward(self, x: torch.Tensor, interventions: dict[str, float] | None = None) -> torch.Tensor:
        if not interventions:
            return x
        prefix = f"{self.layer_name}:"
        matched = [(int(k.split(":", 1)[1]), float(v)) for k, v in interventions.items() if k.startswith(prefix)]
        if not matched:
            return x
        out = x.clone()
        dim = out.size(-1)
        for idx, val in matched:
            if 0 <= idx < dim:
                out[:, idx] = val
        return out


class SeqVLA(nn.Module):
    """Closed-loop Vision-Language-Action network with multi-head cross-attention and causal hooks."""

    def __init__(self) -> None:
        super().__init__()
        # Vision Patch Encoder: 3x32x32 -> 8x16x16 -> 16x8x8 (64 visual patches)
        self.vision_conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.vision_act1 = nn.ReLU()
        self.vision_pool1 = nn.MaxPool2d(2)

        self.vision_conv2 = nn.Conv2d(8, 16, kernel_size=5, padding=2)
        self.vision_act2 = nn.ReLU()
        self.vision_pool2 = nn.MaxPool2d(2)

        self.visual_key = nn.Conv2d(16, 16, kernel_size=1)
        self.visual_val = nn.Conv2d(16, 12, kernel_size=1)

        # Language Encoder + Multi-Head Vision-Language Cross-Attention
        self.lang_embed = nn.Embedding(len(VOCAB), 16, padding_idx=0)
        self.lang_attn = nn.Linear(16, 1)
        self.lang_visual_query = nn.Linear(16, 16)
        self.lang_policy_proj = nn.Linear(16, 5)
        self.attn_scale = nn.Parameter(torch.tensor([3.0, 3.0]))

        # Multimodal + Embodied State Fusion (25):
        # [12 attended visual + 2 attended xy + 1 match conf + 5 lang intent + 5 arm proprioception]
        self.fusion_gate = InterventionGate("fusion")

        # Policy / VLM Decision FFN Layers: 25 -> 24 -> 16
        self.policy_hidden_1 = nn.Linear(FUSION_DIM, H1_DIM)
        self.policy_act_1 = nn.ReLU()
        self.h1_gate = InterventionGate("hidden_1")

        self.policy_hidden_2 = nn.Linear(H1_DIM, H2_DIM)
        self.policy_act_2 = nn.ReLU()
        self.h2_gate = InterventionGate("hidden_2")

        # Decision & Continuous Motor Output Heads
        self.phase_head = nn.Linear(H2_DIM, len(PHASE_NAMES))
        self.motor_head = nn.Linear(H2_DIM, len(MOTOR_NAMES))  # [dx, dy, dz, gripper_logit]
        self.action_type_head = nn.Linear(H2_DIM, len(ACTION_NAMES))
        self.pose_head = nn.Linear(H2_DIM, 3)

        coords = (torch.arange(GRID_SIZE, dtype=torch.float32) + 0.5) / GRID_SIZE
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_x", gx.reshape(1, 1, GRID_SIZE, GRID_SIZE).contiguous().clone())
        self.register_buffer("grid_y", gy.reshape(1, 1, GRID_SIZE, GRID_SIZE).contiguous().clone())

        self._init_weights()

    def _init_weights(self) -> None:
        torch.manual_seed(42)
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_uniform_(mod.weight, nonlinearity="relu")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight, nonlinearity="relu")
                if mod.bias is not None:
                    nn.init.constant_(mod.bias, 0.04)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.25)
                if mod.padding_idx is not None:
                    mod.weight.data[mod.padding_idx].zero_()

    def forward(
        self,
        image: torch.Tensor,
        token_ids: torch.Tensor,
        arm_state: torch.Tensor | None = None,
        interventions: dict[str, float] | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = image.size(0)
        if arm_state is None:
            arm_state = torch.tensor(DEFAULT_ARM_STATE, dtype=image.dtype, device=image.device).unsqueeze(0).expand(bsz, -1)

        # 1. Vision encoder -> 64 visual patches (8x8)
        v1 = self.vision_pool1(self.vision_act1(self.vision_conv1(image)))
        v2 = self.vision_pool2(self.vision_act2(self.vision_conv2(v1)))
        v_keys = self.visual_key(v2)  # (B, 16, 8, 8)
        v_vals = self.visual_val(v2)  # (B, 12, 8, 8)

        # 2. Language encoder
        pad_mask = token_ids != 0
        emb = self.lang_embed(token_ids)  # (B, T, 16)
        tok_scores = self.lang_attn(emb).squeeze(-1)
        tok_scores = tok_scores.masked_fill(~pad_mask, -1e9)
        tok_weights = F.softmax(tok_scores, dim=-1)
        lang_vec = torch.bmm(tok_weights.unsqueeze(1), emb).squeeze(1)  # (B, 16)

        # 3. Multi-head Vision-Language Cross-Attention (2 heads)
        query = self.lang_visual_query(lang_vec)  # (B, 16)
        q_heads = query.view(bsz, NUM_HEADS, 8, 1)
        k_heads = v_keys.view(bsz, NUM_HEADS, 8, GRID_SIZE * GRID_SIZE)
        scales = F.softplus(self.attn_scale).view(1, NUM_HEADS, 1)

        head_logits = (k_heads * q_heads).sum(dim=2) / math.sqrt(8.0) * scales  # (B, 2, 64)
        head_attn = F.softmax(head_logits, dim=-1).view(bsz, NUM_HEADS, GRID_SIZE, GRID_SIZE)
        attn_map = head_attn.mean(dim=1, keepdim=True)  # (B, 1, 8, 8)

        # Per-token spatial cross-attention maps (showing where each word looks on the table)
        tok_queries = self.lang_visual_query(emb)  # (B, T, 16)
        k_flat = v_keys.flatten(2)  # (B, 16, 64)
        tok_attn_logits = torch.bmm(tok_queries, k_flat) / math.sqrt(16.0) * F.softplus(self.attn_scale.mean())
        token_attn_maps = F.softmax(tok_attn_logits, dim=-1).view(bsz, token_ids.size(1), GRID_SIZE, GRID_SIZE)

        v_vals_h = v_vals.view(bsz, NUM_HEADS, 6, GRID_SIZE, GRID_SIZE)
        attended_visual = (v_vals_h * head_attn.unsqueeze(2)).sum(dim=(3, 4)).reshape(bsz, 12)
        attended_x = (attn_map * self.grid_x).sum(dim=(2, 3))
        attended_y = (attn_map * self.grid_y).sum(dim=(2, 3))
        match_conf = torch.sigmoid(head_logits.amax(dim=2).mean(dim=1, keepdim=True) * 0.5)

        # 4. Multimodal + Embodied Proprioception Fusion (25 dims)
        lang_policy = torch.tanh(self.lang_policy_proj(lang_vec))
        fusion_raw = torch.cat(
            [attended_visual, attended_x, attended_y, match_conf, lang_policy, arm_state],
            dim=-1,
        )
        fusion = self.fusion_gate(fusion_raw, interventions)

        # 5. VLM Policy Decision Layers (with live causal intervention gates)
        h1_pre = self.policy_hidden_1(fusion)
        h1 = self.h1_gate(self.policy_act_1(h1_pre), interventions)

        h2_pre = self.policy_hidden_2(h1)
        h2 = self.h2_gate(self.policy_act_2(h2_pre), interventions)

        # 6. Output Heads
        phase_logits = self.phase_head(h2)
        motor_raw = self.motor_head(h2)
        delta_xyz = torch.tanh(motor_raw[:, :3])
        gripper = torch.sigmoid(motor_raw[:, 3:4])

        action_logits = self.action_type_head(h2)
        pose = torch.sigmoid(self.pose_head(h2))

        return {
            "phase_logits": phase_logits,
            "motor_raw": motor_raw,
            "delta_xyz": delta_xyz,
            "gripper": gripper,
            "action_logits": action_logits,
            "pose": pose,
            "attn_map": attn_map.squeeze(1),
            "head_attn_maps": head_attn,
            "token_attn_maps": token_attn_maps,
            "token_weights": tok_weights,
            "attended_xy": torch.cat([attended_x, attended_y], dim=-1),
            "match_confidence": match_conf.squeeze(-1),
            "fusion": fusion,
            "h1": h1,
            "h2": h2,
        }


# Backwards-compatible alias
MicroVLA = SeqVLA


def build_command_sequence(action_name: str, x: float, y: float, z: float, gripper: float) -> list[str]:
    """Converts predicted continuous VLA outputs into a readable robot command plan."""
    if action_name == "PICK":
        return [
            f"MOVE_TO (x={x:.2f}, y={y:.2f}, z={min(0.85, z + 0.48):.2f})",
            "OPEN_GRIPPER (width=0.90)",
            f"DESCEND (z={z:.2f})",
            f"CLOSE_GRIPPER (width={gripper:.2f})",
            f"LIFT (z={min(0.95, z + 0.56):.2f})",
        ]
    if action_name == "PUSH":
        target_x = min(0.92, x + 0.16) if x < 0.5 else max(0.08, x - 0.16)
        return [
            f"ALIGN_BEHIND (x={x:.2f}, y={y:.2f}, z={z:.2f})",
            f"CLOSE_GRIPPER (width={gripper:.2f})",
            f"SLIDE_TO (x={target_x:.2f}, y={y:.2f})",
            "RETRACT (z=0.75)",
        ]
    return [
        "HOLD_POSITION",
        "KEEP_GRIPPER_OPEN (width=0.90)",
    ]
