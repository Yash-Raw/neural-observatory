from __future__ import annotations

import base64
import math
import threading
import time
from collections import OrderedDict
import numpy as np
import torch

from .model import (
    ACTION_NAMES,
    COLOR_NAMES,
    DEFAULT_ARM_STATE,
    GATED_LAYERS,
    LEAKY_SLOPE,
    MOTOR_NAMES,
    PHASE_NAMES,
    SHAPE_NAMES,
    SeqVLA,
    tokenize_prompt,
)
from .observer import VLAObserver
from .scene import SceneObject, render_tabletop_clean
from .train import GRASP_Z_BY_SHAPE, GRIPPER_BY_SHAPE

MAX_CACHED_EPISODES = 12


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _nz(v: float) -> float:
    """Normalizes tiny negative zero values so formatted strings never emit '-0.00'."""
    return 0.0 if abs(v) < 5e-4 else v


def round_nested(tensor: torch.Tensor, decimals: int = 3) -> list:
    return np.round(tensor.detach().float().cpu().numpy(), decimals).tolist()


def encode_rgb_frame_b64(frame_chw: np.ndarray) -> str:
    """Encodes exact 3x32x32 CHW float32 input frame as raw 32*32*3 uint8 RGB base64."""
    hwc = np.clip(np.round(frame_chw.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(hwc.tobytes()).decode("ascii")


def top_incoming_edges(linear_mod: torch.nn.Linear, inputs: torch.Tensor, k: int = 4) -> list[list[dict]]:
    """Returns top-k incoming edges sorted by raw unrounded |w_i * x_i| (deterministic src tie-break)."""
    w = linear_mod.weight.detach().float().cpu()
    x = inputs.detach().float().cpu()
    contrib = (w * x.unsqueeze(0)).tolist()
    result: list[list[dict]] = []
    for row in contrib:
        ranked = sorted(range(len(row)), key=lambda i: (-abs(row[i]), i))[:k]
        result.append(
            [
                {"src": int(i), "contribution": round(_nz(float(row[i])), 4)}
                for i in ranked
            ]
        )
    return result


def parse_prompt_intent(canonical_words: list[str]) -> tuple[str | None, str | None, str | None]:
    verb = next((w for w in canonical_words if w in ("pick", "push", "hold")), None)
    color = next((w for w in canonical_words if w in COLOR_NAMES), None)
    shape = next((w for w in canonical_words if w in SHAPE_NAMES), None)
    return verb, color, shape


def object_matches_prompt(obj: SceneObject, target_color: str | None, target_shape: str | None) -> bool:
    if target_color is not None and obj.color != target_color:
        return False
    if target_shape is not None and obj.shape != target_shape:
        return False
    return True


def _target_noun_phrase(display_words: list[str], canonical_words: list[str]) -> str:
    nouns = [
        display_words[i]
        for i in range(min(len(display_words), len(canonical_words)))
        if canonical_words[i] not in ("pick", "push", "hold")
    ]
    if nouns:
        return " ".join(nouns[:3])
    return " ".join(display_words[:3]) if display_words else "target"


def _gripper_state_text(g: float) -> str:
    if g < 0.45:
        return "jaws closed"
    if g > 0.65:
        return "jaws open"
    return "jaws partial"


def format_step_command(phase: str, dx: float, dy: float, dz: float, gripper: float, ax: float, ay: float) -> str:
    dx, dy, dz = _nz(dx), _nz(dy), _nz(dz)
    grip_txt = _gripper_state_text(gripper)
    if phase == "NAVIGATE":
        return f"NAVIGATE Δ({dx:+.2f}, {dy:+.2f}, {dz:+.2f}) → target ({ax:.2f}, {ay:.2f})"
    if phase == "DESCEND":
        return f"DESCEND Δz={dz:+.2f} · {grip_txt} ({gripper:.2f})"
    if phase == "GRASP":
        return f"CLOSE_GRIPPER width={gripper:.2f} · {grip_txt}"
    if phase == "LIFT":
        if dz > 0.05:
            return f"LIFT Δz={dz:+.2f} · {grip_txt} ({gripper:.2f})"
        return f"LIFT_STALLED Δz={dz:+.2f} · {grip_txt} ({gripper:.2f})"
    if phase == "PUSH_SLIDE":
        return f"PUSH_SLIDE Δx={dx:+.2f} · {grip_txt} ({gripper:.2f})"
    if phase == "DONE":
        return f"TASK_COMPLETE · {grip_txt} ({gripper:.2f})"
    return f"HOLD_POSITION · {grip_txt} ({gripper:.2f})"


def build_step_explanation(
    step_idx: int,
    phase: str,
    display_words: list[str],
    canonical_words: list[str],
    ax: float,
    ay: float,
    match_conf: float,
    arm_x: float,
    arm_y: float,
    arm_z: float,
    gripper_cmd: float,
    dx: float,
    dy: float,
    dz: float,
    holding: bool,
    pushed_ever: bool,
    top_roles: list[str],
) -> str:
    dx, dy, dz = _nz(dx), _nz(dy), _nz(dz)
    verb, _, _ = parse_prompt_intent(canonical_words)
    target_phrase = _target_noun_phrase(display_words, canonical_words)
    dist_xy = math.hypot(ax - arm_x, ay - arm_y)
    roles_txt = " + ".join(top_roles[:2]) if top_roles else "policy circuit"
    grip_txt = _gripper_state_text(gripper_cmd)

    if phase == "HOLD":
        if match_conf < 0.45:
            return (
                f'Step {step_idx + 1} · HOLD: "{target_phrase}" not matched on desk ({int(match_conf * 100)}%). '
                f"Firing [{roles_txt}] → staying parked ({grip_txt}, {gripper_cmd:.2f})."
            )
        if verb == "hold":
            return (
                f"Step {step_idx + 1} · HOLD: Instruction requests pause. "
                f"Firing [{roles_txt}] → holding position ({grip_txt}, {gripper_cmd:.2f})."
            )
        return (
            f'Step {step_idx + 1} · HOLD: Policy holding on "{target_phrase}" ({int(match_conf * 100)}% match). '
            f"Firing [{roles_txt}] → parked ({grip_txt}, {gripper_cmd:.2f})."
        )

    if phase == "NAVIGATE":
        dirs: list[str] = []
        if dx > 0.12:
            dirs.append("right")
        elif dx < -0.12:
            dirs.append("left")
        if dy > 0.12:
            dirs.append("forward")
        elif dy < -0.12:
            dirs.append("back")
        dir_str = " & ".join(dirs) if dirs else "fine-aligning"
        return (
            f'Step {step_idx + 1} · NAVIGATE: Cross-attention on "{target_phrase}" at ({ax:.2f}, {ay:.2f}) '
            f"(dist {dist_xy:.2f}). Units [{roles_txt}] steer {dir_str}."
        )

    if phase == "DESCEND":
        if dz < -0.05:
            z_action = f"command descent (Δz={dz:+.2f})"
        elif dz > 0.05:
            z_action = f"drift upward (Δz={dz:+.2f})"
        else:
            z_action = f"stall vertically (Δz={dz:+.2f})"
        return (
            f'Step {step_idx + 1} · DESCEND: Arm above "{target_phrase}" (err {dist_xy:.2f}, Z={arm_z:.2f}). '
            f"Units [{roles_txt}] {z_action} with {grip_txt} ({gripper_cmd:.2f})."
        )

    if phase == "GRASP":
        return (
            f'Step {step_idx + 1} · GRASP: Gripper around "{target_phrase}" at Z={arm_z:.2f}. '
            f"Units [{roles_txt}] command {grip_txt} (width→{gripper_cmd:.2f})."
        )

    if phase == "LIFT":
        if dz > 0.05:
            z_verb = f"lift upward (Δz={dz:+.2f}, Z={arm_z:.2f})"
        elif dz < -0.05:
            z_verb = f"push downward (Δz={dz:+.2f}, Z={arm_z:.2f})"
        else:
            z_verb = f"stall vertically (Δz={dz:+.2f}, Z={arm_z:.2f})"
        if holding:
            return (
                f'Step {step_idx + 1} · LIFT: Grasp contact latched on "{target_phrase}". '
                f"Units [{roles_txt}] {z_verb}."
            )
        if pushed_ever:
            return (
                f"Step {step_idx + 1} · RETRACT: Push slide completed. "
                f"Units [{roles_txt}] {z_verb} with {grip_txt}."
            )
        return (
            f'Step {step_idx + 1} · LIFT (EMPTY): Gripper is not holding "{target_phrase}". '
            f"Units [{roles_txt}] {z_verb} with {grip_txt}."
        )

    if phase == "PUSH_SLIDE":
        side = "right" if dx > 0.05 else "left" if dx < -0.05 else "in place"
        return (
            f'Step {step_idx + 1} · PUSH: Aligned beside "{target_phrase}" at Z={arm_z:.2f}. '
            f"Units [{roles_txt}] slide {side} (Δx={dx:+.2f}) with {grip_txt}."
        )

    return (
        f'Step {step_idx + 1} · COMPLETE: "{target_phrase}" reached terminal state (Z={arm_z:.2f}). '
        f"Units [{roles_txt}] stabilize arm ({grip_txt})."
    )


def compute_neuron_detail(
    model: SeqVLA,
    inputs_cache: dict[str, torch.Tensor],
    neuron_labels: dict,
    layer: str,
    index: int,
    ref_id: int,
    interventions: dict[str, float] | None = None,
) -> dict:
    correlations_map = neuron_labels.get("correlations", {})
    causal_map = neuron_labels.get("causal_effects", {})

    if layer == "fusion":
        fus_labels = neuron_labels["fusion"]
        if index < 0 or index >= len(fus_labels):
            raise IndexError(f"Neuron index {index} out of range 0..{len(fus_labels) - 1}")
        if "fusion_raw" not in inputs_cache and "hidden_1" not in inputs_cache:
            raise RuntimeError("No cached activations available for fusion layer.")
        raw_vec = inputs_cache.get("fusion_raw", inputs_cache["hidden_1"])
        post_vec = inputs_cache.get("hidden_1", raw_vec)
        pre_val = float(raw_vec[index].item())
        post_val = float(post_vec[index].item())
        intervention_key = f"fusion:{index}"
        overridden = interventions is not None and intervention_key in interventions
        if overridden:
            post_val = float(interventions[intervention_key])

        terms: list[dict] = []
        bias = 0.0
        act_fn = "Channel"
        if 15 <= index <= 19 and "tok_lang_contrib" in inputs_cache:
            lang_idx = index - 15
            bias = float(model.lang_policy_proj.bias.detach().float().cpu()[lang_idx].item())
            tok_contrib = inputs_cache["tok_lang_contrib"]  # (T, 5)
            tok_words = inputs_cache.get("tok_words", [])
            raw_terms = [
                (ti, w_str, float(tok_contrib[ti, lang_idx].item()))
                for ti, w_str in enumerate(tok_words)
            ]
            raw_terms.sort(key=lambda item: (-abs(item[2]), item[0]))
            for ti, w_str, c_val in raw_terms:
                terms.append(
                    {
                        "index": ti,
                        "label": f'word "{w_str}"',
                        "input": 1.0,
                        "weight": round(_nz(c_val), 4),
                        "contribution": round(_nz(c_val), 4),
                    }
                )
            act_fn = "Tanh"

        corr_list = correlations_map.get("fusion", [])
        corr_val = corr_list[index] if index < len(corr_list) else None
        causal_list = causal_map.get("fusion", [])
        causal_val = causal_list[index] if index < len(causal_list) else None

        return {
            "layer": "fusion",
            "index": index,
            "label": f"F-{index + 1:02d} ({fus_labels[index]})",
            "semantic_label": fus_labels[index],
            "inference_id": ref_id,
            "activation_fn": act_fn,
            "bias": round(_nz(bias), 4),
            "pre_activation": round(_nz(pre_val), 4),
            "activation": round(_nz(post_val), 4),
            "intervened": overridden,
            "correlation": corr_val,
            "causal_effect": causal_val,
            "contributions": terms,
        }

    layer_specs = {
        "hidden_1": (model.policy_hidden_1, "LeakyReLU", neuron_labels["fusion"], neuron_labels["hidden_1"], "H1"),
        "hidden_2": (model.policy_hidden_2, "LeakyReLU", neuron_labels["hidden_1"], neuron_labels["hidden_2"], "H2"),
        "phase_head": (model.phase_head, "Linear", neuron_labels["hidden_2"], PHASE_NAMES, "Phase"),
        "motor_head": (model.motor_head, "Tanh/Sigmoid", neuron_labels["hidden_2"], MOTOR_NAMES, "Motor"),
        "action_head": (model.action_type_head, "Linear", neuron_labels["hidden_2"], ACTION_NAMES, "Action"),
    }
    if layer not in layer_specs:
        raise KeyError(f"Unknown layer '{layer}'")

    linear_mod, act_fn, input_labels, out_labels, prefix = layer_specs[layer]
    out_dim = linear_mod.out_features
    if index < 0 or index >= out_dim:
        raise IndexError(f"Neuron index {index} out of range 0..{out_dim - 1}")

    if layer not in inputs_cache:
        raise RuntimeError("No cached activations available for this layer.")

    x = inputs_cache[layer]
    weights = linear_mod.weight.detach().float().cpu()[index]
    bias = float(linear_mod.bias.detach().float().cpu()[index].item())

    terms_raw = []
    for i in range(weights.numel()):
        xi = float(x[i].item())
        wi = float(weights[i].item())
        raw_c = xi * wi
        terms_raw.append((i, xi, wi, raw_c))
    terms_raw.sort(key=lambda t: (-abs(t[3]), t[0]))
    terms = [
        {
            "index": i,
            "label": input_labels[i],
            "input": round(_nz(xi), 4),
            "weight": round(_nz(wi), 4),
            "contribution": round(_nz(raw_c), 4),
        }
        for i, xi, wi, raw_c in terms_raw
    ]

    pre_val = float((weights * x).sum().item() + bias)
    if act_fn == "LeakyReLU":
        post_val = pre_val if pre_val >= 0.0 else LEAKY_SLOPE * pre_val
    elif act_fn == "Tanh/Sigmoid":
        post_val = float(torch.sigmoid(torch.tensor(pre_val)).item()) if index == 3 else float(math.tanh(pre_val))
        act_fn = "Sigmoid" if index == 3 else "Tanh"
    else:
        post_val = pre_val

    intervention_key = f"{layer}:{index}"
    overridden = layer in GATED_LAYERS and interventions is not None and intervention_key in interventions
    if overridden:
        post_val = float(interventions[intervention_key])

    code = out_labels[index] if layer in ("action_head", "phase_head", "motor_head") else f"{prefix}-{index + 1:02d}"
    label_str = code if layer in ("action_head", "phase_head", "motor_head") else f"{code} ({out_labels[index]})"

    corr_list = correlations_map.get(layer, [])
    corr_val = corr_list[index] if index < len(corr_list) else None
    causal_list = causal_map.get(layer, [])
    causal_val = causal_list[index] if index < len(causal_list) else None

    return {
        "layer": layer,
        "index": index,
        "label": label_str,
        "semantic_label": out_labels[index],
        "inference_id": ref_id,
        "activation_fn": act_fn,
        "bias": round(_nz(bias), 4),
        "pre_activation": round(_nz(pre_val), 4),
        "activation": round(_nz(post_val), 4),
        "intervened": overridden,
        "correlation": corr_val,
        "causal_effect": causal_val,
        "contributions": terms,
    }


class EpisodeStore:
    """Bounded true-LRU cache storing per-step input tensors for exact neuron math inspection."""

    def __init__(self, max_items: int = MAX_CACHED_EPISODES) -> None:
        self.max_items = max_items
        self._episodes: OrderedDict[int, dict] = OrderedDict()
        self._lock = threading.Lock()

    def save(self, episode_id: int, step_caches: list[dict], interventions: dict[str, float]) -> None:
        with self._lock:
            self._episodes[episode_id] = {
                "step_caches": step_caches,
                "interventions": dict(interventions),
            }
            self._episodes.move_to_end(episode_id)
            while len(self._episodes) > self.max_items:
                self._episodes.popitem(last=False)

    def get(self, episode_id: int) -> dict | None:
        with self._lock:
            entry = self._episodes.get(episode_id)
            if entry is not None:
                self._episodes.move_to_end(episode_id)
            return entry


def run_closed_loop_episode(
    model: SeqVLA,
    observer: VLAObserver | None,
    device: torch.device,
    neuron_labels: dict,
    episode_id: int,
    prompt: str,
    objects_raw: list[dict],
    interventions: dict[str, float] | None = None,
    start_arm: list[float] | None = None,
    max_steps: int = 18,
    perturbations: list[dict] | None = None,
    open_loop_frozen_vision: bool = False,
    model_lock: threading.Lock | None = None,
) -> tuple[dict, list[dict]]:
    """Runs a real closed-loop PyTorch VLM rollout with pure continuous-jaw kinematics."""
    interventions = interventions or {}
    perturbations = perturbations or []
    sim_objects = [
        SceneObject(
            id=str(o.get("id") or f"obj-{idx}"),
            color=str(o["color"]),
            shape=str(o["shape"]),
            x=float(o["x"]),
            y=float(o["y"]),
            scale=float(o.get("scale", 0.145)),
            z_lift=0.0,
        )
        for idx, o in enumerate(objects_raw)
    ]

    init_arm = list(start_arm) if start_arm and len(start_arm) >= 4 else list(DEFAULT_ARM_STATE[:4])
    arm_x, arm_y, arm_z, arm_grip = [float(v) for v in init_arm[:4]]
    contact = 0.0
    held_obj_id: str | None = None
    pushed_obj_id: str | None = None
    push_complete = False
    approached_open_low = False
    pushed_dist: dict[str, float] = {o.id: 0.0 for o in sim_objects}

    token_ids, display_words, canonical_words = tokenize_prompt(prompt)
    prompt_verb, prompt_color, prompt_shape = parse_prompt_intent(canonical_words)
    token_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)

    steps: list[dict] = []
    step_caches: list[dict] = []
    done_streak = 0
    hold_streak = 0
    total_ms = 0.0
    max_lifted_height = 0.0
    grasped_ever_id: str | None = None
    pushed_ever = False
    prev_frame_chw: np.ndarray | None = None
    frozen_vis_cache: dict[str, torch.Tensor] | None = None

    h1_labels = neuron_labels["hidden_1"]
    h2_labels = neuron_labels["hidden_2"]
    fus_labels = neuron_labels["fusion"]
    categories = neuron_labels.get("categories", {})

    for step_idx in range(max_steps):
        # Apply optional scheduled mid-rollout object perturbation (if object is not currently held)
        for p in perturbations:
            if int(p.get("step", -1)) == step_idx:
                pid = str(p.get("object_id", ""))
                for obj in sim_objects:
                    if obj.id == pid and held_obj_id != obj.id:
                        obj.x = _clamp(float(p["x"]), 0.08, 0.92)
                        obj.y = _clamp(float(p["y"]), 0.16, 0.88)

        # 1. Capture live 2D 32x32 camera frame of the current tabletop state
        frame_chw = render_tabletop_clean(sim_objects, style_idx=0)
        if prev_frame_chw is None:
            frame_pixel_delta = 0.0
        else:
            frame_pixel_delta = round(float(np.abs(frame_chw - prev_frame_chw).max()), 4)
        prev_frame_chw = frame_chw.copy()
        input_frame_b64 = encode_rgb_frame_b64(frame_chw)

        image_tensor = torch.from_numpy(frame_chw).unsqueeze(0).to(device)
        arm_tensor = torch.tensor([[arm_x, arm_y, arm_z, arm_grip, contact]], dtype=torch.float32, device=device)

        # 2. Thread-safe PyTorch forward pass (never reads shared mutable OBSERVER state)
        t0 = time.perf_counter()
        if model_lock is not None:
            with model_lock:
                with torch.inference_mode():
                    out = model(
                        image_tensor,
                        token_tensor,
                        arm_tensor,
                        interventions=interventions,
                        frozen_vision=frozen_vis_cache if (open_loop_frozen_vision and step_idx > 0) else None,
                    )
                    phase_probs = torch.softmax(out["phase_logits"], dim=-1)
                    action_probs = torch.softmax(out["action_logits"], dim=-1)
        else:
            with torch.inference_mode():
                out = model(
                    image_tensor,
                    token_tensor,
                    arm_tensor,
                    interventions=interventions,
                    frozen_vision=frozen_vis_cache if (open_loop_frozen_vision and step_idx > 0) else None,
                )
                phase_probs = torch.softmax(out["phase_logits"], dim=-1)
                action_probs = torch.softmax(out["action_logits"], dim=-1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed_ms

        if open_loop_frozen_vision and step_idx == 0:
            frozen_vis_cache = {
                "attended_visual": out["attended_visual"].detach().clone(),
                "attended_x": out["attended_xy"][:, 0:1].detach().clone(),
                "attended_y": out["attended_xy"][:, 1:2].detach().clone(),
                "match_conf": out["match_confidence"].unsqueeze(-1).detach().clone(),
            }

        fusion_vec = out["fusion"].detach().float().cpu().squeeze(0)
        h1 = out["h1"].detach().float().cpu().squeeze(0)
        h2 = out["h2"].detach().float().cpu().squeeze(0)
        v1 = out["vision_1"].detach().float().cpu().squeeze(0)
        tok_lang_contrib = out["tok_lang_contrib"].detach().float().cpu().squeeze(0)  # (T, 5)

        # Reconstruct pre-clamp fusion_raw for accurate fusion inspector reporting
        fusion_raw_vec = fusion_vec.clone()
        if interventions:
            with torch.inference_mode():
                # Only compute unclamped fusion_raw if a fusion intervention is active
                if any(k.startswith("fusion:") for k in interventions):
                    out_raw = model(
                        image_tensor,
                        token_tensor,
                        arm_tensor,
                        interventions=None,
                        frozen_vision=frozen_vis_cache if (open_loop_frozen_vision and step_idx > 0) else None,
                    )
                    fusion_raw_vec = out_raw["fusion"].detach().float().cpu().squeeze(0)

        step_caches.append(
            {
                "fusion_raw": fusion_raw_vec.clone(),
                "hidden_1": fusion_vec.clone(),
                "hidden_2": h1.clone(),
                "phase_head": h2.clone(),
                "motor_head": h2.clone(),
                "action_head": h2.clone(),
                "tok_lang_contrib": tok_lang_contrib.clone(),
                "tok_words": list(display_words),
            }
        )

        phase_probs_list = [round(float(v), 4) for v in phase_probs.detach().cpu().flatten().tolist()]
        phase_logits_list = [round(_nz(float(v)), 4) for v in out["phase_logits"].detach().cpu().flatten().tolist()]
        phase_idx = int(phase_probs.argmax(dim=-1).item())
        phase_name = PHASE_NAMES[phase_idx]

        act_probs_list = [round(float(v), 4) for v in action_probs.detach().cpu().flatten().tolist()]
        act_logits_list = [round(_nz(float(v)), 4) for v in out["action_logits"].detach().cpu().flatten().tolist()]
        act_idx = int(action_probs.argmax(dim=-1).item())
        action_name = ACTION_NAMES[act_idx]

        dx, dy, dz = [round(_nz(float(v)), 4) for v in out["delta_xyz"].detach().cpu().flatten().tolist()]
        gripper_cmd = round(float(out["gripper"].detach().cpu().item()), 4)
        px, py, pz = [round(float(v), 4) for v in out["pose"].detach().cpu().flatten().tolist()]
        ax, ay = [round(float(v), 4) for v in out["attended_xy"].detach().cpu().flatten().tolist()]
        match_conf = round(float(out["match_confidence"].detach().cpu().item()), 4)

        tok_weights = out["token_weights"].detach().cpu().flatten().tolist()
        tok_attn = out["token_attn_maps"].detach().cpu().squeeze(0)  # (T, 8, 8)
        tokens_info = [
            {
                "word": display_words[i],
                "canonical": canonical_words[i],
                "weight": round(float(tok_weights[i]), 4),
                "attention_map": round_nested(tok_attn[i], 4),
                "lang_fusion_contrib": [round(_nz(float(tok_lang_contrib[i, j].item())), 4) for j in range(5)],
            }
            for i in range(len(display_words))
        ]

        edges_h1 = top_incoming_edges(model.policy_hidden_1, fusion_vec, k=4)
        edges_h2 = top_incoming_edges(model.policy_hidden_2, h1, k=4)
        edges_phase = top_incoming_edges(model.phase_head, h2, k=4)
        edges_motor = top_incoming_edges(model.motor_head, h2, k=4)

        # Find the top 2 active semantic neuron roles driving the winning phase
        top_roles: list[str] = []
        for edge in edges_phase[phase_idx]:
            if edge["contribution"] > 0.08:
                role = h2_labels[edge["src"]]
                if role not in top_roles:
                    top_roles.append(role)
        if len(top_roles) < 2:
            for idx_h1 in torch.argsort(h1, descending=True)[:3].tolist():
                if float(h1[idx_h1]) > 0.15:
                    role = h1_labels[idx_h1]
                    if role not in top_roles:
                        top_roles.append(role)

        explanation = build_step_explanation(
            step_idx=step_idx,
            phase=phase_name,
            display_words=display_words,
            canonical_words=canonical_words,
            ax=ax,
            ay=ay,
            match_conf=match_conf,
            arm_x=arm_x,
            arm_y=arm_y,
            arm_z=arm_z,
            gripper_cmd=gripper_cmd,
            dx=dx,
            dy=dy,
            dz=dz,
            holding=held_obj_id is not None,
            pushed_ever=pushed_ever,
            top_roles=top_roles,
        )

        steps.append(
            {
                "step": step_idx,
                "elapsed_ms": round(elapsed_ms, 3),
                "phase": phase_name,
                "phase_index": phase_idx,
                "phase_probabilities": phase_probs_list,
                "phase_logits": phase_logits_list,
                "action_name": action_name,
                "action_index": act_idx,
                "action_probabilities": act_probs_list,
                "action_logits": act_logits_list,
                "delta": {"dx": dx, "dy": dy, "dz": dz},
                "gripper_cmd": gripper_cmd,
                "pose": {"x": px, "y": py, "z": pz},
                "command": format_step_command(phase_name, dx, dy, dz, gripper_cmd, ax, ay),
                "explanation": explanation,
                "input_frame_rgb_b64": input_frame_b64,
                "frame_pixel_delta": frame_pixel_delta,
                "arm": {
                    "x": round(arm_x, 4),
                    "y": round(arm_y, 4),
                    "z": round(arm_z, 4),
                    "gripper": round(arm_grip, 4),
                    "contact": round(contact, 2),
                    "holding_id": held_obj_id,
                    "push_complete": push_complete,
                },
                "objects": [
                    {
                        "id": o.id,
                        "color": o.color,
                        "shape": o.shape,
                        "x": round(o.x, 4),
                        "y": round(o.y, 4),
                        "scale": round(o.scale, 4),
                        "z_lift": round(o.z_lift, 4),
                    }
                    for o in sim_objects
                ],
                "tokens": tokens_info,
                "attention_map": round_nested(out["attn_map"].squeeze(0), 4),
                "head_attention_maps": round_nested(out["head_attn_maps"].squeeze(0), 4),
                "attended_xy": [ax, ay],
                "match_confidence": match_conf,
                "vision_maps": round_nested(v1, 3),
                "fusion": [
                    {
                        "label": fus_labels[i],
                        "category": categories.get("fusion", ["other"] * len(fus_labels))[i],
                        "value": round(_nz(float(fusion_vec[i].item())), 4),
                    }
                    for i in range(fusion_vec.numel())
                ],
                "activations": {
                    "hidden_1": [round(_nz(v), 4) for v in h1.tolist()],
                    "hidden_2": [round(_nz(v), 4) for v in h2.tolist()],
                },
                "active_fraction": {
                    "hidden_1": round(float((h1 > 1e-5).float().mean()), 4),
                    "hidden_2": round(float((h2 > 1e-5).float().mean()), 4),
                },
                "edges": {
                    "h1": edges_h1,
                    "h2": edges_h2,
                    "phase": edges_phase,
                    "motor": edges_motor,
                },
            }
        )

        # Check stopping conditions AFTER recording current frame
        if phase_name == "DONE":
            done_streak += 1
            if done_streak >= 2:
                break
        else:
            done_streak = 0

        if phase_name == "HOLD":
            hold_streak += 1
            if hold_streak >= 4:
                break
        else:
            hold_streak = 0

        # 3. Pure continuous-jaw kinematic physics (ZERO discrete action_name/phase_name cheats!)
        xy_gain = 0.145
        z_gain = 0.165

        prev_x, prev_y = arm_x, arm_y
        prev_grip = arm_grip
        arm_x = _clamp(arm_x + dx * xy_gain, 0.08, 0.92)
        arm_y = _clamp(arm_y + dy * xy_gain, 0.16, 0.90)
        arm_z = _clamp(arm_z + dz * z_gain, 0.16, 0.88)
        arm_grip = _clamp(arm_grip + 0.78 * (gripper_cmd - arm_grip), 0.12, 0.95)

        if arm_z <= 0.36 and prev_grip >= 0.55 and held_obj_id is None:
            approached_open_low = True
        elif arm_z > 0.48:
            approached_open_low = False

        if held_obj_id is not None:
            held_obj = next((o for o in sim_objects if o.id == held_obj_id), None)
            if held_obj is None or arm_grip > 0.76:
                if held_obj is not None:
                    held_obj.z_lift = 0.0
                held_obj_id = None
                contact = 0.0
                approached_open_low = False
            else:
                held_obj.x = arm_x
                held_obj.y = arm_y
                held_obj.z_lift = max(0.0, arm_z - GRASP_Z_BY_SHAPE[held_obj.shape])
                max_lifted_height = max(max_lifted_height, held_obj.z_lift)
        else:
            # Pure kinematic grasp latch: jaws must have descended open around the object
            # and actively closed onto it at grasp height (zero discrete classifier cheats).
            if (prev_grip >= 0.42 or approached_open_low) and gripper_cmd < 0.68:
                best_obj = None
                best_d = 0.088
                for obj in sim_objects:
                    d = math.hypot(arm_x - obj.x, arm_y - obj.y)
                    if d < best_d:
                        best_d = d
                        best_obj = obj
                if best_obj is not None:
                    grasp_z = GRASP_Z_BY_SHAPE[best_obj.shape]
                    target_grip = GRIPPER_BY_SHAPE[best_obj.shape]
                    if arm_z <= grasp_z + 0.075 and arm_grip <= target_grip + 0.24:
                        held_obj_id = best_obj.id
                        grasped_ever_id = best_obj.id
                        contact = 1.0

            # Pure kinematic push contact: requires closed-jaw paddle (arm_grip <= 0.52)
            # moving laterally at tabletop height — prevents wide-open PICK descents (~0.88) from shoving cups.
            if held_obj_id is None and arm_grip <= 0.52 and arm_z <= 0.28 and abs(arm_x - prev_x) > 0.025:
                move_dx = arm_x - prev_x
                for obj in sim_objects:
                    d = math.hypot(prev_x - obj.x, prev_y - obj.y)
                    d_new = math.hypot(arm_x - obj.x, arm_y - obj.y)
                    if min(d, d_new) <= 0.125:
                        old_ox = obj.x
                        obj.x = _clamp(obj.x + move_dx * 0.95, 0.12, 0.88)
                        pushed_dist[obj.id] = pushed_dist.get(obj.id, 0.0) + abs(obj.x - old_ox)
                        if pushed_dist[obj.id] >= 0.15:
                            contact = 1.0
                            push_complete = True
                            pushed_ever = True
                            pushed_obj_id = obj.id

    # Build temporal neuron activity raster matrices (neurons x steps)
    num_steps = len(steps)
    h1_raster = [[steps[t]["activations"]["hidden_1"][n] for t in range(num_steps)] for n in range(len(h1_labels))]
    h2_raster = [[steps[t]["activations"]["hidden_2"][n] for t in range(num_steps)] for n in range(len(h2_labels))]
    fus_raster = [[steps[t]["fusion"][n]["value"] for t in range(num_steps)] for n in range(len(fus_labels))]

    # Target-aware & verb-aware outcome evaluation
    if held_obj_id is not None and max_lifted_height >= 0.35:
        held_obj = next((o for o in sim_objects if o.id == held_obj_id), None)
        if prompt_verb == "push":
            outcome = "WRONG_TARGET"
        elif held_obj is not None and (prompt_color is not None or prompt_shape is not None):
            outcome = "PICKED" if object_matches_prompt(held_obj, prompt_color, prompt_shape) else "WRONG_TARGET"
        else:
            outcome = "PICKED"
    elif pushed_ever:
        if prompt_verb == "pick":
            outcome = "INCOMPLETE"
        else:
            pushed_obj = next((o for o in sim_objects if o.id == pushed_obj_id), None)
            if pushed_obj is not None and (prompt_color is not None or prompt_shape is not None):
                outcome = "PUSHED" if object_matches_prompt(pushed_obj, prompt_color, prompt_shape) else "WRONG_TARGET"
            else:
                outcome = "PUSHED"
    elif steps and steps[-1]["phase"] == "HOLD":
        outcome = "HELD"
    else:
        outcome = "INCOMPLETE"

    episode_payload = {
        "episode_id": episode_id,
        "device": str(device),
        "total_elapsed_ms": round(total_ms, 2),
        "prompt": prompt,
        "interventions": interventions,
        "outcome": outcome,
        "grasped_object_id": grasped_ever_id,
        "pushed_object_id": pushed_obj_id,
        "max_lifted_height": round(max_lifted_height, 3),
        "open_loop_frozen_vision": open_loop_frozen_vision,
        "phase_names": PHASE_NAMES,
        "motor_names": MOTOR_NAMES,
        "action_names": ACTION_NAMES,
        "phase_timeline": [s["phase"] for s in steps],
        "neuron_labels": {
            "fusion": fus_labels,
            "hidden_1": h1_labels,
            "hidden_2": h2_labels,
        },
        "neuron_categories": categories,
        "neuron_correlations": neuron_labels.get("correlations", {}),
        "neuron_causal_effects": neuron_labels.get("causal_effects", {}),
        "raster": {
            "hidden_1": h1_raster,
            "hidden_2": h2_raster,
            "fusion": fus_raster,
        },
        "steps": steps,
    }
    return episode_payload, step_caches
