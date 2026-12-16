from __future__ import annotations

import copy
import math
import time
from collections import OrderedDict
import numpy as np
import torch

from .model import (
    ACTION_NAMES,
    DEFAULT_ARM_STATE,
    MOTOR_NAMES,
    PHASE_NAMES,
    SeqVLA,
    tokenize_prompt,
)
from .observer import VLAObserver
from .scene import SceneObject, render_tabletop_clean
from .train import GRASP_Z_BY_SHAPE, GRIPPER_BY_SHAPE

MAX_CACHED_EPISODES = 12


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def round_nested(tensor: torch.Tensor, decimals: int = 3) -> list:
    return np.round(tensor.detach().float().cpu().numpy(), decimals).tolist()


def top_incoming_edges(linear_mod: torch.nn.Linear, inputs: torch.Tensor, k: int = 4) -> list[list[dict]]:
    """Returns the top-k contributing incoming edges (|weight * input|) for each output neuron."""
    w = linear_mod.weight.detach().float().cpu()
    contrib = w * inputs.unsqueeze(0)
    result: list[list[dict]] = []
    for out_idx in range(contrib.size(0)):
        row = contrib[out_idx]
        top_idx = torch.argsort(row.abs(), descending=True)[:k].tolist()
        result.append(
            [
                {"src": int(i), "contribution": round(float(row[i].item()), 4)}
                for i in top_idx
            ]
        )
    return result


def format_step_command(phase: str, dx: float, dy: float, dz: float, gripper: float, ax: float, ay: float) -> str:
    if phase == "NAVIGATE":
        return f"NAVIGATE Δ({dx:+.2f}, {dy:+.2f}, {dz:+.2f}) → target ({ax:.2f}, {ay:.2f})"
    if phase == "DESCEND":
        return f"DESCEND Δz={dz:+.2f} · gripper open ({gripper:.2f})"
    if phase == "GRASP":
        return f"CLOSE_GRIPPER width={gripper:.2f}"
    if phase == "LIFT":
        return f"LIFT Δz={dz:+.2f} · hold width={gripper:.2f}"
    if phase == "PUSH_SLIDE":
        return f"PUSH_SLIDE Δx={dx:+.2f} · width={gripper:.2f}"
    if phase == "DONE":
        return f"TASK_COMPLETE · hold width={gripper:.2f}"
    return "HOLD_POSITION · gripper open (0.90)"


def build_step_explanation(
    step_idx: int,
    phase: str,
    display_words: list[str],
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
    top_roles: list[str],
) -> str:
    target_phrase = " ".join(display_words[:4])
    dist_xy = math.hypot(ax - arm_x, ay - arm_y)
    roles_txt = " + ".join(top_roles[:2]) if top_roles else "policy circuit"

    if phase == "HOLD":
        if match_conf < 0.45:
            return (
                f'Step {step_idx + 1} · HOLD: "{target_phrase}" not matched on desk ({int(match_conf * 100)}%). '
                f"Firing [{roles_txt}] → staying parked."
            )
        return f"Step {step_idx + 1} · HOLD: Instruction requests pause. Firing [{roles_txt}] → holding position."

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
        dir_str = " & ".join(dirs) if dirs else "toward target"
        return (
            f'Step {step_idx + 1} · NAVIGATE: Cross-attention locked on "{target_phrase}" at ({ax:.2f}, {ay:.2f}) '
            f"(dist {dist_xy:.2f}). Neurons [{roles_txt}] steer {dir_str}."
        )

    if phase == "DESCEND":
        return (
            f'Step {step_idx + 1} · DESCEND: Arm aligned above "{target_phrase}" (err {dist_xy:.2f}, Z={arm_z:.2f}). '
            f"Neurons [{roles_txt}] command descent (Δz={dz:+.2f}) with jaws open."
        )

    if phase == "GRASP":
        return (
            f'Step {step_idx + 1} · GRASP: Gripper positioned around "{target_phrase}" at Z={arm_z:.2f}. '
            f"Neurons [{roles_txt}] trigger grasp (width→{gripper_cmd:.2f})."
        )

    if phase == "LIFT":
        if holding:
            return (
                f'Step {step_idx + 1} · LIFT: Tactile contact confirmed on "{target_phrase}". '
                f"Neurons [{roles_txt}] lift upward (Δz={dz:+.2f}, Z={arm_z:.2f})."
            )
        return (
            f"Step {step_idx + 1} · RETRACT: Push impulse finished. "
            f"Neurons [{roles_txt}] retract arm safely upward (Δz={dz:+.2f})."
        )

    if phase == "PUSH_SLIDE":
        side = "right" if dx >= 0 else "left"
        return (
            f'Step {step_idx + 1} · PUSH: Aligned behind "{target_phrase}" at table height. '
            f"Neurons [{roles_txt}] slide object {side} (Δx={dx:+.2f})."
        )

    return (
        f'Step {step_idx + 1} · COMPLETE: "{target_phrase}" reached target state (Z={arm_z:.2f}). '
        f"Neurons [{roles_txt}] stabilize arm."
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
    layer_specs = {
        "hidden_1": (model.policy_hidden_1, "ReLU", neuron_labels["fusion"], neuron_labels["hidden_1"], "H1"),
        "hidden_2": (model.policy_hidden_2, "ReLU", neuron_labels["hidden_1"], neuron_labels["hidden_2"], "H2"),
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

    terms = []
    for i in range(weights.numel()):
        xi = float(x[i].item())
        wi = float(weights[i].item())
        terms.append(
            {
                "index": i,
                "label": input_labels[i],
                "input": round(xi, 4),
                "weight": round(wi, 4),
                "contribution": round(xi * wi, 4),
            }
        )
    terms.sort(key=lambda item: abs(item["contribution"]), reverse=True)

    pre_val = float((weights * x).sum().item() + bias)
    if act_fn == "ReLU":
        post_val = max(0.0, pre_val)
    elif act_fn == "Tanh/Sigmoid":
        post_val = float(torch.sigmoid(torch.tensor(pre_val)).item()) if index == 3 else float(math.tanh(pre_val))
        act_fn = "Sigmoid" if index == 3 else "Tanh"
    else:
        post_val = pre_val

    intervention_key = f"{layer}:{index}"
    overridden = interventions is not None and intervention_key in interventions
    if overridden:
        post_val = float(interventions[intervention_key])

    code = out_labels[index] if layer in ("action_head", "phase_head", "motor_head") else f"{prefix}-{index + 1:02d}"
    label_str = code if layer in ("action_head", "phase_head", "motor_head") else f"{code} ({out_labels[index]})"

    return {
        "layer": layer,
        "index": index,
        "label": label_str,
        "semantic_label": out_labels[index],
        "inference_id": ref_id,
        "activation_fn": act_fn,
        "bias": round(bias, 4),
        "pre_activation": round(pre_val, 4),
        "activation": round(post_val, 4),
        "intervened": overridden,
        "contributions": terms,
    }


class EpisodeStore:
    """Bounded LRU cache storing per-step observer input tensors for exact neuron math inspection."""

    def __init__(self, max_items: int = MAX_CACHED_EPISODES) -> None:
        self.max_items = max_items
        self._episodes: OrderedDict[int, dict] = OrderedDict()

    def save(self, episode_id: int, step_caches: list[dict[str, torch.Tensor]], interventions: dict[str, float]) -> None:
        self._episodes[episode_id] = {
            "step_caches": step_caches,
            "interventions": dict(interventions),
        }
        self._episodes.move_to_end(episode_id)
        while len(self._episodes) > self.max_items:
            self._episodes.popitem(last=False)

    def get(self, episode_id: int) -> dict | None:
        return self._episodes.get(episode_id)


def run_closed_loop_episode(
    model: SeqVLA,
    observer: VLAObserver,
    device: torch.device,
    neuron_labels: dict,
    episode_id: int,
    prompt: str,
    objects_raw: list[dict],
    interventions: dict[str, float] | None = None,
    start_arm: list[float] | None = None,
    max_steps: int = 18,
) -> tuple[dict, list[dict[str, torch.Tensor]]]:
    """Runs a real closed-loop PyTorch VLM rollout across the entire robotic manipulation procedure."""
    interventions = interventions or {}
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
    pushed_dist: dict[str, float] = {o.id: 0.0 for o in sim_objects}

    token_ids, display_words, canonical_words = tokenize_prompt(prompt)
    token_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)

    steps: list[dict] = []
    step_caches: list[dict[str, torch.Tensor]] = []
    done_streak = 0
    hold_streak = 0
    total_ms = 0.0
    max_lifted_height = 0.0
    grasped_ever_id: str | None = None
    pushed_ever = False

    h1_labels = neuron_labels["hidden_1"]
    h2_labels = neuron_labels["hidden_2"]
    fus_labels = neuron_labels["fusion"]
    categories = neuron_labels.get("categories", {})

    for step_idx in range(max_steps):
        # 1. Capture live camera frame of the current tabletop state
        frame_chw = render_tabletop_clean(sim_objects, style_idx=0)
        image_tensor = torch.from_numpy(frame_chw).unsqueeze(0).to(device)
        arm_tensor = torch.tensor([[arm_x, arm_y, arm_z, arm_grip, contact]], dtype=torch.float32, device=device)

        # 2. Real PyTorch forward pass with hooks (and optional causal neuron interventions)
        observer.clear()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(image_tensor, token_tensor, arm_tensor, interventions=interventions)
            phase_probs = torch.softmax(out["phase_logits"], dim=-1)
            action_probs = torch.softmax(out["action_logits"], dim=-1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed_ms

        # Snapshot observer inputs for exact per-step neuron math inspection
        step_caches.append({k: v.clone() for k, v in observer.inputs_cache.items()})

        phase_probs_list = [round(float(v), 4) for v in phase_probs.detach().cpu().flatten().tolist()]
        phase_logits_list = [round(float(v), 4) for v in out["phase_logits"].detach().cpu().flatten().tolist()]
        phase_idx = int(phase_probs.argmax(dim=-1).item())
        phase_name = PHASE_NAMES[phase_idx]

        act_probs_list = [round(float(v), 4) for v in action_probs.detach().cpu().flatten().tolist()]
        act_logits_list = [round(float(v), 4) for v in out["action_logits"].detach().cpu().flatten().tolist()]
        act_idx = int(action_probs.argmax(dim=-1).item())
        action_name = ACTION_NAMES[act_idx]

        dx, dy, dz = [round(float(v), 4) for v in out["delta_xyz"].detach().cpu().flatten().tolist()]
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
            }
            for i in range(len(display_words))
        ]

        h1 = observer.activations["hidden_1"]
        h2 = observer.activations["hidden_2"]
        v1 = observer.activations["vision_1"]
        fusion_vec = out["fusion"].detach().cpu().squeeze(0)

        edges_h1 = top_incoming_edges(model.policy_hidden_1, observer.inputs_cache["hidden_1"], k=4)
        edges_h2 = top_incoming_edges(model.policy_hidden_2, observer.inputs_cache["hidden_2"], k=4)
        edges_phase = top_incoming_edges(model.phase_head, observer.inputs_cache["phase_head"], k=4)
        edges_motor = top_incoming_edges(model.motor_head, observer.inputs_cache["motor_head"], k=4)
        edges_action = top_incoming_edges(model.action_type_head, observer.inputs_cache["action_head"], k=4)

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
                "arm": {
                    "x": round(arm_x, 4),
                    "y": round(arm_y, 4),
                    "z": round(arm_z, 4),
                    "gripper": round(arm_grip, 4),
                    "contact": round(contact, 2),
                    "holding_id": held_obj_id,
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
                        "value": round(float(fusion_vec[i].item()), 4),
                    }
                    for i in range(fusion_vec.numel())
                ],
                "activations": {
                    "hidden_1": round_nested(h1, 4),
                    "hidden_2": round_nested(h2, 4),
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
                    "action": edges_action,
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

        # 3. Physics integration driven purely by the VLM's continuous motor predictions!
        xy_gain = 0.145
        z_gain = 0.165

        prev_x, prev_y = arm_x, arm_y
        arm_x = _clamp(arm_x + dx * xy_gain, 0.08, 0.92)
        arm_y = _clamp(arm_y + dy * xy_gain, 0.16, 0.90)
        arm_z = _clamp(arm_z + dz * z_gain, 0.16, 0.88)
        arm_grip = _clamp(arm_grip + 0.78 * (gripper_cmd - arm_grip), 0.12, 0.95)

        if held_obj_id is not None:
            held_obj = next((o for o in sim_objects if o.id == held_obj_id), None)
            if held_obj is None or arm_grip > 0.76:
                # Gripper opened wide -> release object back to desk!
                if held_obj is not None:
                    held_obj.z_lift = 0.0
                held_obj_id = None
                contact = 0.0
            else:
                held_obj.x = arm_x
                held_obj.y = arm_y
                held_obj.z_lift = max(0.0, arm_z - GRASP_Z_BY_SHAPE[held_obj.shape])
                max_lifted_height = max(max_lifted_height, held_obj.z_lift)
        else:
            # Check grasp latch (for PICK)
            if action_name == "PICK" or phase_name == "GRASP":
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
                    if arm_z <= grasp_z + 0.075 and arm_grip <= target_grip + 0.24 and gripper_cmd < 0.68:
                        held_obj_id = best_obj.id
                        grasped_ever_id = best_obj.id
                        contact = 1.0
            # Check push interaction (for PUSH)
            if held_obj_id is None and arm_z <= 0.28 and abs(arm_x - prev_x) > 0.025:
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
                            pushed_ever = True

    # Build temporal neuron activity raster matrices (neurons x steps)
    num_steps = len(steps)
    h1_raster = [[steps[t]["activations"]["hidden_1"][n] for t in range(num_steps)] for n in range(len(h1_labels))]
    h2_raster = [[steps[t]["activations"]["hidden_2"][n] for t in range(num_steps)] for n in range(len(h2_labels))]
    fus_raster = [[steps[t]["fusion"][n]["value"] for t in range(num_steps)] for n in range(len(fus_labels))]

    if held_obj_id is not None and max_lifted_height >= 0.35:
        outcome = "PICKED"
    elif pushed_ever:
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
        "max_lifted_height": round(max_lifted_height, 3),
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
        "raster": {
            "hidden_1": h1_raster,
            "hidden_2": h2_raster,
            "fusion": fus_raster,
        },
        "steps": steps,
    }
    return episode_payload, step_caches
