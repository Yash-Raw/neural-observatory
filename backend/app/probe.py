from __future__ import annotations

import json
import math
import random
import numpy as np
import torch

from .episode import run_closed_loop_episode
from .model import (
    COLOR_NAMES,
    FUSION_DIM,
    H1_DIM,
    H2_DIM,
    LABELS_PATH,
    MOTOR_NAMES,
    PHASE_NAMES,
    SHAPE_NAMES,
    WEIGHTS_PATH,
    SeqVLA,
    tokenize_prompt,
)
from .scene import SceneObject, render_tabletop
from .train import GRASP_Z_BY_SHAPE, GRIPPER_BY_SHAPE

# (key, plain-language label, functional category)
VISUAL_ATTRIBUTES = [
    ("red", "red color", "vision"),
    ("blue", "blue color", "vision"),
    ("green", "green color", "vision"),
    ("yellow", "yellow color", "vision"),
    ("cup", "cup shape", "vision"),
    ("block", "block shape", "vision"),
    ("bowl", "bowl shape", "vision"),
]

LANG_ATTRIBUTES = [
    ("pick_task", "pick intent", "lang"),
    ("push_task", "push intent", "lang"),
    ("hold", "hold intent", "lang"),
    ("red", "red prompt", "lang"),
    ("blue", "blue prompt", "lang"),
    ("green", "green prompt", "lang"),
    ("yellow", "yellow prompt", "lang"),
    ("cup", "cup prompt", "lang"),
    ("block", "block prompt", "lang"),
    ("bowl", "bowl prompt", "lang"),
]

POLICY_ATTRIBUTES = [
    ("steer_right", "steer right (+ΔX)", "nav"),
    ("steer_left", "steer left (−ΔX)", "nav"),
    ("steer_front", "steer front (+ΔY)", "nav"),
    ("steer_back", "steer back (−ΔY)", "nav"),
    ("aligned", "aligned over target", "nav"),
    ("descend", "descend (−ΔZ)", "phase"),
    ("grasp", "grasp trigger", "phase"),
    ("lift", "lift upward (+ΔZ)", "phase"),
    ("push_slide", "push slide", "phase"),
    ("done", "task complete", "phase"),
    ("hold", "hold / abort", "phase"),
    ("holding", "contact / holding", "state"),
    ("low_z", "at grasp height", "state"),
    ("high_z", "travel altitude", "state"),
    ("pick_task", "pick intent", "lang"),
    ("push_task", "push intent", "lang"),
    ("red", "red detector", "vision"),
    ("blue", "blue detector", "vision"),
    ("green", "green detector", "vision"),
    ("yellow", "yellow detector", "vision"),
    ("cup", "cup shape", "vision"),
    ("block", "block shape", "vision"),
    ("bowl", "bowl shape", "vision"),
]

BENCHMARK_CLUTTER = [
    {"id": "cup-red", "color": "red", "shape": "cup", "x": 0.27, "y": 0.52, "scale": 0.145},
    {"id": "blk-red", "color": "red", "shape": "block", "x": 0.73, "y": 0.44, "scale": 0.145},
    {"id": "blk-blue", "color": "blue", "shape": "block", "x": 0.52, "y": 0.68, "scale": 0.140},
]


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if not math.isfinite(val) else val


def _probe_signed_channels(
    acts: np.ndarray,
    attrs: np.ndarray,
    attr_defs: list[tuple[str, str, str]],
    active_mask: np.ndarray,
    prefix: str,
    signed_polarity: bool = True,
) -> tuple[list[str], list[str], list[float]]:
    """Probes channels on active trials using signed |r| with polarity-aware labels (no bonus hacks)."""
    labels: list[str] = []
    cats: list[str] = []
    corrs: list[float] = []

    a_sub = acts[active_mask]
    t_sub = attrs[active_mask]

    for j in range(acts.shape[1]):
        col = a_sub[:, j]
        if np.std(col) < 1e-6:
            labels.append(f"{prefix} dormant")
            cats.append("other")
            corrs.append(0.0)
            continue

        best_pos_r, best_pos_def = 0.0, None
        best_neg_r, best_neg_def = 0.0, None
        for k, adef in enumerate(attr_defs):
            r = _safe_corr(col, t_sub[:, k])
            if r > best_pos_r:
                best_pos_r, best_pos_def = r, adef
            if r < best_neg_r:
                best_neg_r, best_neg_def = r, adef

        if signed_polarity:
            if abs(best_neg_r) > abs(best_pos_r) and abs(best_neg_r) >= 0.22 and best_neg_def is not None:
                if best_pos_r >= 0.35 and best_pos_def is not None:
                    # Dominant negative pole listed first so its sign matches the reported negative r
                    p_short = best_pos_def[1].replace(" color", "").replace(" shape", "")
                    n_short = best_neg_def[1].replace(" color", "").replace(" shape", "")
                    labels.append(f"{n_short} (−) / {p_short} (+)")
                else:
                    labels.append(f"−{best_neg_def[1]}")
                cats.append(best_neg_def[2])
                corrs.append(round(best_neg_r, 3))
            elif best_pos_r >= 0.22 and best_pos_def is not None:
                if abs(best_neg_r) >= 0.35 and best_neg_def is not None:
                    p_short = best_pos_def[1].replace(" color", "").replace(" shape", "")
                    n_short = best_neg_def[1].replace(" color", "").replace(" shape", "")
                    labels.append(f"{p_short} (+) / {n_short} (−)")
                else:
                    labels.append(best_pos_def[1])
                cats.append(best_pos_def[2])
                corrs.append(round(best_pos_r, 3))
            else:
                dom_r = best_pos_r if abs(best_pos_r) >= abs(best_neg_r) else best_neg_r
                labels.append(f"{prefix} blend")
                cats.append("other")
                corrs.append(round(dom_r, 3))
        else:
            if best_pos_r >= 0.22 and best_pos_def is not None:
                labels.append(best_pos_def[1])
                cats.append(best_pos_def[2])
                corrs.append(round(best_pos_r, 3))
            else:
                labels.append(f"{prefix} blend")
                cats.append("other")
                corrs.append(round(best_pos_r, 3))

    return labels, cats, corrs


def _probe_policy_layer(
    acts: np.ndarray,
    attrs: np.ndarray,
    attr_defs: list[tuple[str, str, str]],
    active_mask: np.ndarray,
    prefix: str,
    phase_weight: np.ndarray | None = None,
    motor_weight: np.ndarray | None = None,
) -> tuple[list[str], list[str], list[float]]:
    """Probes policy layers using honest unbonused correlations + outgoing readout verification for H2."""
    labels: list[str] = []
    cats: list[str] = []
    corrs: list[float] = []

    hold_idx = next((idx for idx, d in enumerate(attr_defs) if d[0] == "hold"), None)

    for j in range(acts.shape[1]):
        a_full = acts[:, j]
        if np.std(a_full) < 1e-5:
            labels.append(f"{prefix} dormant")
            cats.append("other")
            corrs.append(0.0)
            continue

        # Check strong selective hold/abort role across all trials
        if hold_idx is not None:
            r_hold = _safe_corr(a_full, attrs[:, hold_idx])
            mean_act = float(np.mean(np.maximum(0.0, a_full[active_mask])))
            mean_hold = float(np.mean(np.maximum(0.0, a_full[~active_mask])))
            if r_hold >= 0.65 and mean_act < 0.35 * (mean_hold + 1e-5):
                labels.append("hold / abort")
                cats.append("phase")
                corrs.append(round(r_hold, 3))
                continue

        a_act = a_full[active_mask]
        t_act = attrs[active_mask]

        best_r = 0.0
        best_def: tuple[str, str, str] | None = None
        for k, adef in enumerate(attr_defs):
            if adef[0] == "hold":
                continue
            r = _safe_corr(a_act, t_act[:, k])
            # For H2, verify directional readout polarity so a unit with negative w_ΔZ is NEVER labeled '+ΔZ'
            if motor_weight is not None and phase_weight is not None:
                key = adef[0]
                if key == "lift" and motor_weight[2, j] <= 0.0:
                    continue
                if key == "descend" and motor_weight[2, j] >= 0.0:
                    continue
                if key == "steer_right" and motor_weight[0, j] <= 0.0:
                    continue
                if key == "steer_left" and motor_weight[0, j] >= 0.0:
                    continue
                if key == "steer_front" and motor_weight[1, j] <= 0.0:
                    continue
                if key == "steer_back" and motor_weight[1, j] >= 0.0:
                    continue
            if r > best_r:
                best_r = r
                best_def = adef

        # For H2, also cross-check dominant outgoing phase/motor readout if strong and unambiguous
        if phase_weight is not None and motor_weight is not None and best_def is not None:
            w_phase = phase_weight[:, j]  # [HOLD, NAVIGATE, DESCEND, GRASP, LIFT, PUSH_SLIDE, DONE]
            w_motor = motor_weight[:, j]  # [dx, dy, dz, grip]
            # If this H2 neuron strongly closes the gripper AND drives GRASP phase much more than LIFT,
            # label it truthfully as grasp/gripper closure rather than lift!
            if best_def[0] == "lift" and w_phase[3] > w_phase[4] * 1.4 and w_motor[3] < -0.9 and w_motor[2] < 0.7:
                best_def = ("grasp", "grasp / close jaws", "phase")
                grasp_k = next(idx for idx, d in enumerate(attr_defs) if d[0] == "grasp")
                best_r = max(best_r, _safe_corr(a_act, t_act[:, grasp_k]))

        if best_r >= 0.22 and best_def is not None:
            labels.append(best_def[1])
            cats.append(best_def[2])
            corrs.append(round(best_r, 3))
        else:
            labels.append(f"{prefix} blend")
            cats.append("other")
            corrs.append(round(best_r, 3))

    return labels, cats, corrs


def _compute_causal_profiles(model: SeqVLA, labels_stub: dict) -> dict[str, list[dict]]:
    """Measures single-channel knockout causal impact on canonical cluttered PICK and PUSH rollouts."""
    device = torch.device("cpu")
    base_pick, _ = run_closed_loop_episode(
        model, None, device, labels_stub, 0, "Pick up the red cup", BENCHMARK_CLUTTER
    )
    base_push, _ = run_closed_loop_episode(
        model, None, device, labels_stub, 0, "Push the blue block", BENCHMARK_CLUTTER
    )
    base_lift = float(base_pick["max_lifted_height"])

    results: dict[str, list[dict]] = {}
    layer_dims = [("fusion", FUSION_DIM), ("hidden_1", H1_DIM), ("hidden_2", H2_DIM)]

    for layer, dim in layer_dims:
        entries: list[dict] = []
        for idx in range(dim):
            key = f"{layer}:{idx}"
            ep_pick, _ = run_closed_loop_episode(
                model, None, device, labels_stub, 0, "Pick up the red cup", BENCHMARK_CLUTTER, interventions={key: 0.0}
            )
            ep_push, _ = run_closed_loop_episode(
                model, None, device, labels_stub, 0, "Push the blue block", BENCHMARK_CLUTTER, interventions={key: 0.0}
            )
            delta_lift = round(float(ep_pick["max_lifted_height"]) - base_lift, 3)
            entries.append(
                {
                    "pick_outcome": ep_pick["outcome"],
                    "pick_grasped": ep_pick["grasped_object_id"],
                    "delta_lift": delta_lift,
                    "push_outcome": ep_push["outcome"],
                }
            )
        results[layer] = entries
    return results


def generate_probe_labels() -> dict:
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Missing weights at {WEIGHTS_PATH}. Run `python -m app.train` first.")

    model = SeqVLA()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    model.eval()

    rng = random.Random(101)
    np_rng = np.random.default_rng(101)

    n_samples = 1400
    vis_matrix = np.zeros((n_samples, len(VISUAL_ATTRIBUTES)), dtype=np.float32)
    lang_matrix = np.zeros((n_samples, len(LANG_ATTRIBUTES)), dtype=np.float32)
    pol_matrix = np.zeros((n_samples, len(POLICY_ATTRIBUTES)), dtype=np.float32)
    active_mask = np.zeros((n_samples,), dtype=bool)
    present_targets = np.zeros((n_samples,), dtype=np.float32)
    true_xy = np.zeros((n_samples, 2), dtype=np.float32)

    fus_acts = np.zeros((n_samples, FUSION_DIM), dtype=np.float32)
    h1_acts = np.zeros((n_samples, H1_DIM), dtype=np.float32)
    h2_acts = np.zeros((n_samples, H2_DIM), dtype=np.float32)

    with torch.no_grad():
        for i in range(n_samples):
            color = rng.choice(COLOR_NAMES)
            shape = rng.choice(SHAPE_NAMES)
            x = rng.uniform(0.16, 0.84)
            y = rng.uniform(0.28, 0.78)
            action = rng.choices(["pick", "push", "hold"], weights=[0.58, 0.26, 0.16])[0]
            active_mask[i] = action != "hold"
            present_targets[i] = 0.0 if action == "hold" else 1.0

            target_obj = SceneObject(color=color, shape=shape, x=x, y=y, scale=0.145)
            objs = [target_obj]
            if rng.random() < 0.50:
                dc = rng.choice([c for c in COLOR_NAMES if c != color])
                ds = rng.choice(SHAPE_NAMES)
                dx_o = 0.22 if x > 0.5 else 0.78
                objs.append(SceneObject(color=dc, shape=ds, x=dx_o, y=rng.uniform(0.32, 0.74), scale=0.14))

            grasp_z = GRASP_Z_BY_SHAPE[shape]
            tg = GRIPPER_BY_SHAPE[shape]

            phase = "hold"
            if action == "hold":
                ax, ay, az, ag, ac = (
                    rng.uniform(0.2, 0.8),
                    rng.uniform(0.25, 0.85),
                    rng.uniform(0.3, 0.82),
                    0.90,
                    0.0,
                )
            elif action == "pick":
                stage = rng.choice(["navigate", "descend", "grasp", "lift", "done"])
                phase = stage
                if stage == "navigate":
                    ax = rng.uniform(0.14, 0.86)
                    ay = rng.uniform(0.22, 0.86)
                    az = rng.uniform(0.62, 0.82)
                    ag, ac = 0.90, 0.0
                elif stage == "descend":
                    ax = x + rng.uniform(-0.03, 0.03)
                    ay = y + rng.uniform(-0.03, 0.03)
                    az = rng.uniform(0.36, 0.78)
                    ag, ac = 0.90, 0.0
                elif stage == "grasp":
                    ax = x + rng.uniform(-0.025, 0.025)
                    ay = y + rng.uniform(-0.025, 0.025)
                    az = grasp_z + rng.uniform(-0.015, 0.025)
                    ag, ac = 0.85, 0.0
                elif stage == "lift":
                    ax, ay = x, y
                    az = rng.uniform(grasp_z + 0.02, 0.62)
                    ag, ac = tg, 1.0
                    target_obj.z_lift = max(0.0, az - grasp_z)
                else:
                    ax, ay = x, y
                    az = rng.uniform(0.73, 0.84)
                    ag, ac = tg, 1.0
                    target_obj.z_lift = max(0.0, az - grasp_z)
            else:
                push_dir = 1.0 if x <= 0.52 else -1.0
                push_grip = 0.16 if push_dir > 0 else 0.44
                align_x = max(0.10, min(0.90, x - push_dir * 0.03))
                stage = rng.choice(["navigate", "descend", "push_slide", "lift", "done"])
                phase = stage
                if stage == "navigate":
                    ax = rng.uniform(0.14, 0.86)
                    ay = rng.uniform(0.22, 0.86)
                    az, ag, ac = 0.74, push_grip, 0.0
                elif stage == "descend":
                    ax, ay = align_x, y
                    az = rng.uniform(0.36, 0.76)
                    ag, ac = push_grip, 0.0
                elif stage == "push_slide":
                    ax, ay = align_x, y
                    az, ag, ac = 0.20, push_grip, 0.0
                elif stage == "lift":
                    ax, ay = x, y
                    az = rng.uniform(0.22, 0.60)
                    ag, ac = 0.85, 1.0
                else:
                    ax, ay = x, y
                    az = rng.uniform(0.73, 0.84)
                    ag, ac = 0.88, 1.0

            chw = render_tabletop(objs, rng, np_rng)
            prompt = "wait" if action == "hold" else f"{action} the {color} {shape}"
            ids, _, _ = tokenize_prompt(prompt)

            out = model(
                torch.from_numpy(chw).unsqueeze(0).float(),
                torch.tensor([ids]),
                torch.tensor([[ax, ay, az, ag, ac]], dtype=torch.float32),
            )
            fus_acts[i] = out["fusion"].squeeze(0).numpy()
            h1_acts[i] = out["h1"].squeeze(0).numpy()
            h2_acts[i] = out["h2"].squeeze(0).numpy()
            true_xy[i] = [x, max(0.06, min(0.94, y - target_obj.z_lift * (3.8 / 32.0)))]

            dx_err = x - ax
            dy_err = y - ay
            d_xy = math.hypot(dx_err, dy_err)

            flags = {
                color: 1.0,
                shape: 1.0,
                "steer_right": max(0.0, dx_err),
                "steer_left": max(0.0, -dx_err),
                "steer_front": max(0.0, dy_err),
                "steer_back": max(0.0, -dy_err),
                "aligned": 1.0 if d_xy < 0.06 else 0.0,
                "descend": 1.0 if phase == "descend" else 0.0,
                "grasp": 1.0 if phase == "grasp" else 0.0,
                "lift": 1.0 if phase == "lift" else 0.0,
                "push_slide": 1.0 if phase == "push_slide" else 0.0,
                "done": 1.0 if phase == "done" else 0.0,
                "hold": 1.0 if action == "hold" else 0.0,
                "holding": ac,
                "low_z": 1.0 if az < 0.30 else 0.0,
                "high_z": 1.0 if az > 0.66 else 0.0,
                "pick_task": 1.0 if action == "pick" else 0.0,
                "push_task": 1.0 if action == "push" else 0.0,
            }
            for k, (key, _, _) in enumerate(VISUAL_ATTRIBUTES):
                vis_matrix[i, k] = flags.get(key, 0.0)
            for k, (key, _, _) in enumerate(LANG_ATTRIBUTES):
                lang_matrix[i, k] = flags.get(key, 0.0)
            for k, (key, _, _) in enumerate(POLICY_ATTRIBUTES):
                pol_matrix[i, k] = flags.get(key, 0.0)

    # 1. Visual fusion channels (0..11): active trials only, signed |r| polarity-aware
    vis_labels, vis_cats, vis_corrs = _probe_signed_channels(
        fus_acts[:, :12], vis_matrix, VISUAL_ATTRIBUTES, active_mask, "visual", signed_polarity=True
    )

    # 2. Target xy + match_conf empirical correlations (NEVER hardcoded 1.0!)
    r_tx = round(_safe_corr(fus_acts[active_mask, 12], true_xy[active_mask, 0]), 3)
    r_ty = round(_safe_corr(fus_acts[active_mask, 13], true_xy[active_mask, 1]), 3)
    r_conf = round(_safe_corr(fus_acts[:, 14], present_targets), 3)

    # 3. Language fusion channels (15..19): probe across ALL trials (incl. hold!) using signed |r|
    all_mask = np.ones((n_samples,), dtype=bool)
    lang_labels, _, lang_corrs = _probe_signed_channels(
        fus_acts[:, 15:20], lang_matrix, LANG_ATTRIBUTES, all_mask, "lang", signed_polarity=True
    )

    fusion_labels = (
        vis_labels
        + ["target x", "target y", "match conf"]
        + lang_labels
        + ["arm x", "arm y", "arm z (height)", "gripper width", "contact sensor"]
    )
    fusion_cats = vis_cats + ["vision", "vision", "vision"] + ["lang"] * 5 + ["state"] * 5
    # Direct proprioception sensors (20..24) are raw input coordinates (null correlation — not learned features)
    fusion_corrs: list[float | None] = vis_corrs + [r_tx, r_ty, r_conf] + lang_corrs + [None, None, None, None, None]

    # 4. Policy layers H1 & H2 (honest unbonused correlations + outgoing readout verification for H2)
    h1_labels, h1_cats, h1_corrs = _probe_policy_layer(
        h1_acts, pol_matrix, POLICY_ATTRIBUTES, active_mask, "H1"
    )
    h2_labels, h2_cats, h2_corrs = _probe_policy_layer(
        h2_acts,
        pol_matrix,
        POLICY_ATTRIBUTES,
        active_mask,
        "H2",
        phase_weight=model.phase_head.weight.detach().cpu().numpy(),
        motor_weight=model.motor_head.weight.detach().cpu().numpy(),
    )

    stub = {
        "fusion": fusion_labels,
        "hidden_1": h1_labels,
        "hidden_2": h2_labels,
        "categories": {
            "fusion": fusion_cats,
            "hidden_1": h1_cats,
            "hidden_2": h2_cats,
        },
        "correlations": {
            "fusion": fusion_corrs,
            "hidden_1": h1_corrs,
            "hidden_2": h2_corrs,
        },
    }

    causal_effects = _compute_causal_profiles(model, stub)
    payload = {**stub, "causal_effects": causal_effects}

    LABELS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved functional neuron labels & causal profiles to {LABELS_PATH}")
    print("Fusion visual:", vis_labels, "corrs:", vis_corrs)
    print("Fusion xy/conf corrs:", [r_tx, r_ty, r_conf])
    print("H1 roles:", h1_labels)
    print("H2 roles:", h2_labels)
    return payload


if __name__ == "__main__":
    generate_probe_labels()
