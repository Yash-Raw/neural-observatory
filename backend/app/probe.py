from __future__ import annotations

import json
import math
import random
import numpy as np
import torch

from .model import (
    COLOR_NAMES,
    FUSION_DIM,
    H1_DIM,
    H2_DIM,
    LABELS_PATH,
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

POLICY_ATTRIBUTES = [
    ("steer_right", "steer right (+ΔX)", "nav"),
    ("steer_left", "steer left (-ΔX)", "nav"),
    ("steer_front", "steer front (+ΔY)", "nav"),
    ("steer_back", "steer back (-ΔY)", "nav"),
    ("aligned", "aligned over target", "nav"),
    ("descend", "descend (-ΔZ)", "phase"),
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


def _probe_layer(
    acts: np.ndarray,
    attrs: np.ndarray,
    attr_defs: list[tuple[str, str, str]],
    active_mask: np.ndarray,
    prefix: str,
    allow_hold_shortcut: bool = True,
) -> tuple[list[str], list[str], list[float]]:
    labels: list[str] = []
    cats: list[str] = []
    corrs: list[float] = []

    hold_idx = next((idx for idx, d in enumerate(attr_defs) if d[0] == "hold"), None)

    for j in range(acts.shape[1]):
        a = acts[:, j]
        if np.std(a) < 1e-5:
            labels.append(f"{prefix} dormant")
            cats.append("other")
            corrs.append(0.0)
            continue

        if allow_hold_shortcut and hold_idx is not None:
            t_hold = attrs[:, hold_idx]
            if np.std(t_hold) > 1e-5:
                r_hold = float(np.corrcoef(a, t_hold)[0, 1])
                # Only label as hold/abort if neuron is strongly selective for hold AND quieter during active tasks
                if r_hold >= 0.65 and float(np.mean(a[active_mask])) < 0.35 * float(np.mean(a[~active_mask]) + 1e-5):
                    labels.append("hold / abort")
                    cats.append("phase")
                    corrs.append(round(r_hold, 3))
                    continue

        # Evaluate correlation over active trials; prefer specific phase/nav roles over generic state
        a_act = a[active_mask] if allow_hold_shortcut else a
        attrs_act = attrs[active_mask] if allow_hold_shortcut else attrs

        best_score = 0.0
        best_r = 0.0
        best_label = f"{prefix} feature"
        best_cat = "other"

        if np.std(a_act) > 1e-5:
            for k, (key, readable, cat) in enumerate(attr_defs):
                if key == "hold" and allow_hold_shortcut:
                    continue
                t = attrs_act[:, k]
                if np.std(t) < 1e-5:
                    continue
                r = float(np.corrcoef(a_act, t)[0, 1])
                # Slight specificity preference so phase/nav roles beat broad binary state flags when close
                bonus = 1.12 if cat in ("nav", "phase", "vision") else 0.92 if key == "holding" else 1.0
                score = r * bonus
                if score > best_score:
                    best_score = score
                    best_r = r
                    best_label = readable
                    best_cat = cat

        if best_r >= 0.18:
            labels.append(best_label)
            cats.append(best_cat)
            corrs.append(round(best_r, 3))
        else:
            labels.append(f"{prefix} blend")
            cats.append("other")
            corrs.append(round(best_r, 3))

    return labels, cats, corrs


def generate_probe_labels() -> dict:
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Missing weights at {WEIGHTS_PATH}. Run `python -m app.train` first.")

    model = SeqVLA()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    model.eval()

    rng = random.Random(101)
    np_rng = np.random.default_rng(101)

    n_samples = 1200
    vis_matrix = np.zeros((n_samples, len(VISUAL_ATTRIBUTES)), dtype=np.float32)
    pol_matrix = np.zeros((n_samples, len(POLICY_ATTRIBUTES)), dtype=np.float32)
    active_mask = np.zeros((n_samples,), dtype=bool)

    fus_acts = np.zeros((n_samples, FUSION_DIM), dtype=np.float32)
    h1_acts = np.zeros((n_samples, H1_DIM), dtype=np.float32)
    h2_acts = np.zeros((n_samples, H2_DIM), dtype=np.float32)

    with torch.no_grad():
        for i in range(n_samples):
            color = rng.choice(COLOR_NAMES)
            shape = rng.choice(SHAPE_NAMES)
            x = rng.uniform(0.18, 0.82)
            y = rng.uniform(0.28, 0.78)
            action = rng.choices(["pick", "push", "hold"], weights=[0.62, 0.24, 0.14])[0]
            active_mask[i] = action != "hold"

            target_obj = SceneObject(color=color, shape=shape, x=x, y=y, scale=0.145)
            objs = [target_obj]
            if rng.random() < 0.45:
                dc = rng.choice([c for c in COLOR_NAMES if c != color])
                ds = rng.choice(SHAPE_NAMES)
                dx = 0.22 if x > 0.5 else 0.78
                objs.append(SceneObject(color=dc, shape=ds, x=dx, y=rng.uniform(0.32, 0.74), scale=0.14))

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
            else:  # push
                push_dir = 1.0
                align_x = max(0.10, min(0.86, x - push_dir * 0.075))
                stage = rng.choice(["navigate", "descend", "push_slide", "lift", "done"])
                phase = stage
                if stage == "navigate":
                    ax = rng.uniform(0.14, 0.86)
                    ay = rng.uniform(0.22, 0.86)
                    az, ag, ac = 0.74, 0.30, 0.0
                elif stage == "descend":
                    ax, ay = align_x, y
                    az = rng.uniform(0.36, 0.76)
                    ag, ac = 0.28, 0.0
                elif stage == "push_slide":
                    ax, ay = align_x, y
                    az, ag, ac = 0.20, 0.26, 0.0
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
            for k, (key, _, _) in enumerate(POLICY_ATTRIBUTES):
                pol_matrix[i, k] = flags.get(key, 0.0)

    vis_labels, vis_cats, vis_corrs = _probe_layer(
        fus_acts[:, :12], vis_matrix, VISUAL_ATTRIBUTES, active_mask, "visual", allow_hold_shortcut=False
    )
    fusion_labels = vis_labels + [
        "target x",
        "target y",
        "match conf",
        "lang intent 1",
        "lang intent 2",
        "lang intent 3",
        "lang intent 4",
        "lang intent 5",
        "arm x",
        "arm y",
        "arm z (height)",
        "gripper width",
        "contact sensor",
    ]
    fusion_cats = vis_cats + [
        "vision",
        "vision",
        "vision",
        "lang",
        "lang",
        "lang",
        "lang",
        "lang",
        "state",
        "state",
        "state",
        "state",
        "state",
    ]

    h1_labels, h1_cats, h1_corrs = _probe_layer(h1_acts, pol_matrix, POLICY_ATTRIBUTES, active_mask, "H1")
    h2_labels, h2_cats, h2_corrs = _probe_layer(h2_acts, pol_matrix, POLICY_ATTRIBUTES, active_mask, "H2")

    payload = {
        "fusion": fusion_labels,
        "hidden_1": h1_labels,
        "hidden_2": h2_labels,
        "categories": {
            "fusion": fusion_cats,
            "hidden_1": h1_cats,
            "hidden_2": h2_cats,
        },
        "correlations": {
            "fusion": vis_corrs + [1.0] * 13,
            "hidden_1": h1_corrs,
            "hidden_2": h2_corrs,
        },
    }
    LABELS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved functional neuron labels to {LABELS_PATH}")
    print("H1 roles:", h1_labels)
    print("H2 roles:", h2_labels)
    return payload


if __name__ == "__main__":
    generate_probe_labels()
