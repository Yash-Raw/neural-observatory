#!/usr/bin/env python3
"""
Cross-runtime Python (PyTorch) <-> Browser (TypeScript/Node 22) 1:1 parity verifier.

Executes 42 diverse rollouts (presets, causal knockouts, mid-rollout perturbations,
open-loop frozen-vision comparisons, bidirectional PUSH, OOV/distractor negatives,
and 20 seeded random PICK/PUSH stress scenes) plus per-layer neuron inspection
in BOTH runtimes and fails on any behavioral or structural divergence.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.episode import compute_neuron_detail, run_closed_loop_episode  # noqa: E402
from app.model import LABELS_PATH, WEIGHTS_PATH, SeqVLA  # noqa: E402


CLUTTER_OBJECTS = [
    {"id": "cup-red", "color": "red", "shape": "cup", "x": 0.27, "y": 0.50, "scale": 0.145},
    {"id": "blk-red", "color": "red", "shape": "block", "x": 0.73, "y": 0.44, "scale": 0.145},
    {"id": "blk-blue", "color": "blue", "shape": "block", "x": 0.52, "y": 0.68, "scale": 0.140},
]

SINGLE_CUP = [
    {"id": "cup-red", "color": "red", "shape": "cup", "x": 0.34, "y": 0.48, "scale": 0.145},
]

CUP_VS_BOWL = [
    {"id": "cup-blue", "color": "blue", "shape": "cup", "x": 0.70, "y": 0.48, "scale": 0.145},
    {"id": "bowl-green", "color": "green", "shape": "bowl", "x": 0.30, "y": 0.54, "scale": 0.145},
]


def build_cases() -> list[dict]:
    cases: list[dict] = [
        {
            "name": "preset_grounding_red_cup",
            "prompt": "Pick up the red cup",
            "objects": CLUTTER_OBJECTS,
            "inspect": [
                {"step": 0, "layer": "fusion", "index": 15},
                {"step": 0, "layer": "fusion", "index": 24},
                {"step": 0, "layer": "hidden_1", "index": 0},
                {"step": 0, "layer": "hidden_2", "index": 5},
                {"step": 0, "layer": "phase_head", "index": 1},
                {"step": 0, "layer": "motor_head", "index": 3},
                {"step": 0, "layer": "action_head", "index": 0},
            ],
        },
        {
            "name": "preset_target_switch_red_block",
            "prompt": "Pick up the red block",
            "objects": CLUTTER_OBJECTS,
        },
        {
            "name": "preset_push_blue_block",
            "prompt": "Push the blue block",
            "objects": CLUTTER_OBJECTS,
        },
        {
            "name": "preset_closed_loop_nudge_recovery",
            "prompt": "Pick up the red cup",
            "objects": SINGLE_CUP,
            "perturbations": [{"step": 4, "object_id": "cup-red", "x": 0.65, "y": 0.52}],
            "open_loop_frozen_vision": False,
        },
        {
            "name": "preset_open_loop_frozen_vision_miss",
            "prompt": "Pick up the red cup",
            "objects": SINGLE_CUP,
            "perturbations": [{"step": 4, "object_id": "cup-red", "x": 0.65, "y": 0.52}],
            "open_loop_frozen_vision": True,
        },
        {
            "name": "preset_ablation_f25_tactile_blindness",
            "prompt": "Pick up the red cup",
            "objects": CLUTTER_OBJECTS,
            "interventions": {"fusion:24": 0.0},
            "inspect": [
                {"step": 6, "layer": "fusion", "index": 24},
                {"step": 6, "layer": "hidden_1", "index": 2},
            ],
        },
        {
            "name": "preset_ablation_f15_match_blindness",
            "prompt": "Pick up the red cup",
            "objects": CLUTTER_OBJECTS,
            "interventions": {"fusion:14": 0.0},
        },
        {
            "name": "preset_ablation_h1_0_knockout",
            "prompt": "Pick up the red cup",
            "objects": CLUTTER_OBJECTS,
            "interventions": {"hidden_1:0": 0.0},
            "inspect": [{"step": 0, "layer": "hidden_1", "index": 0}],
        },
        {
            "name": "preset_ablation_h2_0_knockout",
            "prompt": "Pick up the red cup",
            "objects": CLUTTER_OBJECTS,
            "interventions": {"hidden_2:0": 0.0},
            "inspect": [
                {"step": 0, "layer": "hidden_2", "index": 0},
                {"step": 0, "layer": "motor_head", "index": 0},
            ],
        },
        {
            "name": "cup_vs_bowl_blue_cup",
            "prompt": "Pick up the blue cup",
            "objects": CUP_VS_BOWL,
        },
        {
            "name": "cup_vs_bowl_green_bowl",
            "prompt": "Pick up the green bowl",
            "objects": CUP_VS_BOWL,
        },
        {
            "name": "shape_only_prompt_single_cup",
            "prompt": "Pick up the cup on the table",
            "objects": SINGLE_CUP,
        },
        {
            "name": "negative_missing_green_bowl",
            "prompt": "Pick up the green bowl",
            "objects": CLUTTER_OBJECTS,
        },
        {
            "name": "negative_oov_purple_triangle",
            "prompt": "Pick up the purple triangle",
            "objects": CLUTTER_OBJECTS,
        },
        {
            "name": "negative_gibberish_xyzzy",
            "prompt": "xyzzy quux",
            "objects": CLUTTER_OBJECTS,
        },
        {
            "name": "negative_same_color_wrong_shape_centered",
            "prompt": "Pick up the red bowl",
            "objects": [{"id": "cup-red", "color": "red", "shape": "cup", "x": 0.50, "y": 0.50, "scale": 0.145}],
        },
        {
            "name": "explicit_hold_command",
            "prompt": "Hold position",
            "objects": CLUTTER_OBJECTS,
        },
    ]

    # Bidirectional PUSH sweep across table X positions
    for x_pos in (0.20, 0.35, 0.50, 0.65, 0.80):
        cases.append(
            {
                "name": f"push_sweep_x_{int(x_pos * 100)}",
                "prompt": "Push the red block",
                "objects": [
                    {"id": "blk-red", "color": "red", "shape": "block", "x": x_pos, "y": 0.52, "scale": 0.145},
                ],
            }
        )

    # 20 seeded random multi-object PICK & PUSH stress cases
    rng = random.Random(2026)
    colors = ["red", "blue", "green", "yellow"]
    shapes = ["cup", "block", "bowl"]
    for i in range(20):
        n_objs = rng.choice([1, 2, 3])
        objs = []
        used = set()
        for j in range(n_objs):
            while True:
                c = rng.choice(colors)
                s = rng.choice(shapes)
                if (c, s) not in used:
                    used.add((c, s))
                    break
            for _ in range(40):
                ox = round(rng.uniform(0.20, 0.80), 3)
                oy = round(rng.uniform(0.32, 0.72), 3)
                if all(((ox - o["x"]) ** 2 + (oy - o["y"]) ** 2) ** 0.5 >= 0.24 for o in objs):
                    break
            objs.append({"id": f"o-{j}", "color": c, "shape": s, "x": ox, "y": oy, "scale": 0.145})
        target = objs[0]
        verb = "Pick up" if i < 10 else "Push"
        cases.append(
            {
                "name": f"random_{verb.lower().replace(' ', '_')}_{i:02d}",
                "prompt": f"{verb} the {target['color']} {target['shape']}",
                "objects": objs,
            }
        )

    return cases


def main() -> int:
    cases = build_cases()
    print(f"Running {len(cases)} cross-runtime parity scenarios (PyTorch vs Node 22 TypeScript)...")

    model = SeqVLA()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    model.eval()
    neuron_labels = json.loads(LABELS_PATH.read_text())

    # 1. Run Node 22 TypeScript browser engine
    proc = subprocess.run(
        ["node", str(REPO_ROOT / "scripts" / "verify_parity.mjs")],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print("Node parity runner failed:", proc.stderr, file=sys.stderr)
        return 1
    js_results = json.loads(proc.stdout)

    # 2. Run PyTorch backend engine & compare 1:1
    mismatches: list[str] = []
    max_float_delta = 0.0

    for idx, c in enumerate(cases):
        js = js_results[idx]
        interventions = c.get("interventions") or {}
        ep, step_caches = run_closed_loop_episode(
            model=model,
            observer=None,
            device=torch.device("cpu"),
            neuron_labels=neuron_labels,
            episode_id=idx + 1,
            prompt=c["prompt"],
            objects_raw=c["objects"],
            interventions=interventions,
            max_steps=c.get("max_steps", 18),
            start_arm=c.get("start_arm"),
            perturbations=c.get("perturbations"),
            open_loop_frozen_vision=bool(c.get("open_loop_frozen_vision", False)),
        )

        name = c["name"]
        if ep["outcome"] != js["outcome"]:
            mismatches.append(f"[{name}] outcome Py={ep['outcome']} vs JS={js['outcome']}")
        if ep["grasped_object_id"] != js["grasped_object_id"]:
            mismatches.append(f"[{name}] grasped Py={ep['grasped_object_id']} vs JS={js['grasped_object_id']}")
        if ep["phase_timeline"] != js["phase_timeline"]:
            mismatches.append(f"[{name}] timeline Py={ep['phase_timeline']} vs JS={js['phase_timeline']}")
        if abs(ep["max_lifted_height"] - js["max_lifted_height"]) > 1e-3:
            mismatches.append(
                f"[{name}] max_lifted_height Py={ep['max_lifted_height']} vs JS={js['max_lifted_height']}"
            )
        if len(ep["steps"]) != len(js["steps"]):
            mismatches.append(f"[{name}] step_count Py={len(ep['steps'])} vs JS={len(js['steps'])}")
            continue

        for s_idx, (ps, jss) in enumerate(zip(ep["steps"], js["steps"])):
            if ps["phase"] != jss["phase"]:
                mismatches.append(f"[{name} step {s_idx}] phase Py={ps['phase']} vs JS={jss['phase']}")
            if ps["action_name"] != jss["action_name"]:
                mismatches.append(
                    f"[{name} step {s_idx}] action Py={ps['action_name']} vs JS={jss['action_name']}"
                )
            if ps["command"] != jss["command"]:
                mismatches.append(f"[{name} step {s_idx}] command Py={ps['command']!r} vs JS={jss['command']!r}")
            if ps["explanation"] != jss["explanation"]:
                mismatches.append(
                    f"[{name} step {s_idx}] explanation Py={ps['explanation']!r} vs JS={jss['explanation']!r}"
                )
            if ps["arm"]["holding_id"] != jss["arm"]["holding_id"]:
                mismatches.append(
                    f"[{name} step {s_idx}] holding_id Py={ps['arm']['holding_id']} vs JS={jss['arm']['holding_id']}"
                )
            if ps["arm"]["push_complete"] != jss["arm"]["push_complete"]:
                mismatches.append(
                    f"[{name} step {s_idx}] push_complete Py={ps['arm']['push_complete']} vs JS={jss['arm']['push_complete']}"
                )

            # Check float tolerances
            for key in ("x", "y", "z", "gripper", "contact"):
                d = abs(ps["arm"][key] - jss["arm"][key])
                max_float_delta = max(max_float_delta, d)
                if d > 1e-3:
                    mismatches.append(f"[{name} step {s_idx}] arm.{key} Py={ps['arm'][key]} vs JS={jss['arm'][key]}")
            for key in ("dx", "dy", "dz"):
                d = abs(ps["delta"][key] - jss["delta"][key])
                max_float_delta = max(max_float_delta, d)
                if d > 1e-3:
                    mismatches.append(
                        f"[{name} step {s_idx}] delta.{key} Py={ps['delta'][key]} vs JS={jss['delta'][key]}"
                    )
            d_gc = abs(ps["gripper_cmd"] - jss["gripper_cmd"])
            max_float_delta = max(max_float_delta, d_gc)
            if d_gc > 1e-3:
                mismatches.append(
                    f"[{name} step {s_idx}] gripper_cmd Py={ps['gripper_cmd']} vs JS={jss['gripper_cmd']}"
                )
            for a, b in zip(ps["attended_xy"], jss["attended_xy"]):
                d = abs(a - b)
                max_float_delta = max(max_float_delta, d)
                if d > 1e-3:
                    mismatches.append(
                        f"[{name} step {s_idx}] attended_xy Py={ps['attended_xy']} vs JS={jss['attended_xy']}"
                    )
            d_mc = abs(ps["match_confidence"] - jss["match_confidence"])
            max_float_delta = max(max_float_delta, d_mc)
            if d_mc > 1e-3:
                mismatches.append(
                    f"[{name} step {s_idx}] match_confidence Py={ps['match_confidence']} vs JS={jss['match_confidence']}"
                )

            # Top-4 incoming edge order exact parity
            for ek, jk in (("h1", "h1_edges"), ("h2", "h2_edges"), ("phase", "phase_edges"), ("motor", "motor_edges")):
                py_edges = [[e["src"] for e in row] for row in ps["edges"][ek]]
                if py_edges != jss[jk]:
                    mismatches.append(f"[{name} step {s_idx}] edges.{ek} ordering diverged")

        # Neuron inspection parity
        for insp in js["inspections"]:
            q = insp["query"]
            step_idx = min(q["step"], len(step_caches) - 1)
            py_detail = compute_neuron_detail(
                model=model,
                inputs_cache=step_caches[step_idx],
                neuron_labels=neuron_labels,
                layer=q["layer"],
                index=q["index"],
                ref_id=idx + 1,
                interventions=interventions,
            )
            js_detail = insp["detail"]
            if js_detail is None:
                mismatches.append(f"[{name}] JS inspect returned None for {q}")
                continue
            for field in ("label", "activation_fn", "intervened"):
                if py_detail[field] != js_detail[field]:
                    mismatches.append(
                        f"[{name} inspect {q}] {field} Py={py_detail[field]!r} vs JS={js_detail[field]!r}"
                    )
            for field in ("bias", "pre_activation", "activation"):
                d = abs(py_detail[field] - js_detail[field])
                max_float_delta = max(max_float_delta, d)
                if d > 1e-3:
                    mismatches.append(
                        f"[{name} inspect {q}] {field} Py={py_detail[field]} vs JS={js_detail[field]}"
                    )
            py_contrib_idx = [c_item["index"] for c_item in py_detail["contributions"][:6]]
            js_contrib_idx = [c_item["index"] for c_item in js_detail["contributions"][:6]]
            if py_contrib_idx != js_contrib_idx:
                mismatches.append(
                    f"[{name} inspect {q}] top-6 contribution order Py={py_contrib_idx} vs JS={js_contrib_idx}"
                )

    if mismatches:
        print(f"FAILED: {len(mismatches)} parity mismatch(es) found:", file=sys.stderr)
        for m in mismatches[:30]:
            print("  -", m, file=sys.stderr)
        return 1

    print(
        f"PASSED: {len(cases)}/{len(cases)} scenarios matched 1:1 "
        f"(0 outcome/timeline/command/edge/inspection diffs; max float delta={max_float_delta:.6f})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
