from __future__ import annotations

import base64
import concurrent.futures
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

import app.main as main_mod
from app.episode import EpisodeStore
from app.main import app
from app.model import (
    ACTION_NAMES,
    DEFAULT_ARM_STATE,
    FUSION_DIM,
    H1_DIM,
    H2_DIM,
    LABELS_PATH,
    PHASE_NAMES,
    WEIGHTS_PATH,
    SeqVLA,
    tokenize_prompt,
)
from app.scene import SceneObject, render_tabletop_clean, render_tabletop_data_url

client = TestClient(app)

CUP_VS_BLOCK_URL = render_tabletop_data_url(
    [
        SceneObject("red", "cup", 0.27, 0.56),
        SceneObject("red", "block", 0.72, 0.45),
        SceneObject("blue", "block", 0.50, 0.72),
    ]
)

CLUTTER_OBJECTS = [
    {"id": "cup-red", "color": "red", "shape": "cup", "x": 0.27, "y": 0.50, "scale": 0.145},
    {"id": "blk-red", "color": "red", "shape": "block", "x": 0.73, "y": 0.44, "scale": 0.145},
    {"id": "blk-blue", "color": "blue", "shape": "block", "x": 0.52, "y": 0.68, "scale": 0.140},
]

SINGLE_CUP = [
    {"id": "cup-red", "color": "red", "shape": "cup", "x": 0.34, "y": 0.48, "scale": 0.145},
]


def infer(prompt: str, image_data_url: str = CUP_VS_BLOCK_URL, interventions: dict[str, float] | None = None):
    payload: dict = {"prompt": prompt, "image_data_url": image_data_url}
    if interventions is not None:
        payload["interventions"] = interventions
    r = client.post("/api/infer", json=payload)
    assert r.status_code == 200, r.text
    return r.json()


def test_tokenizer_synonyms_and_padding():
    ids, _words, canon = tokenize_prompt("Grab the crimson mug from the desk")
    assert canon == ["pick", "red", "cup"]
    assert len(ids) == 8 and ids[3:] == [0] * 5


def test_health():
    res = client.get("/health").json()
    assert res["status"] == "ok"
    assert res["model"] == "SeqVLA"
    assert res["phases"] == PHASE_NAMES


def test_cold_neuron_endpoint_returns_409_before_infer():
    with main_mod.STATE_LOCK:
        saved_cache = dict(main_mod.LAST_INFER_CACHE)
        saved_id = main_mod.CACHED_INFERENCE_ID
        saved_iv = dict(main_mod.LAST_INFER_INTERVENTIONS)
        main_mod.LAST_INFER_CACHE.clear()
        main_mod.LAST_INFER_INTERVENTIONS.clear()
        main_mod.CACHED_INFERENCE_ID = 0
    try:
        r = client.get("/api/neuron/hidden_1/0")
        assert r.status_code == 409
    finally:
        with main_mod.STATE_LOCK:
            main_mod.LAST_INFER_CACHE.update(saved_cache)
            main_mod.CACHED_INFERENCE_ID = saved_id
            main_mod.LAST_INFER_INTERVENTIONS.update(saved_iv)


def test_infer_schema_and_three_actions():
    assert ACTION_NAMES == ["PICK", "PUSH", "HOLD"]
    e = infer("Pick up the red cup")
    assert e["action"]["name"] in ACTION_NAMES
    assert len(e["attention_map"]) == 8 and len(e["attention_map"][0]) == 8
    assert len(e["head_attention_maps"]) == 2
    assert len(e["activations"]["hidden_1"]) == H1_DIM
    assert len(e["activations"]["hidden_2"]) == H2_DIM
    assert len(e["fusion"]) == FUSION_DIM
    assert len(e["edges"]["h1"]) == H1_DIM
    assert len(e["edges"]["h2"]) == H2_DIM
    assert len(e["edges"]["phase"]) == len(PHASE_NAMES)
    assert len(e["edges"]["motor"]) == 4
    assert "action" not in e["edges"]
    assert len(e["neuron_labels"]["hidden_1"]) == H1_DIM


def test_prompt_selects_target():
    cup = infer("Pick up the red cup")["attended_xy"]
    block = infer("Pick up the red block")["attended_xy"]
    assert cup[0] < 0.5 < block[0]
    push_res = infer("Push the blue block")
    assert push_res["action"]["name"] == "PUSH"


def test_hold_for_missing_object():
    assert infer("Pick up the green bowl")["action"]["name"] == "HOLD"


def test_image_payload_and_bad_image():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 80, 50)).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    assert client.post("/api/infer", json={"prompt": "wait", "image_data_url": url}).status_code == 200
    assert (
        client.post("/api/infer", json={"prompt": "wait", "image_data_url": "data:image/png;base64,AAAA"}).status_code
        == 400
    )


def test_neuron_endpoint_and_persisted_infer_interventions():
    e = infer("Pick up the red cup", interventions={"hidden_1:0": 0.0})
    n = client.get("/api/neuron/hidden_1/0").json()
    assert n["inference_id"] == e["inference_id"]
    assert n["intervened"] is True
    assert n["activation"] == 0.0
    assert len(n["contributions"]) == FUSION_DIM
    total = sum(c["contribution"] for c in n["contributions"]) + n["bias"]
    assert abs(total - n["pre_activation"]) < 0.01

    # Non-gated head layer must never claim intervened=True
    m = client.get("/api/neuron/motor_head/0").json()
    assert m["intervened"] is False

    # Fusion layer inspection works (including word->lang contributions on indices 15..19)
    f_lang = client.get("/api/neuron/fusion/15").json()
    assert f_lang["layer"] == "fusion"
    assert len(f_lang["contributions"]) >= 1

    assert client.get("/api/neuron/hidden_1/99").status_code == 400
    assert client.get("/api/neuron/nope/0").status_code == 404


def test_validation_rejects_malformed_interventions_and_blank_prompts():
    bad_payloads = [
        {"prompt": "   ", "objects": CLUTTER_OBJECTS},
        {"prompt": "Pick up the red cup", "objects": CLUTTER_OBJECTS, "interventions": {"hidden_1:abc": 0.0}},
        {"prompt": "Pick up the red cup", "objects": CLUTTER_OBJECTS, "interventions": {"hidden_1:99": 0.0}},
        {"prompt": "Pick up the red cup", "objects": CLUTTER_OBJECTS, "interventions": {"motor_head:0": 0.0}},
        {"prompt": "Pick up the red cup", "objects": CLUTTER_OBJECTS, "interventions": {"hidden_1:0": 999.0}},
    ]
    for payload in bad_payloads:
        r = client.post("/api/episode", json=payload)
        assert r.status_code == 422, f"Expected 422 for {payload}, got {r.status_code}"


def test_episode_pick_red_cup_and_red_block():
    r = client.post("/api/episode", json={"prompt": "Pick up the red cup", "objects": CLUTTER_OBJECTS})
    assert r.status_code == 200, r.text
    ep = r.json()
    assert ep["outcome"] == "PICKED", f"Expected PICKED, got {ep['outcome']} timeline={ep['phase_timeline']}"
    assert ep["grasped_object_id"] == "cup-red"
    assert ep["max_lifted_height"] >= 0.35
    phases = set(ep["phase_timeline"])
    assert {"NAVIGATE", "DESCEND", "GRASP", "LIFT"}.issubset(phases), f"Phases seen: {ep['phase_timeline']}"

    t_count = len(ep["steps"])
    assert len(ep["raster"]["hidden_1"]) == H1_DIM
    assert len(ep["raster"]["hidden_1"][0]) == t_count
    assert len(ep["raster"]["hidden_2"]) == H2_DIM
    assert len(ep["raster"]["fusion"]) == FUSION_DIM
    # Exact 32x32 RGB input frame + per-token attention & lang contributions present
    assert ep["steps"][0]["input_frame_rgb_b64"]
    assert len(base64.b64decode(ep["steps"][0]["input_frame_rgb_b64"])) == 32 * 32 * 3
    assert len(ep["steps"][0]["tokens"][0]["attention_map"]) == 8
    assert len(ep["steps"][0]["tokens"][0]["lang_fusion_contrib"]) == 5

    # Target switch preset: red block
    ep_blk = client.post("/api/episode", json={"prompt": "Pick up the red block", "objects": CLUTTER_OBJECTS}).json()
    assert ep_blk["outcome"] == "PICKED"
    assert ep_blk["grasped_object_id"] == "blk-red"


def test_episode_shape_only_prompt():
    single = [{"id": "cup-1", "color": "red", "shape": "cup", "x": 0.66, "y": 0.46, "scale": 0.145}]
    r = client.post("/api/episode", json={"prompt": "Pick up the cup on the table", "objects": single})
    assert r.status_code == 200, r.text
    ep = r.json()
    assert ep["outcome"] == "PICKED", f"timeline={ep['phase_timeline']}"


def test_episode_push_block_bidirectional_including_right_edge():
    # Center-left clutter push
    ep = client.post("/api/episode", json={"prompt": "Push the blue block", "objects": CLUTTER_OBJECTS}).json()
    assert ep["outcome"] == "PUSHED", f"timeline={ep['phase_timeline']}"
    start_x = next(o["x"] for o in ep["steps"][0]["objects"] if o["id"] == "blk-blue")
    end_x = next(o["x"] for o in ep["steps"][-1]["objects"] if o["id"] == "blk-blue")
    assert abs(end_x - start_x) >= 0.12

    # Right-edge block (x=0.80) must push leftward (-X) cleanly without pinning into the wall
    right_blk = [{"id": "blk-right", "color": "red", "shape": "block", "x": 0.80, "y": 0.52, "scale": 0.145}]
    ep_r = client.post("/api/episode", json={"prompt": "Push the red block", "objects": right_blk}).json()
    assert ep_r["outcome"] == "PUSHED", f"Right-edge PUSH failed: {ep_r['phase_timeline']}"
    end_rx = next(o["x"] for o in ep_r["steps"][-1]["objects"] if o["id"] == "blk-right")
    assert end_rx < 0.70, f"Expected leftward push from x=0.80, ended at x={end_rx}"

    # Verify predicate-accurate narrative: never claims "jaws open" when closed-jaw pushing
    for st in ep_r["steps"]:
        assert "-0.00" not in st["command"], f"Negative zero leaked into command: {st['command']}"
        if st["phase"] == "PUSH_SLIDE" and st["arm"]["gripper"] <= 0.52:
            assert "jaws open" not in st["explanation"].lower()


def test_episode_negatives_oov_and_same_color_distractor_hold():
    cases = [
        ("Pick up the green bowl", CLUTTER_OBJECTS),
        ("Pick up the purple triangle", CLUTTER_OBJECTS),
        ("xyzzy quux", CLUTTER_OBJECTS),
        (
            "Pick up the red bowl",
            [{"id": "cup-red", "color": "red", "shape": "cup", "x": 0.50, "y": 0.50, "scale": 0.145}],
        ),
    ]
    for prompt, objs in cases:
        r = client.post("/api/episode", json={"prompt": prompt, "objects": objs})
        assert r.status_code == 200, r.text
        ep = r.json()
        assert ep["outcome"] == "HELD", f"Expected HELD for {prompt!r}, got {ep['outcome']}"
        assert ep["steps"][0]["match_confidence"] < 0.45


def test_episode_closed_loop_nudge_recovery_vs_open_loop_miss():
    perturbation = [{"step": 4, "object_id": "cup-red", "x": 0.65, "y": 0.52}]
    closed = client.post(
        "/api/episode",
        json={
            "prompt": "Pick up the red cup",
            "objects": SINGLE_CUP,
            "perturbations": perturbation,
            "open_loop_frozen_vision": False,
        },
    ).json()
    open_loop = client.post(
        "/api/episode",
        json={
            "prompt": "Pick up the red cup",
            "objects": SINGLE_CUP,
            "perturbations": perturbation,
            "open_loop_frozen_vision": True,
        },
    ).json()
    assert closed["outcome"] == "PICKED", f"Closed-loop nudge failed: {closed['phase_timeline']}"
    assert closed["grasped_object_id"] == "cup-red"
    assert open_loop["outcome"] == "INCOMPLETE", f"Open-loop should miss nudged cup, got {open_loop['outcome']}"
    assert open_loop["grasped_object_id"] is None


def test_episode_step_neuron_and_causal_ablation_presets():
    base = client.post("/api/episode", json={"prompt": "Pick up the red cup", "objects": CLUTTER_OBJECTS}).json()
    ep_id = base["episode_id"]

    # Inspect exact math on fusion, hidden_1, phase_head, motor_head
    fus_detail = client.get(f"/api/episode/{ep_id}/step/0/neuron/fusion/24").json()
    assert fus_detail["layer"] == "fusion"
    assert fus_detail["intervened"] is False

    h1_detail = client.get(f"/api/episode/{ep_id}/step/0/neuron/hidden_1/0").json()
    assert h1_detail["step"] == 0
    assert h1_detail["activation_fn"] == "LeakyReLU"
    assert len(h1_detail["contributions"]) == FUSION_DIM
    total = sum(c["contribution"] for c in h1_detail["contributions"]) + h1_detail["bias"]
    assert abs(total - h1_detail["pre_activation"]) < 0.01

    motor_detail = client.get(f"/api/episode/{ep_id}/step/0/neuron/motor_head/0").json()
    assert motor_detail["activation_fn"] == "Tanh"
    grip_detail = client.get(f"/api/episode/{ep_id}/step/0/neuron/motor_head/3").json()
    assert grip_detail["activation_fn"] == "Sigmoid"

    # Verified Lab Preset #4: Tactile Blindness (fusion:24 = 0.0) grasps cup-red then stalls before lifting
    tactile_abl = client.post(
        "/api/episode",
        json={"prompt": "Pick up the red cup", "objects": CLUTTER_OBJECTS, "interventions": {"fusion:24": 0.0}},
    ).json()
    assert tactile_abl["outcome"] == "INCOMPLETE"
    assert tactile_abl["grasped_object_id"] == "cup-red"
    assert tactile_abl["max_lifted_height"] < 0.25
    # Verify predicate-accurate narrative on failed PICK never claims "Push impulse finished"
    for st in tactile_abl["steps"]:
        assert "Push impulse finished" not in st["explanation"]

    fus_abl_detail = client.get(f"/api/episode/{tactile_abl['episode_id']}/step/0/neuron/fusion/24").json()
    assert fus_abl_detail["intervened"] is True
    assert fus_abl_detail["activation"] == 0.0

    # Match Blindness (fusion:14 = 0.0) triggers immediate HOLD
    match_abl = client.post(
        "/api/episode",
        json={"prompt": "Pick up the red cup", "objects": CLUTTER_OBJECTS, "interventions": {"fusion:14": 0.0}},
    ).json()
    assert match_abl["outcome"] == "HELD"


def test_episode_store_true_lru_eviction():
    store = EpisodeStore(max_items=2)
    store.save(1, [{"step": 1}], {})
    store.save(2, [{"step": 2}], {})
    # Touch episode 1 so episode 2 becomes least recently used
    assert store.get(1) is not None
    store.save(3, [{"step": 3}], {})
    assert store.get(1) is not None
    assert store.get(2) is None
    assert store.get(3) is not None


def test_concurrent_episodes_are_thread_safe():
    prompts = ["Pick up the red cup", "Pick up the red block", "Push the blue block", "Pick up the green bowl"]

    def worker(i: int) -> tuple[int, str]:
        r = client.post("/api/episode", json={"prompt": prompts[i % len(prompts)], "objects": CLUTTER_OBJECTS})
        assert r.status_code == 200, r.text
        return r.status_code, r.json()["outcome"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(worker, range(12)))
    assert len(results) == 12
    assert all(code == 200 for code, _ in results)


def test_causal_per_token_cross_attention_has_nonzero_gradient_and_5797_params():
    model = SeqVLA()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    model.eval()
    assert sum(p.numel() for p in model.parameters()) == 5797

    objs = [
        SceneObject("red", "cup", 0.27, 0.50),
        SceneObject("red", "block", 0.73, 0.44),
        SceneObject("blue", "block", 0.52, 0.68),
    ]
    img = torch.from_numpy(render_tabletop_clean(objs)).unsqueeze(0)
    tids, _, _ = tokenize_prompt("Pick up the red cup")
    out = model(img, torch.tensor([tids]), torch.tensor([DEFAULT_ARM_STATE]))
    out["token_attn_maps"].retain_grad()
    (out["delta_xyz"].sum() + out["phase_logits"].sum()).backward()
    assert out["token_attn_maps"].grad is not None
    assert float(out["token_attn_maps"].grad.norm()) > 1.0


def test_web_bundle_is_in_sync_with_weights_and_labels():
    bundle_path = Path(__file__).resolve().parents[2] / "frontend" / "public" / "seqvla_bundle.json"
    assert bundle_path.exists(), f"Missing {bundle_path}; run `python -m app.export_web`"
    bundle = json.loads(bundle_path.read_text())
    assert bundle["param_count"] == 5797

    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    assert set(bundle["weights"].keys()) == set(state.keys())
    for k, tensor in state.items():
        b_arr = np.asarray(bundle["weights"][k], dtype=np.float32)
        t_arr = tensor.detach().cpu().numpy().astype(np.float32)
        assert b_arr.shape == t_arr.shape
        assert float(np.max(np.abs(b_arr - t_arr))) < 1e-6, f"Stale weight {k} in seqvla_bundle.json"

    labels = json.loads(LABELS_PATH.read_text())
    assert bundle["labels"] == labels
    # Raw proprioceptive sensors fusion[20..24] must have null correlation (never fake 1.0)
    assert all(c is None for c in labels["correlations"]["fusion"][20:25])
    # Zero dormant units in H1/H2
    assert not any("dormant" in lbl for lbl in labels["hidden_1"])
    assert not any("dormant" in lbl for lbl in labels["hidden_2"])
