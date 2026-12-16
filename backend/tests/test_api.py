import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.model import ACTION_NAMES, FUSION_DIM, H1_DIM, H2_DIM, PHASE_NAMES, tokenize_prompt
from app.scene import SceneObject, render_tabletop_data_url

client = TestClient(app)

CUP_VS_BLOCK_URL = render_tabletop_data_url(
    [
        SceneObject("red", "cup", 0.27, 0.56),
        SceneObject("red", "block", 0.72, 0.45),
        SceneObject("blue", "block", 0.50, 0.72),
    ]
)

CLUTTER_OBJECTS = [
    {"id": "cup-red", "color": "red", "shape": "cup", "x": 0.27, "y": 0.52, "scale": 0.145},
    {"id": "blk-red", "color": "red", "shape": "block", "x": 0.73, "y": 0.44, "scale": 0.145},
    {"id": "blk-blue", "color": "blue", "shape": "block", "x": 0.52, "y": 0.68, "scale": 0.140},
]


def infer(prompt: str, image_data_url: str = CUP_VS_BLOCK_URL):
    r = client.post("/api/infer", json={"prompt": prompt, "image_data_url": image_data_url})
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


def test_neuron_endpoint():
    e = infer("Pick up the red cup")
    n = client.get("/api/neuron/hidden_1/0").json()
    assert n["inference_id"] == e["inference_id"]
    assert len(n["contributions"]) == FUSION_DIM
    total = sum(c["contribution"] for c in n["contributions"]) + n["bias"]
    assert abs(total - n["pre_activation"]) < 0.01
    assert client.get("/api/neuron/hidden_1/99").status_code == 400
    assert client.get("/api/neuron/nope/0").status_code == 404


def test_episode_pick_red_cup_full_sequence():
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
    # Per-token attention maps exist for each non-stopword token
    assert len(ep["steps"][0]["tokens"][0]["attention_map"]) == 8


def test_episode_shape_only_prompt():
    single = [{"id": "cup-1", "color": "red", "shape": "cup", "x": 0.66, "y": 0.46, "scale": 0.145}]
    r = client.post("/api/episode", json={"prompt": "Pick up the cup on the table", "objects": single})
    assert r.status_code == 200, r.text
    ep = r.json()
    assert ep["outcome"] == "PICKED", f"timeline={ep['phase_timeline']}"


def test_episode_push_block():
    r = client.post("/api/episode", json={"prompt": "Push the blue block", "objects": CLUTTER_OBJECTS})
    assert r.status_code == 200, r.text
    ep = r.json()
    assert ep["outcome"] == "PUSHED", f"timeline={ep['phase_timeline']}"
    start_x = next(o["x"] for o in ep["steps"][0]["objects"] if o["id"] == "blk-blue")
    end_x = next(o["x"] for o in ep["steps"][-1]["objects"] if o["id"] == "blk-blue")
    assert abs(end_x - start_x) >= 0.12


def test_episode_missing_target_holds():
    r = client.post("/api/episode", json={"prompt": "Pick up the green bowl", "objects": CLUTTER_OBJECTS})
    assert r.status_code == 200, r.text
    ep = r.json()
    assert ep["outcome"] == "HELD"
    assert ep["steps"][0]["match_confidence"] < 0.50


def test_episode_step_neuron_and_causal_ablation():
    base = client.post("/api/episode", json={"prompt": "Pick up the red cup", "objects": CLUTTER_OBJECTS}).json()
    ep_id = base["episode_id"]

    # Inspect exact math on hidden_1, phase_head, motor_head at step 0
    h1_detail = client.get(f"/api/episode/{ep_id}/step/0/neuron/hidden_1/0").json()
    assert h1_detail["step"] == 0
    assert len(h1_detail["contributions"]) == FUSION_DIM
    total = sum(c["contribution"] for c in h1_detail["contributions"]) + h1_detail["bias"]
    assert abs(total - h1_detail["pre_activation"]) < 0.01

    motor_detail = client.get(f"/api/episode/{ep_id}/step/0/neuron/motor_head/0").json()
    assert motor_detail["activation_fn"] == "Tanh"
    grip_detail = client.get(f"/api/episode/{ep_id}/step/0/neuron/motor_head/3").json()
    assert grip_detail["activation_fn"] == "Sigmoid"

    # Find top active H1 neurons at step 0 and silence them
    step0_h1 = base["steps"][0]["activations"]["hidden_1"]
    top_idx = max(range(H1_DIM), key=lambda idx: step0_h1[idx])
    ablated = client.post(
        "/api/episode",
        json={
            "prompt": "Pick up the red cup",
            "objects": CLUTTER_OBJECTS,
            "interventions": {f"hidden_1:{top_idx}": 0.0},
        },
    ).json()
    assert ablated["steps"][0]["activations"]["hidden_1"][top_idx] == 0.0
    abl_detail = client.get(f"/api/episode/{ablated['episode_id']}/step/0/neuron/hidden_1/{top_idx}").json()
    assert abl_detail["intervened"] is True
    assert abl_detail["activation"] == 0.0
