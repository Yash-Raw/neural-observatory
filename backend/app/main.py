from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import threading
import time
from contextlib import asynccontextmanager
import numpy as np
from PIL import Image
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from .episode import (
    EpisodeStore,
    _nz,
    compute_neuron_detail,
    round_nested,
    run_closed_loop_episode,
    top_incoming_edges,
)
from .model import (
    ACTION_NAMES,
    DEFAULT_ARM_STATE,
    FUSION_DIM,
    H1_DIM,
    H2_DIM,
    IMAGE_SIZE,
    LABELS_PATH,
    MOTOR_NAMES,
    PHASE_NAMES,
    WEIGHTS_PATH,
    SeqVLA,
    build_command_sequence,
    tokenize_prompt,
)
from .observer import VLAObserver

INTERVENTION_KEY_RE = re.compile(r"^(fusion|hidden_1|hidden_2):([0-9]+)$")
LAYER_DIMS = {"fusion": FUSION_DIM, "hidden_1": H1_DIM, "hidden_2": H2_DIM}


def select_device() -> torch.device:
    requested = os.getenv("OBS_DEVICE", "auto").lower()
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if requested == "mps":
        if not mps_ok:
            raise RuntimeError("MPS was requested but is unavailable in this PyTorch environment.")
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("mps" if mps_ok else "cpu")


def load_model(device: torch.device) -> SeqVLA:
    if not WEIGHTS_PATH.exists():
        raise RuntimeError(f"Missing model weights at {WEIGHTS_PATH}. Run `python -m app.train`.")
    model = SeqVLA()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def load_neuron_labels() -> dict:
    if LABELS_PATH.exists():
        return json.loads(LABELS_PATH.read_text())
    return {
        "fusion": [f"Visual {i + 1}" for i in range(12)]
        + ["target x", "target y", "match conf"]
        + [f"lang intent {i + 1}" for i in range(5)]
        + ["arm x", "arm y", "arm z (height)", "gripper width", "contact sensor"],
        "hidden_1": [f"H1-{i + 1:02d}" for i in range(H1_DIM)],
        "hidden_2": [f"H2-{i + 1:02d}" for i in range(H2_DIM)],
        "categories": {
            "fusion": ["vision"] * 15 + ["lang"] * 5 + ["state"] * 5,
            "hidden_1": ["other"] * H1_DIM,
            "hidden_2": ["other"] * H2_DIM,
        },
        "correlations": {
            "fusion": [None] * FUSION_DIM,
            "hidden_1": [0.0] * H1_DIM,
            "hidden_2": [0.0] * H2_DIM,
        },
        "causal_effects": {
            "fusion": [None] * FUSION_DIM,
            "hidden_1": [None] * H1_DIM,
            "hidden_2": [None] * H2_DIM,
        },
    }


DEVICE = select_device()
MODEL = load_model(DEVICE)
OBSERVER = VLAObserver(MODEL)
NEURON_LABELS = load_neuron_labels()
EPISODE_STORE = EpisodeStore()
MODEL_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()
COUNTER = 0
EPISODE_COUNTER = 0
CACHED_INFERENCE_ID = 0
LAST_INFER_CACHE: dict = {}
LAST_INFER_INTERVENTIONS: dict[str, float] = {}


def _validate_interventions_dict(val: dict[str, float] | None) -> dict[str, float] | None:
    if val is None:
        return None
    cleaned: dict[str, float] = {}
    for k, v in val.items():
        m = INTERVENTION_KEY_RE.match(k)
        if not m:
            raise ValueError(
                f"Invalid intervention key '{k}'. Expected '<layer>:<index>' where layer is fusion|hidden_1|hidden_2."
            )
        layer, idx_str = m.group(1), m.group(2)
        idx = int(idx_str)
        if idx < 0 or idx >= LAYER_DIMS[layer]:
            raise ValueError(f"Intervention index {idx} out of bounds for {layer} (0..{LAYER_DIMS[layer] - 1}).")
        fv = float(v)
        if not math.isfinite(fv) or abs(fv) > 25.0:
            raise ValueError(f"Intervention value for '{k}' must be finite and within [-25, 25].")
        cleaned[k] = fv
    return cleaned


class InferRequest(BaseModel):
    prompt: str = Field(default="Pick up the red cup", min_length=1, max_length=160)
    image_data_url: str = Field(min_length=20)
    arm_state: list[float] | None = None
    interventions: dict[str, float] | None = None

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Prompt cannot be empty or whitespace-only.")
        return s

    @field_validator("interventions")
    @classmethod
    def check_interventions(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        return _validate_interventions_dict(v)


class SceneObjectPayload(BaseModel):
    id: str = Field(default="obj-0")
    color: str = Field(pattern="^(red|blue|green|yellow)$")
    shape: str = Field(pattern="^(cup|block|bowl)$")
    x: float = Field(ge=0.05, le=0.95)
    y: float = Field(ge=0.12, le=0.92)
    scale: float = Field(default=0.145, ge=0.08, le=0.22)


class PerturbationPayload(BaseModel):
    step: int = Field(ge=0, le=23)
    object_id: str = Field(min_length=1, max_length=64)
    x: float = Field(ge=0.08, le=0.92)
    y: float = Field(ge=0.16, le=0.88)


class EpisodeRequest(BaseModel):
    prompt: str = Field(default="Pick up the red cup", min_length=1, max_length=160)
    objects: list[SceneObjectPayload] = Field(min_length=1, max_length=6)
    interventions: dict[str, float] | None = None
    start_arm: list[float] | None = None
    max_steps: int = Field(default=18, ge=4, le=24)
    perturbations: list[PerturbationPayload] | None = None
    open_loop_frozen_vision: bool = False

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Prompt cannot be empty or whitespace-only.")
        return s

    @field_validator("interventions")
    @classmethod
    def check_interventions(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        return _validate_interventions_dict(v)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    OBSERVER.close()


app = FastAPI(title="Neural Observatory VLM API", version="2.0.0", lifespan=lifespan)
_cors_env = os.getenv("OBS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
_cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def decode_image_tensor(image_data_url: str) -> torch.Tensor:
    raw = image_data_url.split(",", 1)[1] if "," in image_data_url else image_data_url
    try:
        img_bytes = base64.b64decode(raw)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc
    pil_img = pil_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def build_summary(
    action_name: str,
    display_words: list[str],
    ax: float,
    ay: float,
    h1: torch.Tensor,
    match_conf: float,
) -> str:
    active_count = int((h1 > 1e-4).sum().item())
    total_count = int(h1.numel())
    target_phrase = " ".join(display_words[:4])
    side = "left" if ax < 0.42 else "right" if ax > 0.58 else "center"
    if action_name == "HOLD" and match_conf < 0.45:
        return f'Target "{target_phrase}" not found on table · {active_count}/{total_count} neurons fired → HOLD'
    if action_name == "HOLD":
        return f"Holding position · {active_count}/{total_count} neurons fired → HOLD"
    return f'Found "{target_phrase}" on {side} ({ax:.2f}, {ay:.2f}) · {active_count}/{total_count} neurons fired → {action_name}'


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "device": str(DEVICE),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "model": "SeqVLA",
        "phases": PHASE_NAMES,
        "motors": MOTOR_NAMES,
    }


@app.post("/api/episode")
def run_episode(request: EpisodeRequest) -> dict:
    global EPISODE_COUNTER
    with STATE_LOCK:
        EPISODE_COUNTER += 1
        episode_id = EPISODE_COUNTER

    payload, step_caches = run_closed_loop_episode(
        model=MODEL,
        observer=None,
        device=DEVICE,
        neuron_labels=NEURON_LABELS,
        episode_id=episode_id,
        prompt=request.prompt,
        objects_raw=[o.model_dump() for o in request.objects],
        interventions=request.interventions or {},
        start_arm=request.start_arm,
        max_steps=request.max_steps,
        perturbations=[p.model_dump() for p in request.perturbations] if request.perturbations else None,
        open_loop_frozen_vision=request.open_loop_frozen_vision,
        model_lock=MODEL_LOCK,
    )
    EPISODE_STORE.save(episode_id, step_caches, request.interventions or {})
    return payload


@app.get("/api/episode/{episode_id}/step/{step_idx}/neuron/{layer}/{index}")
def inspect_episode_neuron(episode_id: int, step_idx: int, layer: str, index: int) -> dict:
    entry = EPISODE_STORE.get(episode_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Episode {episode_id} not in cache. Re-run episode.")
    step_caches = entry["step_caches"]
    if step_idx < 0 or step_idx >= len(step_caches):
        raise HTTPException(status_code=400, detail=f"Step {step_idx} out of range 0..{len(step_caches) - 1}")

    try:
        detail = compute_neuron_detail(
            model=MODEL,
            inputs_cache=step_caches[step_idx],
            neuron_labels=NEURON_LABELS,
            layer=layer,
            index=index,
            ref_id=episode_id,
            interventions=entry["interventions"],
        )
        detail["step"] = step_idx
        return detail
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/infer")
def infer(request: InferRequest) -> dict:
    global COUNTER, CACHED_INFERENCE_ID, LAST_INFER_CACHE, LAST_INFER_INTERVENTIONS

    image_tensor = decode_image_tensor(request.image_data_url).to(DEVICE)
    token_ids, display_words, canonical_words = tokenize_prompt(request.prompt)
    token_tensor = torch.tensor([token_ids], dtype=torch.long, device=DEVICE)

    arm_vals = request.arm_state if request.arm_state and len(request.arm_state) == 5 else DEFAULT_ARM_STATE
    arm_tensor = torch.tensor([arm_vals], dtype=torch.float32, device=DEVICE)
    interventions = request.interventions or {}

    start = time.perf_counter()
    with MODEL_LOCK:
        with torch.inference_mode():
            outputs = MODEL(image_tensor, token_tensor, arm_tensor, interventions=interventions)
            probs = torch.softmax(outputs["action_logits"], dim=-1)
            phase_probs = torch.softmax(outputs["phase_logits"], dim=-1)
            if any(k.startswith("fusion:") for k in interventions):
                out_raw = MODEL(image_tensor, token_tensor, arm_tensor, interventions=None)
                fusion_raw_vec = out_raw["fusion"].detach().float().cpu().squeeze(0)
            else:
                fusion_raw_vec = outputs["fusion"].detach().float().cpu().squeeze(0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    fusion_vec = outputs["fusion"].detach().float().cpu().squeeze(0)
    h1 = outputs["h1"].detach().float().cpu().squeeze(0)
    h2 = outputs["h2"].detach().float().cpu().squeeze(0)
    v1 = outputs["vision_1"].detach().float().cpu().squeeze(0)
    tok_lang_contrib = outputs["tok_lang_contrib"].detach().float().cpu().squeeze(0)

    local_cache = {
        "fusion_raw": fusion_raw_vec.clone(),
        "hidden_1": fusion_vec.clone(),
        "hidden_2": h1.clone(),
        "phase_head": h2.clone(),
        "motor_head": h2.clone(),
        "action_head": h2.clone(),
        "tok_lang_contrib": tok_lang_contrib.clone(),
        "tok_words": list(display_words),
    }

    with STATE_LOCK:
        COUNTER += 1
        inf_id = COUNTER
        CACHED_INFERENCE_ID = inf_id
        LAST_INFER_CACHE = local_cache
        LAST_INFER_INTERVENTIONS = dict(interventions)

    probs_list = [round(float(v), 4) for v in probs.detach().cpu().flatten().tolist()]
    logits_list = [round(_nz(float(v)), 4) for v in outputs["action_logits"].detach().cpu().flatten().tolist()]
    pred_idx = int(probs.argmax(dim=-1).item())
    action_name = ACTION_NAMES[pred_idx]

    phase_idx = int(phase_probs.argmax(dim=-1).item())
    pose_vals = outputs["pose"].detach().cpu().flatten().tolist()
    px, py, pz = [round(float(v), 4) for v in pose_vals]
    gripper_val = round(float(outputs["gripper"].detach().cpu().item()), 4)
    dx, dy, dz = [round(_nz(float(v)), 4) for v in outputs["delta_xyz"].detach().cpu().flatten().tolist()]
    ax, ay = [round(float(v), 4) for v in outputs["attended_xy"].detach().cpu().flatten().tolist()]
    match_conf = round(float(outputs["match_confidence"].detach().cpu().item()), 4)

    tok_weights = outputs["token_weights"].detach().cpu().flatten().tolist()
    tok_attn = outputs["token_attn_maps"].detach().cpu().squeeze(0)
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

    return {
        "inference_id": inf_id,
        "device": str(DEVICE),
        "elapsed_ms": round(elapsed_ms, 3),
        "prompt": request.prompt,
        "tokens": tokens_info,
        "attention_map": round_nested(outputs["attn_map"].squeeze(0), 4),
        "head_attention_maps": round_nested(outputs["head_attn_maps"].squeeze(0), 4),
        "attended_xy": [ax, ay],
        "match_confidence": match_conf,
        "vision_maps": round_nested(v1, 3),
        "fusion": [
            {"label": NEURON_LABELS["fusion"][i], "value": round(_nz(float(fusion_vec[i].item())), 4)}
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
        "neuron_labels": {
            "fusion": NEURON_LABELS["fusion"],
            "hidden_1": NEURON_LABELS["hidden_1"],
            "hidden_2": NEURON_LABELS["hidden_2"],
        },
        "edges": {
            "h1": top_incoming_edges(MODEL.policy_hidden_1, fusion_vec, k=4),
            "h2": top_incoming_edges(MODEL.policy_hidden_2, h1, k=4),
            "phase": top_incoming_edges(MODEL.phase_head, h2, k=4),
            "motor": top_incoming_edges(MODEL.motor_head, h2, k=4),
        },
        "action": {
            "name": action_name,
            "phase": PHASE_NAMES[phase_idx],
            "predicted_class": pred_idx,
            "labels": ACTION_NAMES,
            "probabilities": probs_list,
            "logits": logits_list,
            "pose": {"x": px, "y": py, "z": pz},
            "delta": {"dx": dx, "dy": dy, "dz": dz},
            "gripper": gripper_val,
            "commands": build_command_sequence(action_name, px, py, pz, gripper_val),
            "summary": build_summary(action_name, display_words, ax, ay, h1, match_conf),
        },
    }


@app.get("/api/neuron/{layer}/{index}")
def inspect_neuron(layer: str, index: int) -> dict:
    """Returns exact PyTorch weights, inputs, and additive terms for a specific neuron from the last /api/infer."""
    with STATE_LOCK:
        cache = dict(LAST_INFER_CACHE)
        inf_id = CACHED_INFERENCE_ID
        interventions = dict(LAST_INFER_INTERVENTIONS)

    if not cache:
        raise HTTPException(status_code=409, detail="No /api/infer run cached yet. Call POST /api/infer first.")

    try:
        return compute_neuron_detail(
            model=MODEL,
            inputs_cache=cache,
            neuron_labels=NEURON_LABELS,
            layer=layer,
            index=index,
            ref_id=inf_id,
            interventions=interventions,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
