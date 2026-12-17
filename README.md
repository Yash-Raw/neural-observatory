# Neural Observatory (`SeqVLA`)

A Mac-first live interactive microscope showing how a Vision-Language-Action (VLM/VLA) neural network perceives a cup on a desk through a camera, fires individual neurons step by step across an entire manipulation sequence, and makes closed-loop robotic arm decisions.

## Requirements
- macOS (Apple Silicon MPS accelerated, with automatic CPU fallback)
- Python 3.10–3.12
- Node.js 20+

## Quick Start

### 1. Backend (Terminal 1)
```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
Health check: http://127.0.0.1:8000/health

Optional re-training and functional neuron probing (`app/micro_vla_weights.pt` and `app/neuron_labels.json`):
```bash
python -m app.train
python -m app.probe
```

Tests:
```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

### 2. Frontend (Terminal 2)
```bash
cd frontend
npm install
npm run dev
```
Open http://127.0.0.1:5173.

### Option B: Static GitHub Pages Deploy (Zero Backend Required)
`SeqVLA` (5,797 parameters, exported to `frontend/public/seqvla_bundle.json`) also runs 1:1 directly in the browser via `frontend/src/engine/seqVlaBrowser.ts`.
- Pushing to `main` triggers `.github/workflows/deploy.yml` to build `frontend/dist` and publish to GitHub Pages (`https://yash-raw.github.io/neural-observatory/`).
- In GitHub repo **Settings → Pages → Build and deployment**, set **Source** to **GitHub Actions**.
- If you re-train weights (`python -m app.train`), refresh the browser bundle with:
```bash
cd backend && python -m app.export_web
```

## What You Can Learn & Test
- **Interactive VLM & VLA Field Guide (`Field Guide` tab)**:
  - **01 · How VLMs See & Read**: Visual patching, contrastive alignment (`CLIP`, `SigLIP`), interactive Prefix-MLP vs. Cross-Attention blueprint, and tabbed deep dive (InfoNCE vs. SigLIP loss math, SigLIP+DINOv2 geometry).
  - **02 · From VLM to VLA**: Embodied proprioception, interactive comparison of Discrete Tokens (`RT-2`, `OpenVLA`, `FAST`), Flow Matching (`Diffusion Policy`, `π₀`), and Action Chunking + RTC (`ACT`, `OpenVLA-OFT`, `RTC`), plus tabbed math & multimodal deep dive.
  - **03 · How VLAs Solve Robotics**: Interactive **Classical Stack vs. VLA Paradigm** explorer across 5 historical bottlenecks (brittle perception–pose–planning cascades, data scarcity, open-world planning, deformable/contact dexterity, and the imitation ceiling via `ECoT`, `π₀.₅`, and `π*₀.₆` RECAP RL).
  - **04 · Deployment & Limits**: Dual-System Fast & Slow control loops (`GR00T N1`, `Figure Helix`, `Gemini Robotics`, `SmolVLA`), verified 9-model spec table, latency overshoot math, and 4 honest unsolved limits.
  - **05 · Guided Lab Experiments & 06 · Papers Reading Room**: 1-click bridges into the Live 3D Lab + 31 verified primary paper citations with clickable arXiv links (full written synthesis in `docs/vlm-vla-research.md`).
- **Closed-Loop Sequential Procedure (`POST /api/episode` · `Live Lab` tab)**: Every single timestep (`NAVIGATE → DESCEND → GRASP → LIFT → DONE`, plus `PUSH_SLIDE` and `HOLD`) runs a real PyTorch forward pass on the updated camera frame, natural-language instruction, and robot arm proprioception (`arm_x, arm_y, arm_z, gripper, contact`) to emit continuous motor commands `(ΔX, ΔY, ΔZ, Gripper)` and phase decisions.
- **01 · 3D Physical Workspace & Perception (`Three.js` / `React Three Fiber` / `Drei`)**:
  - Articulated 3D robotic arm driven by real-time 3D inverse kinematics over a studio desk with ceramic cup, block, and lathe-turned bowl, casting physical directional shadows.
  - Three live 3D camera views: **3D Studio** (orbit/zoom), **Overhead Cam** (VLM perspective), and **Wrist POV** (real 3D eye-in-hand camera mounted beneath the gripper jaws looking straight down at the cup).
  - Click any object on the desk to reposition it and re-run the closed-loop VLM; toggle per-head and per-word spatial cross-attention (`Combined`, `Head 1`, `Head 2`, `"red"`, `"cup"`, `"pick"`) projected directly onto the 3D desk plane.
- **02 · VLM Attribution Circuit (`d3-shape` Bézier Blueprint)**:
  - Anthropic Circuits / Distill.pub-inspired drafting blueprint (`Input Tokens → Fusion & Arm State → Layer 1 (24) → Layer 2 (16) → Phase & Motor Heads`) with smooth cubic Bézier attribution curves encoding exact `wᵢ·xᵢ` contributions and backward causal path tracing.
- **03 · Sequence Recording & Telemetry Workbench (`Apache ECharts` + `react-resizable-panels`)**:
  - Resizable split-pane layout with a Canvas-accelerated **Sequence Neuron Waterfall Heatmap** (sorted by peak firing step with a synchronized playhead and 1-click causal knockout rail), **Motor & Altitude Telemetry** time-series chart, and inline **Vision Patches & Cross-Attention** specimens.
- **Specimen Inspector & Live Causal Neuron Ablation**:
  - Click any neuron to inspect its exact `z = Σ(wᵢ·xᵢ) + b → ReLU/Tanh/Sigmoid(z)` calculation at the active timestep, its temporal activation sparkline, and **Natural / Silence (0.0) / Boost (2.5)** causal intervention controls.

## Notes
`SeqVLA` is a compact PyTorch Vision-Language-Action model trained on synthetic closed-loop tabletop manipulation states (`backend/app/train.py`). All feature maps, cross-attention grids, neuron activations, causal traces, exact additive weight terms, and ablation rollouts come directly from real PyTorch weights and forward hooks.

This is a simulation-only interpretability tool and does not connect to or actuate physical robot hardware.
