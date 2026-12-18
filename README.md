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
  - **01 · How VLMs See & Read**: Live in-browser `SeqVLA` cross-attention sandbox (genuine causal per-token Color ∩ Shape attention), interactive Prefix Projection (Linear/MLP) vs. Cross-Attention blueprint, and tabbed deep dive (InfoNCE vs. SigLIP loss math, SigLIP+DINOv2 geometry).
  - **02 · From VLM to VLA**: Embodied proprioception, interactive Flow Matching (real 2D bimodal Euler ODE) & exact Action Chunking / RTC trade-off simulator, plus tabbed math & multimodal deep dive.
  - **03 · How VLAs Solve Robotics**: Live in-browser **Step-4 Cup Nudge** perturbation recovery (`SeqVLA` closed-loop vs. frozen-vision open-loop ghost) + interactive **Classical Stack vs. VLA Paradigm** explorer across 5 historical bottlenecks.
  - **04 · Deployment & Limits**: Dual-System Fast & Slow control loops (`GR00T N1`, `Figure Helix`, `Gemini Robotics`, `SmolVLA`), verified 10-model spec table (with separate rows for `π₀ / π₀.₅` and closed-weight `π*₀.₆`), latency overshoot & S2 replanning simulator, and 4 honest unsolved limits.
  - **05 · Guided Lab Experiments & 06 · Papers Reading Room**: 1-click bridges into the Live 3D Lab + 33 verified primary sources (32 arXiv papers including CoRL 2025 VLA mechanistic interpretability `arXiv:2509.00328` + Figure AI's Helix technical report, full synthesis in `docs/vlm-vla-research.md`).
- **Closed-Loop Sequential Procedure (`POST /api/episode` · `Live Lab` tab)**: Every single timestep (`NAVIGATE → DESCEND → GRASP → LIFT → DONE`, plus `PUSH_SLIDE` and `HOLD`) runs a real `SeqVLA` forward pass (PyTorch locally or TypeScript 1:1 in the browser) on the rendered `32×32` 2D tabletop camera frame, natural-language instruction, and robot arm proprioception (`arm_x, arm_y, arm_z, gripper, contact`) to emit continuous motor commands `(ΔX, ΔY, ΔZ, Gripper)` under pure continuous-jaw kinematics.
- **01 · 3D Physical Replay & Model-Eye Perception (`Three.js` / `React Three Fiber` / `Drei`)**:
  - Articulated 3D robotic arm driven by real-time 3-DOF position inverse kinematics over a studio desk with ceramic cup, block, and lathe-turned bowl, casting physical directional shadows.
  - Explicit **Model-Eye `32×32` Truth Inset** showing the exact 2D RGB pixels entering `SeqVLA` alongside a live `Frame Δ` badge (`STATIC` vs. `PIXELS SHIFTED`), clearly distinguishing the **3D Replay** viewports (**3D Replay**, **Top-Down Replay**, **Gripper Replay**) from the actual model input.
  - Click any object on the desk to reposition it and re-run the closed-loop policy; toggle per-head (`Head 1 · Color`, `Head 2 · Shape`), per-word (`"red"`, `"cup"`, `"block"`), and `Combined (PoE)` spatial cross-attention projected accurately onto the 3D desk plane with Linear / Contrast (γ) control.
- **02 · VLM Attribution Circuit (`d3-shape` Bézier Blueprint)**:
  - Anthropic Circuits / Distill.pub-inspired drafting blueprint (`Input Tokens → Fusion & Arm State → Layer 1 (24) → Layer 2 (16) → Phase & Motor Heads`) with exact word-to-language-fusion and `wᵢ·xᵢ` linear attribution curves, sign-propagated backward tracing, suppressed inactive/clamped incoming edges, and unified color grammar.
- **03 · Sequence Recording, Telemetry & Live Causal Atlas (`Apache ECharts` + `react-resizable-panels`)**:
  - Resizable split-pane layout with a Canvas-accelerated **Sequence Neuron Waterfall Heatmap** (with numeric colorbar and fixed Causal Knockout Rail), dual-track **Oscilloscope State & Motor Telemetry** (with dashed natural baseline overlay during ablations), **Live Causal Atlas** (`|r|` vs. measured `Δlift` sweep), and **Vision Patches & Model-Eye** specimens.
- **Specimen Inspector & Live Causal Ablation (`fusion`, `hidden_1`, `hidden_2`)**:
  - Click any fusion channel or policy neuron to inspect its exact `z = Σ(wᵢ·xᵢ) + b → LeakyReLU/Tanh/Sigmoid(z)` calculation, signed correlation `r`, measured causal impact, and **Natural / Silence (0.0) / Boost (2.5)** causal intervention controls.

## Notes
`SeqVLA` is a compact PyTorch Vision-Language-Action model trained on synthetic closed-loop tabletop manipulation states (`backend/app/train.py`). All feature maps, cross-attention grids, neuron activations, causal traces, exact additive weight terms, and ablation rollouts come directly from real PyTorch weights and forward hooks.

This is a simulation-only interpretability tool and does not connect to or actuate physical robot hardware.
