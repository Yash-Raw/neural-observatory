from __future__ import annotations

import json
from pathlib import Path
import torch

from .model import LABELS_PATH, WEIGHTS_PATH, SeqVLA


def export_web_bundle(out_path: Path | None = None) -> Path:
    """Exports trained SeqVLA weights and neuron labels to a compact JSON bundle for browser inference."""
    if out_path is None:
        out_path = Path(__file__).resolve().parents[2] / "frontend" / "public" / "seqvla_bundle.json"

    model = SeqVLA()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    model.eval()

    state = model.state_dict()
    weights = {
        k: t.detach().cpu().numpy().round(7).tolist()
        for k, t in state.items()
    }

    labels = json.loads(LABELS_PATH.read_text()) if LABELS_PATH.exists() else {}

    bundle = {
        "format": "seqvla-web-v1",
        "param_count": sum(p.numel() for p in model.parameters()),
        "weights": weights,
        "labels": labels,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, separators=(",", ":")))
    return out_path


if __name__ == "__main__":
    dest = export_web_bundle()
    size_kb = dest.stat().st_size / 1024.0
    print(f"Exported SeqVLA web bundle to {dest} ({size_kb:.1f} KB)")
