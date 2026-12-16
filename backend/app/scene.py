from __future__ import annotations

import base64
import io
import random
from dataclasses import dataclass
import numpy as np
from PIL import Image

IMAGE_SIZE = 32

COLOR_RGB = {
    "red": np.array([0.88, 0.17, 0.19], dtype=np.float32),
    "blue": np.array([0.18, 0.44, 0.90], dtype=np.float32),
    "green": np.array([0.16, 0.72, 0.38], dtype=np.float32),
    "yellow": np.array([0.92, 0.76, 0.16], dtype=np.float32),
}

TABLE_STYLES = [
    (np.array([0.52, 0.37, 0.25], dtype=np.float32), np.array([0.36, 0.24, 0.16], dtype=np.float32)),
    (np.array([0.14, 0.17, 0.23], dtype=np.float32), np.array([0.09, 0.11, 0.15], dtype=np.float32)),
    (np.array([0.78, 0.76, 0.72], dtype=np.float32), np.array([0.64, 0.62, 0.58], dtype=np.float32)),
    (np.array([0.31, 0.35, 0.39], dtype=np.float32), np.array([0.22, 0.25, 0.29], dtype=np.float32)),
]


@dataclass
class SceneObject:
    color: str
    shape: str
    x: float
    y: float
    scale: float = 0.145
    id: str = ""
    z_lift: float = 0.0


def render_tabletop(
    objects: list[SceneObject],
    rng: random.Random,
    np_rng: np.random.Generator,
    style_idx: int | None = None,
    noise_std: float = 0.018,
) -> np.ndarray:
    """Renders a 32x32 RGB tabletop image (CHW float32) with shaded objects, elevation lift, and shadows."""
    h = w = IMAGE_SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny = (yy + 0.5) / h

    base_top, base_bot = TABLE_STYLES[style_idx] if style_idx is not None else rng.choice(TABLE_STYLES)
    wall_cut = 0.14 if style_idx is not None else rng.uniform(0.10, 0.20)
    grad = np.clip((ny - wall_cut) / max(1e-4, 1.0 - wall_cut), 0.0, 1.0)[..., None]
    img = (1.0 - grad) * base_bot * 0.75 + grad * (base_top * 0.85 + base_bot * 0.15)
    wall_mask = (ny < wall_cut)[..., None]
    img = np.where(wall_mask, base_bot * 0.52, img)
    if noise_std > 0:
        img += np_rng.normal(0.0, noise_std, size=(h, w, 1)).astype(np.float32)

    # Render grounded objects first, then lifted objects on top
    for obj in sorted(objects, key=lambda o: (o.z_lift > 0.01, o.y)):
        rgb = COLOR_RGB[obj.color].copy()
        if noise_std > 0:
            rgb = np.clip(rgb + np_rng.uniform(-0.07, 0.07, size=3).astype(np.float32), 0.05, 0.98)

        lift = float(max(0.0, min(0.8, obj.z_lift)))
        cx = obj.x * w
        cy_base = obj.y * h
        r_base = obj.scale * w

        # Shadow stays on desk surface and softens as object lifts
        sh_x = cx + 1.0 + lift * 2.5
        sh_y = cy_base + r_base * 0.65 + lift * 1.4
        sh_spread = 1.0 + lift * 0.35
        shadow_dist = ((xx - sh_x) / (r_base * 1.15 * sh_spread)) ** 2 + (
            (yy - sh_y) / (r_base * 0.45 * sh_spread)
        ) ** 2
        shadow = np.exp(-shadow_dist * 2.2)[..., None] * (0.35 * max(0.35, 1.0 - lift * 0.7))
        img *= 1.0 - shadow

        # Lifted object shifts subtly upward & closer to overhead camera
        cy = cy_base - lift * 3.8
        r = r_base * (1.0 + lift * 0.14)

        if obj.shape == "cup":
            in_body = (np.abs(xx - cx) <= r * 0.72) & (yy >= cy - r * 0.65) & (yy <= cy + r * 0.82)
            bot_ell = ((xx - cx) / (r * 0.72)) ** 2 + ((yy - (cy + r * 0.68)) / (r * 0.32)) ** 2 <= 1.0
            body_mask = in_body | bot_ell
            shade_x = np.clip(1.05 - 0.35 * ((xx - cx) / max(1.0, r * 0.72)), 0.62, 1.18)[..., None]
            img = np.where(body_mask[..., None], rgb * shade_x, img)

            side = 1.0 if obj.x < 0.78 else -1.0
            hx = cx + side * r * 0.78
            handle_r = ((xx - hx) / (r * 0.38)) ** 2 + ((yy - (cy + r * 0.05)) / (r * 0.45)) ** 2
            handle_mask = (handle_r <= 1.0) & (handle_r >= 0.32) & (~body_mask)
            img = np.where(handle_mask[..., None], rgb * 0.88, img)

            rim_outer = ((xx - cx) / (r * 0.72)) ** 2 + ((yy - (cy - r * 0.65)) / (r * 0.30)) ** 2 <= 1.0
            rim_inner = ((xx - cx) / (r * 0.50)) ** 2 + ((yy - (cy - r * 0.65)) / (r * 0.19)) ** 2 <= 1.0
            img = np.where(rim_outer[..., None], np.clip(rgb * 1.18, 0.0, 1.0), img)
            img = np.where(rim_inner[..., None], rgb * 0.32, img)

        elif obj.shape == "block":
            half = r * 0.85
            face_mask = (np.abs(xx - cx) <= half) & (yy >= cy - half * 0.45) & (yy <= cy + half * 0.95)
            top_mask = (
                (yy >= cy - half * 0.95)
                & (yy < cy - half * 0.45)
                & (np.abs(xx - cx + (yy - (cy - half * 0.45)) * 0.25) <= half)
            )
            side_grad = np.where(xx > cx + half * 0.35, 0.76, 1.0)[..., None]
            img = np.where(face_mask[..., None], rgb * side_grad, img)
            img = np.where(top_mask[..., None], np.clip(rgb * 1.22, 0.0, 1.0), img)

        else:  # bowl
            outer = ((xx - cx) / (r * 1.15)) ** 2 + ((yy - (cy + r * 0.05)) / (r * 0.62)) ** 2 <= 1.0
            upper_cut = yy >= cy - r * 0.32
            bowl_body = outer & upper_cut
            rim = ((xx - cx) / (r * 1.15)) ** 2 + ((yy - (cy - r * 0.28)) / (r * 0.32)) ** 2 <= 1.0
            cavity = ((xx - cx) / (r * 0.85)) ** 2 + ((yy - (cy - r * 0.26)) / (r * 0.22)) ** 2 <= 1.0
            img = np.where(bowl_body[..., None], rgb * 0.90, img)
            img = np.where(rim[..., None], np.clip(rgb * 1.15, 0.0, 1.0), img)
            img = np.where(cavity[..., None], rgb * 0.38, img)

    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    return img.transpose(2, 0, 1)


def render_tabletop_clean(objects: list[SceneObject], style_idx: int = 0) -> np.ndarray:
    """Deterministic noise-free tabletop frame used during live closed-loop rollouts."""
    return render_tabletop(
        objects,
        rng=random.Random(0),
        np_rng=np.random.default_rng(0),
        style_idx=style_idx,
        noise_std=0.0,
    )


def render_tabletop_data_url(objects: list[SceneObject], seed: int = 7) -> str:
    """Renders tabletop objects to a PNG data URL (shared helper for tests)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    chw = render_tabletop(objects, rng, np_rng, style_idx=0)
    hwc = (np.clip(chw.transpose(1, 2, 0), 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(hwc).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
