from __future__ import annotations

import math
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .model import (
    ACTION_NAMES,
    COLOR_NAMES,
    GRID_SIZE,
    IMAGE_SIZE,
    PHASE_NAMES,
    SHAPE_NAMES,
    WEIGHTS_PATH,
    SeqVLA,
    tokenize_prompt,
)
from .scene import SceneObject, render_tabletop

ACTION_TEMPLATES_FULL = {
    "PICK": [
        "pick {color} {shape}",
        "pick up the {color} {shape}",
        "grab the {color} {shape}",
        "lift {color} {shape}",
    ],
    "PUSH": [
        "push the {color} {shape}",
        "slide {color} {shape}",
        "move the {color} {shape}",
    ],
    "HOLD": ["hold position", "wait", "stop and wait"],
}

ACTION_TEMPLATES_SHAPE_ONLY = {
    "PICK": ["pick up the {shape}", "grab the {shape}", "pick {shape}"],
    "PUSH": ["push the {shape}", "slide the {shape}"],
}

GRIPPER_BY_SHAPE = {"cup": 0.22, "block": 0.36, "bowl": 0.54}
GRASP_Z_BY_SHAPE = {"cup": 0.22, "block": 0.20, "bowl": 0.24}


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def generate_dataset(num_samples: int = 18000, seed: int = 7) -> tuple[torch.Tensor, ...]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    images = np.zeros((num_samples, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    tokens = np.zeros((num_samples, 8), dtype=np.int64)
    arm_states = np.zeros((num_samples, 5), dtype=np.float32)
    action_labels = np.zeros((num_samples,), dtype=np.int64)
    phase_labels = np.zeros((num_samples,), dtype=np.int64)
    delta_targets = np.zeros((num_samples, 3), dtype=np.float32)
    pose_targets = np.zeros((num_samples, 3), dtype=np.float32)
    vis_xy_targets = np.zeros((num_samples, 2), dtype=np.float32)
    gripper_targets = np.zeros((num_samples, 1), dtype=np.float32)
    present_masks = np.zeros((num_samples,), dtype=np.float32)

    for i in range(num_samples):
        n_objs = rng.choices([1, 2, 3], weights=[0.24, 0.46, 0.30])[0]
        placed: list[SceneObject] = []
        used_pairs: set[tuple[str, str]] = set()
        hard_mode = rng.random()

        for idx_obj in range(n_objs):
            for _attempt in range(30):
                if idx_obj == 1 and placed and hard_mode < 0.35:
                    color = placed[0].color
                    shape = rng.choice([s for s in SHAPE_NAMES if s != placed[0].shape])
                elif idx_obj == 1 and placed and hard_mode < 0.65:
                    shape = placed[0].shape
                    color = rng.choice([c for c in COLOR_NAMES if c != placed[0].color])
                else:
                    color = rng.choice(COLOR_NAMES)
                    shape = rng.choice(SHAPE_NAMES)
                if (color, shape) in used_pairs:
                    continue
                x = rng.uniform(0.18, 0.82)
                y = rng.uniform(0.28, 0.78)
                scale = rng.uniform(0.130, 0.160)
                if all(math.hypot(x - o.x, y - o.y) >= 0.26 for o in placed):
                    used_pairs.add((color, shape))
                    placed.append(SceneObject(color=color, shape=shape, x=x, y=y, scale=scale))
                    break

        if not placed:
            placed.append(SceneObject("red", "cup", 0.5, 0.55, 0.145))

        mode_roll = rng.random()
        if mode_roll < 0.06:
            action_name = "HOLD"
            prompt = rng.choice(ACTION_TEMPLATES_FULL["HOLD"])
            target = placed[0]
            present = 0.0
        elif mode_roll < 0.13:
            missing_choices = [(c, s) for c in COLOR_NAMES for s in SHAPE_NAMES if (c, s) not in used_pairs]
            if missing_choices:
                mc, ms = rng.choice(missing_choices)
                action_name = "HOLD"
                prompt = rng.choice(ACTION_TEMPLATES_FULL["PICK"]).format(color=mc, shape=ms)
                target = placed[0]
                present = 0.0
            else:
                target = rng.choice(placed)
                action_name = rng.choices(["PICK", "PUSH"], weights=[0.74, 0.26])[0]
                prompt = rng.choice(ACTION_TEMPLATES_FULL[action_name]).format(color=target.color, shape=target.shape)
                present = 1.0
        else:
            target = rng.choice(placed)
            action_name = rng.choices(["PICK", "PUSH"], weights=[0.74, 0.26])[0]
            same_shape_count = sum(1 for o in placed if o.shape == target.shape)
            if same_shape_count == 1 and rng.random() < 0.24:
                prompt = rng.choice(ACTION_TEMPLATES_SHAPE_ONLY[action_name]).format(shape=target.shape)
            else:
                prompt = rng.choice(ACTION_TEMPLATES_FULL[action_name]).format(color=target.color, shape=target.shape)
            present = 1.0

        # Sample closed-loop arm state and compute expert phase + motor delta
        if present < 0.5:
            ax = rng.uniform(0.18, 0.82)
            ay = rng.uniform(0.24, 0.88)
            az = rng.uniform(0.25, 0.85)
            ag = rng.uniform(0.30, 0.92)
            ac = 0.0
            phase_name = "HOLD"
            dx, dy, dz = 0.0, 0.0, 0.0
            tg = 0.90
            tz = 0.78
        elif action_name == "PICK":
            grasp_z = GRASP_Z_BY_SHAPE[target.shape]
            target_grip = GRIPPER_BY_SHAPE[target.shape]
            stage = rng.choices(["NAVIGATE", "DESCEND", "GRASP", "LIFT", "DONE"], weights=[0.34, 0.21, 0.16, 0.17, 0.12])[0]
            if stage == "NAVIGATE":
                if rng.random() < 0.28:
                    ax = 0.50 + rng.uniform(-0.08, 0.08)
                    ay = 0.84 + rng.uniform(-0.06, 0.06)
                else:
                    ax = rng.uniform(0.12, 0.88)
                    ay = rng.uniform(0.20, 0.88)
                # Ensure clearly non-aligned for NAVIGATE
                if math.hypot(target.x - ax, target.y - ay) < 0.075:
                    ang = rng.uniform(0.0, 2 * math.pi)
                    dist = rng.uniform(0.10, 0.35)
                    ax = _clip(target.x + math.cos(ang) * dist, 0.10, 0.90)
                    ay = _clip(target.y + math.sin(ang) * dist, 0.18, 0.90)
                az = rng.uniform(0.54, 0.84)
                ag = rng.uniform(0.76, 0.94)
                ac = 0.0
                phase_name = "NAVIGATE"
                dx = _clip((target.x - ax) / 0.14)
                dy = _clip((target.y - ay) / 0.14)
                dz = _clip((0.74 - az) / 0.16)
                tg = 0.90
                tz = grasp_z
            elif stage == "DESCEND":
                ax = _clip(target.x + rng.uniform(-0.045, 0.045), 0.10, 0.90)
                ay = _clip(target.y + rng.uniform(-0.045, 0.045), 0.18, 0.90)
                az = rng.uniform(grasp_z + 0.065, 0.82)
                ag = rng.uniform(0.76, 0.94)
                ac = 0.0
                phase_name = "DESCEND"
                dx = _clip((target.x - ax) / 0.14)
                dy = _clip((target.y - ay) / 0.14)
                dz = _clip((grasp_z - az) / 0.14, -1.0, -0.40)
                tg = 0.90
                tz = grasp_z
            elif stage == "GRASP":
                ax = _clip(target.x + rng.uniform(-0.042, 0.042), 0.10, 0.90)
                ay = _clip(target.y + rng.uniform(-0.042, 0.042), 0.18, 0.90)
                az = rng.uniform(grasp_z - 0.03, grasp_z + 0.048)
                ag = rng.uniform(target_grip + 0.08, 0.94)
                ac = 0.0
                phase_name = "GRASP"
                dx = _clip((target.x - ax) / 0.14)
                dy = _clip((target.y - ay) / 0.14)
                dz = 0.0
                tg = target_grip
                tz = grasp_z
            elif stage == "LIFT":
                ax = _clip(target.x + rng.uniform(-0.03, 0.03), 0.10, 0.90)
                ay = _clip(target.y + rng.uniform(-0.03, 0.03), 0.18, 0.90)
                az = rng.uniform(grasp_z, 0.67)
                ag = _clip(target_grip + rng.uniform(-0.04, 0.06), 0.12, 0.70)
                ac = 1.0
                target.z_lift = max(0.0, az - grasp_z)
                phase_name = "LIFT"
                dx, dy = 0.0, 0.0
                dz = _clip((0.78 - az) / 0.16)
                tg = target_grip
                tz = grasp_z
            else:  # DONE
                ax = _clip(target.x + rng.uniform(-0.03, 0.03), 0.10, 0.90)
                ay = _clip(target.y + rng.uniform(-0.03, 0.03), 0.18, 0.90)
                az = rng.uniform(0.70, 0.86)
                ag = _clip(target_grip + rng.uniform(-0.04, 0.06), 0.12, 0.70)
                ac = 1.0
                target.z_lift = max(0.0, az - grasp_z)
                phase_name = "DONE"
                dx, dy, dz = 0.0, 0.0, 0.0
                tg = target_grip
                tz = grasp_z
        else:  # PUSH (consistent +X slide across the desk — zero boundary oscillation!)
            push_dir = 1.0
            align_x = _clip(target.x - 0.03, 0.10, 0.86)
            align_y = target.y
            stage = rng.choices(["NAVIGATE", "DESCEND", "PUSH_SLIDE", "LIFT", "DONE"], weights=[0.28, 0.20, 0.27, 0.14, 0.11])[0]
            if stage == "NAVIGATE":
                ax = rng.uniform(0.12, 0.88)
                ay = rng.uniform(0.20, 0.88)
                if math.hypot(align_x - ax, align_y - ay) < 0.08:
                    ang = rng.uniform(0.0, 2 * math.pi)
                    dist = rng.uniform(0.11, 0.35)
                    ax = _clip(align_x + math.cos(ang) * dist, 0.10, 0.90)
                    ay = _clip(align_y + math.sin(ang) * dist, 0.18, 0.90)
                az = rng.uniform(0.54, 0.84)
                ag = rng.uniform(0.22, 0.92)
                ac = 0.0
                phase_name = "NAVIGATE"
                dx = _clip((align_x - ax) / 0.14)
                dy = _clip((align_y - ay) / 0.14)
                dz = _clip((0.74 - az) / 0.16)
                tg = 0.28
                tz = 0.20
            elif stage == "DESCEND":
                ax = _clip(align_x + rng.uniform(-0.055, 0.055), 0.10, 0.90)
                ay = _clip(align_y + rng.uniform(-0.05, 0.05), 0.18, 0.90)
                az = rng.uniform(0.28, 0.82)
                ag = rng.uniform(0.20, 0.85)
                ac = 0.0
                phase_name = "DESCEND"
                dx = _clip((align_x - ax) / 0.14)
                dy = _clip((align_y - ay) / 0.14)
                dz = _clip((0.20 - az) / 0.14, -1.0, -0.45)
                tg = 0.26
                tz = 0.20
            elif stage == "PUSH_SLIDE":
                ax = _clip(target.x + rng.uniform(-0.085, 0.055), 0.10, 0.90)
                ay = _clip(align_y + rng.uniform(-0.05, 0.05), 0.18, 0.90)
                az = rng.uniform(0.16, 0.28)
                ag = rng.uniform(0.18, 0.45)
                ac = 0.0
                phase_name = "PUSH_SLIDE"
                dx = push_dir * 0.95
                dy = _clip((align_y - ay) / 0.14)
                dz = 0.0
                tg = 0.26
                tz = 0.20
            elif stage == "LIFT":
                ax = _clip(target.x + rng.uniform(-0.08, 0.08), 0.10, 0.90)
                ay = _clip(target.y + rng.uniform(-0.04, 0.04), 0.18, 0.90)
                az = rng.uniform(0.18, 0.67)
                ag = rng.uniform(0.22, 0.90)
                ac = 1.0
                phase_name = "LIFT"
                dx, dy = 0.0, 0.0
                dz = _clip((0.78 - az) / 0.16)
                tg = 0.88
                tz = 0.20
            else:  # DONE
                ax = _clip(target.x + rng.uniform(-0.08, 0.08), 0.10, 0.90)
                ay = _clip(target.y + rng.uniform(-0.04, 0.04), 0.18, 0.90)
                az = rng.uniform(0.70, 0.86)
                ag = rng.uniform(0.72, 0.94)
                ac = 1.0
                phase_name = "DONE"
                dx, dy, dz = 0.0, 0.0, 0.0
                tg = 0.88
                tz = 0.20

        images[i] = render_tabletop(placed, rng, np_rng)
        t_ids, _, _ = tokenize_prompt(prompt)
        tokens[i] = t_ids
        arm_states[i] = [ax, ay, az, ag, ac]
        action_labels[i] = ACTION_NAMES.index(action_name)
        phase_labels[i] = PHASE_NAMES.index(phase_name)
        delta_targets[i] = [dx, dy, dz]
        gripper_targets[i] = [tg]
        present_masks[i] = present

        if present > 0.5:
            pose_targets[i] = [target.x, target.y, tz]
            vis_y = _clip(target.y - target.z_lift * (3.8 / IMAGE_SIZE), 0.06, 0.94)
            vis_xy_targets[i] = [target.x, vis_y]
        else:
            pose_targets[i] = [0.5, 0.5, 0.78]
            vis_xy_targets[i] = [0.5, 0.5]

    return (
        torch.from_numpy(images),
        torch.from_numpy(tokens),
        torch.from_numpy(arm_states),
        torch.from_numpy(action_labels),
        torch.from_numpy(phase_labels),
        torch.from_numpy(delta_targets),
        torch.from_numpy(pose_targets),
        torch.from_numpy(vis_xy_targets),
        torch.from_numpy(gripper_targets),
        torch.from_numpy(present_masks),
    )


def train_model(epochs: int = 60, batch_size: int = 128) -> SeqVLA:
    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"Generating closed-loop tabletop dataset on {device}...")
    t0 = time.perf_counter()
    tensors = generate_dataset(num_samples=15000, seed=7)

    split = 13500
    train_ds = TensorDataset(*[t[:split] for t in tensors])
    val_ds = TensorDataset(*[t[split:] for t in tensors])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)

    model = SeqVLA().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            (
                b_img,
                b_tok,
                b_arm,
                b_act,
                b_phase,
                b_delta,
                b_pose,
                b_vis_xy,
                b_grip,
                b_mask,
            ) = [x.to(device) for x in batch]

            out = model(b_img, b_tok, b_arm)

            loss_phase = F.cross_entropy(out["phase_logits"], b_phase)
            loss_act = F.cross_entropy(out["action_logits"], b_act)
            loss_delta = F.mse_loss(out["delta_xyz"], b_delta)
            loss_grip = F.mse_loss(out["gripper"], b_grip)
            loss_conf = F.binary_cross_entropy(out["match_confidence"].clamp(1e-5, 1.0 - 1e-5), b_mask)

            w = b_mask.unsqueeze(-1)
            denom = w.sum().clamp(min=1.0)
            loss_pose = (((out["pose"] - b_pose) ** 2) * w).sum() / (denom * 3.0)
            loss_attn_xy = (((out["attended_xy"] - b_vis_xy) ** 2) * w).sum() / (denom * 2.0)

            gx = torch.clamp((b_vis_xy[:, 0] * GRID_SIZE).long(), 0, GRID_SIZE - 1)
            gy = torch.clamp((b_vis_xy[:, 1] * GRID_SIZE).long(), 0, GRID_SIZE - 1)
            cell_idx = gy * GRID_SIZE + gx  # (B,)
            # Supervise both attention heads cleanly on the visual target cell
            head_flat = out["head_attn_maps"].flatten(2).clamp(min=1e-7)  # (B, 2, 64)
            gathered = head_flat.gather(2, cell_idx[:, None, None].expand(-1, head_flat.size(1), 1)).squeeze(2)
            loss_attn_ce = (-torch.log(gathered).mean(dim=1) * b_mask).sum() / denom

            loss = (
                2.5 * loss_phase
                + 1.2 * loss_act
                + 14.0 * loss_delta
                + 6.0 * loss_grip
                + 1.6 * loss_conf
                + 10.0 * loss_pose
                + 20.0 * loss_attn_xy
                + 1.4 * loss_attn_ce
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * b_img.size(0)

        scheduler.step()

        if epoch % 15 == 0 or epoch == epochs:
            model.eval()
            phase_ok = 0
            act_ok = 0
            total = 0
            xy_err = 0.0
            xy_count = 0.0
            delta_mae = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    (
                        b_img,
                        b_tok,
                        b_arm,
                        b_act,
                        b_phase,
                        b_delta,
                        b_pose,
                        b_vis_xy,
                        _b_grip,
                        b_mask,
                    ) = [x.to(device) for x in batch]
                    out = model(b_img, b_tok, b_arm)
                    phase_ok += int((out["phase_logits"].argmax(dim=-1) == b_phase).sum().item())
                    act_ok += int((out["action_logits"].argmax(dim=-1) == b_act).sum().item())
                    total += b_act.size(0)
                    dist = torch.linalg.norm(out["attended_xy"] - b_vis_xy, dim=-1)
                    xy_err += float((dist * b_mask).sum().item())
                    xy_count += float(b_mask.sum().item())
                    delta_mae += float((out["delta_xyz"] - b_delta).abs().mean(dim=-1).sum().item())

            print(
                f"Epoch {epoch:2d}/{epochs} | loss={total_loss/split:.4f} | "
                f"phase_acc={100.0*phase_ok/total:.1f}% | act_acc={100.0*act_ok/total:.1f}% | "
                f"attn_xy_err={xy_err/max(1.0, xy_count):.4f} | delta_mae={delta_mae/total:.4f}"
            )

    model_cpu = model.cpu().eval()
    torch.save(model_cpu.state_dict(), WEIGHTS_PATH)
    print(f"Saved SeqVLA weights to {WEIGHTS_PATH} in {time.perf_counter() - t0:.1f}s")
    return model_cpu


if __name__ == "__main__":
    train_model()
