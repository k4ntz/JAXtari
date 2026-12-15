"""Real object-focused perturbation & occlusion saliency for JAXAtari pixel policies.

Computes genuine policy attribution from any trained JAX pixel policy
`logits_fn(obs_batch) -> (B, num_actions)` decomposed per semantic object
(e.g. `enemy`, `ball`, `player`):

1. Object-occlusion attribution: masks each semantic object's sprite pixels
   across the frame stack with background luminance and measures the policy
   distribution shift (Jensen-Shannon + L2 logit sensitivity).
2. Local spatial perturbation saliency (Greydanus et al., ICML 2018): slides
   a localized Gaussian background-replacement kernel over a compact grid
   centered on each object, batched in a single forward pass.

The exported per-object layers let web players toggle individual object
heatmaps or overlap multiple object heatmaps additively on top of live
Atari sprites.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np


def _policy_sensitivity(base_logits: np.ndarray, pert_logits: np.ndarray) -> np.ndarray:
    """Measure policy sensitivity between base (A,) and perturbed (N, A) logits.

    Combines 0.5 * L2(prob diff) + normalized L2(logit diff) so sensitivity
    remains informative even when the policy is near-deterministic (sharp softmax).
    """
    b = base_logits - np.max(base_logits)
    p_base = np.exp(b) / np.sum(np.exp(b))

    pl = pert_logits - np.max(pert_logits, axis=-1, keepdims=True)
    p_pert = np.exp(pl) / np.sum(np.exp(pl), axis=-1, keepdims=True)

    prob_l2 = np.linalg.norm(p_pert - p_base[None, :], axis=-1)
    # Centered logit shift captures margin erosion even when argmax doesn't flip yet
    b_c = base_logits - np.mean(base_logits)
    p_c = pert_logits - np.mean(pert_logits, axis=-1, keepdims=True)
    logit_l2 = np.linalg.norm(p_c - b_c[None, :], axis=-1) / (np.linalg.norm(b_c) + 1e-4)
    return 0.65 * prob_l2 + 0.35 * np.tanh(logit_l2)


def compute_object_heatmaps_for_frame(
    logits_fn: Callable[[jnp.ndarray], jnp.ndarray],
    obs_stack: np.ndarray,
    objects: Dict[str, dict],
    target_objects: Sequence[str] = ("enemy", "ball", "player"),
    native_size: Tuple[int, int] = (160, 210),
    grid_size: int = 7,
    radius_obs_px: float = 8.5,
    sigma_obs_px: float = 2.4,
    bg_luma: float | None = None,
) -> dict:
    """Compute real per-object occlusion & local spatial perturbation heatmaps.

    Args:
        logits_fn: Callable mapping `(B, F, H, W)` uint8/float32 array -> `(B, A)` logits.
        obs_stack: `(F, H, W)` grayscale stacked pixel observation seen by the CNN.
        objects: Semantic objects dict `{name: {x, y, w, h, cx, cy, active}}` in native coords.
        target_objects: Ordered semantic object names to attribute.
        native_size: `(native_W, native_H)` of the JAXAtari screen (default `(160, 210)`).
        grid_size: Spatial perturbation grid resolution per object (default `7` -> 7x7).
        radius_obs_px: Half-width of local perturbation window in obs pixels (84x84 space).
        sigma_obs_px: Gaussian blur/replacement kernel radius in obs pixels.
        bg_luma: Background grayscale value used for occlusion (defaults to frame median).

    Returns:
        Compact dict `{ "objs": { name: { "w": weight, "occ": occ_score, "box": [x0,y0,x1,y1], "peak": [px,py], "g": [...] } }, "action": int, "probs": [...] }`
    """
    obs_f = np.asarray(obs_stack, dtype=np.float32)
    if obs_f.ndim == 4 and obs_f.shape[-1] == 1:
        obs_f = obs_f[..., 0]
    F, obs_h, obs_w = obs_f.shape
    nat_w, nat_h = native_size
    sx = obs_w / float(nat_w)
    sy = obs_h / float(nat_h)
    # Resolution scale relative to standard 84x84 Atari obs so perturbation windows stay identical in native game pixels
    res_scale = obs_w / 84.0
    eff_radius = radius_obs_px * res_scale
    eff_sigma = max(1.0, sigma_obs_px * res_scale)

    if bg_luma is None:
        # Median of the court area (excluding top score band) gives the exact Pong court luminance
        bg_luma = float(np.median(obs_f[-1, int(obs_h * 0.2):int(obs_h * 0.85), :]))

    yy, xx = np.meshgrid(np.arange(obs_h, dtype=np.float32), np.arange(obs_w, dtype=np.float32), indexing="ij")

    # Build a single batched tensor: [0] = base obs, [1..K] = object occlusions, [K+1..] = spatial perturbation grids
    batch_list: List[np.ndarray] = [obs_f]
    active_names: List[str] = []
    obj_meta: Dict[str, dict] = {}

    for name in target_objects:
        obj = objects.get(name)
        if obj is None or not obj.get("active", 1):
            continue
        active_names.append(name)

        # Native bbox -> obs bbox (with small motion halo across the 4-frame stack)
        ox0 = obj["x"] * sx
        oy0 = obj["y"] * sy
        ow = max(obj["w"] * sx, 1.5 * res_scale)
        oh = max(obj["h"] * sy, 1.5 * res_scale)
        ocx = obj["cx"] * sx
        ocy = obj["cy"] * sy

        # 1. Clean object-occlusion frame (smooth super-Gaussian mask covering object + 4-frame trail)
        pad_x = (3.5 if name == "ball" else 2.2) * res_scale
        pad_y = (3.5 if name == "ball" else 2.6) * res_scale
        occ_sig = max(0.75, 1.4 * res_scale)
        dx_box = np.maximum(0.0, np.maximum(ox0 - pad_x - xx, xx - (ox0 + ow + pad_x)))
        dy_box = np.maximum(0.0, np.maximum(oy0 - pad_y - yy, yy - (oy0 + oh + pad_y)))
        occ_mask = np.exp(-0.5 * (dx_box ** 2 + dy_box ** 2) / (occ_sig ** 2))
        occ_obs = obs_f * (1.0 - occ_mask[None, :, :]) + bg_luma * occ_mask[None, :, :]
        batch_list.append(occ_obs)

        obj_meta[name] = {
            "ocx": ocx,
            "ocy": ocy,
            "rad_x": eff_radius,
            "rad_y": eff_radius * (1.2 if name in ("player", "enemy") else 1.0),
        }

    # 2. Local spatial perturbation grid around each active object
    grid_coords_by_obj: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name in active_names:
        m = obj_meta[name]
        xs = np.linspace(m["ocx"] - m["rad_x"], m["ocx"] + m["rad_x"], grid_size)
        ys = np.linspace(m["ocy"] - m["rad_y"], m["ocy"] + m["rad_y"], grid_size)
        grid_coords_by_obj[name] = (xs, ys)
        for gy in ys:
            for gx in xs:
                gmask = np.exp(-0.5 * ((xx - gx) ** 2 + (yy - gy) ** 2) / (eff_sigma ** 2))
                pert = obs_f * (1.0 - gmask[None, :, :]) + bg_luma * gmask[None, :, :]
                batch_list.append(pert)

    batch_arr = jnp.asarray(np.stack(batch_list, axis=0), dtype=jnp.float32)
    logits_all = np.asarray(logits_fn(batch_arr), dtype=np.float32)

    base_logits = logits_all[0]
    b_shift = base_logits - np.max(base_logits)
    base_probs = np.exp(b_shift) / np.sum(np.exp(b_shift))
    chosen_action = int(np.argmax(base_logits))

    K = len(active_names)
    occ_logits = logits_all[1:1 + K] if K > 0 else np.zeros((0, base_logits.shape[0]))
    occ_scores = _policy_sensitivity(base_logits, occ_logits) if K > 0 else np.zeros((0,))

    # Extract spatial perturbation grids per object
    per_obj_raw_grids: Dict[str, np.ndarray] = {}
    cursor = 1 + K
    n_cells = grid_size * grid_size
    for name in active_names:
        pert_logits = logits_all[cursor:cursor + n_cells]
        cursor += n_cells
        sens = _policy_sensitivity(base_logits, pert_logits).reshape(grid_size, grid_size)
        per_obj_raw_grids[name] = sens

    # Combine occlusion + spatial peak into normalized per-object attribution weights
    raw_weights: Dict[str, float] = {}
    global_grid_max = 1e-4
    for i, name in enumerate(active_names):
        g = per_obj_raw_grids[name]
        g_max = float(np.max(g))
        global_grid_max = max(global_grid_max, g_max)
        raw_weights[name] = float(0.6 * occ_scores[i] + 0.4 * g_max)

    weight_sum = sum(raw_weights.values()) + 1e-6

    out_objs: Dict[str, dict] = {}
    for i, name in enumerate(active_names):
        g = per_obj_raw_grids[name]
        xs, ys = grid_coords_by_obj[name]
        # Scale grid relative to the frame's strongest spatial peak (preserves relative brightness between objects!)
        g_norm = np.clip(g / global_grid_max, 0.0, 1.0)
        # Mild gamma contrast so faint background ripples stay crisp and object lobes glow clearly
        g_vis = np.power(g_norm, 0.85)
        peak_idx = np.unravel_index(int(np.argmax(g)), g.shape)
        peak_nat_x = round(float(xs[peak_idx[1]] / sx), 1)
        peak_nat_y = round(float(ys[peak_idx[0]] / sy), 1)

        box_nat = [
            round(float(xs[0] / sx), 1),
            round(float(ys[0] / sy), 1),
            round(float(xs[-1] / sx), 1),
            round(float(ys[-1] / sy), 1),
        ]

        out_objs[name] = {
            "w": round(raw_weights[name] / weight_sum, 3),
            "occ": round(float(occ_scores[i]), 3),
            "box": box_nat,
            "peak": [peak_nat_x, peak_nat_y],
            "g": [int(round(v * 100)) for v in g_vis.flatten()],
        }

    return {
        "gs": grid_size,
        "objs": out_objs,
        "action": chosen_action,
        "probs": [round(float(p), 3) for p in base_probs],
    }
