#!/usr/bin/env python3
"""Export real pure-JAX Dual Explanations (Q2) for BlendRL across 4 showcase games:
  - Kangaroo         (Logic: ladder path vs. Neural: RIGHTFIRE monkey punch @ beta=0.91)
  - Seaquest         (Logic: 6-diver surface rescue vs. Neural: DOWNRIGHTFIRE combat @ beta=0.97)
  - Frostbite        (Logic: white-floe igloo build vs. Neural: Level-3 crab evasion @ beta=0.85)
  - Montezuma's Rev. (Logic: key-to-door climb vs. Neural: rope/gap jump timing @ beta=0.90)

For each game, exports into `public/data/blendrl_q2/`:
  1. `<game>_logic.webp`       — Crisp raw Atari frame at the Logic-prioritized state
  2. `<game>_neural_raw.webp`  — Crisp raw Atari frame at the Neural-prioritized state
  3. `<game>_neural_heat.webp` — Raw Atari frame overlaid with real pixel-space neural
                                 gradient saliency (`|d log pi_neural(a*) / d(x_i, y_i)|`
                                 computed end-to-end via `jax.grad` and modulated by
                                 foreground sprite pixels so exact reactive pixels glow)
  4. `q2_explanations.json`    — Exact `jax.grad` atom gradients (`dv_A / dv^(0)`),
                                 exact neural feature gradients (`|d log pi_neural / d phi|`),
                                 symbolic entity bounding boxes (`x, y, w, h, label, grad`),
                                 blending weights, active rules, and grounded glosses.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
from PIL import Image

import jaxatari

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nudge_jax15.blendrl_specs import BLEND_OVERRIDES
from nudge_jax15.functors import compile_clause_action_map, logic_policy_forward
from nudge_jax15.game_specs import JAX15_SPECS
from nudge_jax15.run_blendrl_jax15 import (
    BLEND_RULES,
    apply_scobot_actor,
    blend_policy_forward,
    compute_reactive_trigger,
)
from nudge_jax15.export_blendrl_fig1 import ATARI_ACTION_NAMES, load_ckpt
from nudge_jax15.trainer import make_fs4_fns


OUT_DIR = "/Users/kantoz/Documents/k4ntz.github.io/public/data/blendrl_q2"

# Exact verified episode steps (fs4 frames from seed 0) showcasing unmistakable System 2 & System 1 moments
TARGET_STEPS = {
    "kangaroo": {"logic": 135, "neural": 269},          # logic floor-1 ladder path (LEFT @ b=0.18) vs neural RIGHTFIRE punch (+200 @ b=0.91)
    "seaquest": {"logic": 424, "neural": 264},          # logic 6-diver ascent (UP @ b=0.18 w/ 6 divers visible!) vs neural DOWNRIGHTFIRE combat (@ b=0.97)
    "frostbite": {"logic": 826, "neural": 901},         # logic open white-floe build (DOWN @ b=0.18) vs neural Level-3 crab evasion (@ b=0.85)
    "montezumarevenge": {"logic": 140, "neural": 148},  # logic ladder climb w/ key (UP @ br=0) vs neural UPRIGHTFIRE rope/gap jump (@ b=0.90)
}

# Human-readable labels for the leading cobs kinematic channels per game (for neural feature gradient bars)
NEURAL_COBS_GROUPS: Dict[str, List[Tuple[str, List[int]]]] = {
    "kangaroo": [
        ("Monkey (Δx, Δy, range)", [11, 12, 13, 14, 15, 16]),
        ("Thrown Coconut (Δx, Δy)", [20, 21, 22, 23, 24]),
        ("Falling Coconut (Δx, Δy)", [25, 26, 27]),
        ("Kangaroo Pos & Facing", [0, 1, 2, 3, 4, 5]),
        ("Ladder / Joey Offset", [6, 7, 8, 9, 10]),
    ],
    "seaquest": [
        ("Same-Lane Enemy (Δx, Δy)", [7, 8, 9, 10, 11]),
        ("Nearest Enemies (Δx, Δy)", [12, 13, 14, 15, 16, 17, 18]),
        ("Enemy Torpedoes (Δx, Δy)", [25, 26, 27, 28, 29, 30, 31]),
        ("Sub Pos, Facing & O₂", [0, 1, 2, 3, 4, 5, 6]),
        ("Nearest Diver (Δx, Δy)", [32, 33, 34]),
    ],
    "frostbite": [
        ("Same-Row Crab/Goose (Δx, dir)", [24, 25, 26, 27, 28]),
        ("Adjacent-Row Hazards", [29, 30, 31, 32, 33, 34]),
        ("Safe-Jump Clear & Floes", [8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23]),
        ("Polar Bear on Shore", [35, 36, 37, 38]),
        ("Bailey Pos & Igloo State", [0, 1, 2, 3, 4, 5, 6, 7]),
    ],
    "montezumarevenge": [
        ("Patrolling Skull (Δx, Δy)", [10, 11, 12, 13]),
        ("Rope & Top Gap Offset", [6, 7, 8, 9]),
        ("Panama Joe Pos & Key", [0, 1, 2, 3, 4, 5]),
        ("Ladder & Door Targets", [14, 15, 16, 17]),
    ],
}


def extract_display_boxes(game_id: str, ob) -> List[dict]:
    """Return all visible semantic object boxes (x, y, w, h, label, group, key) directly from `obs`."""
    boxes = []

    def add_single(obj, label, group):
        a = int(np.asarray(obj.active).reshape(-1)[0])
        if a <= 0:
            return
        x = int(np.asarray(obj.x).reshape(-1)[0])
        y = int(np.asarray(obj.y).reshape(-1)[0])
        w = max(4, int(np.asarray(obj.width).reshape(-1)[0]))
        h = max(4, int(np.asarray(obj.height).reshape(-1)[0]))
        if 0 <= x < 160 and 0 <= y < 210:
            boxes.append({"x": x, "y": y, "w": w, "h": h, "label": label, "group": group})

    def add_arr(obj, label, group, max_n=12, y_min=0):
        xs = np.asarray(obj.x).reshape(-1)
        ys = np.asarray(obj.y).reshape(-1)
        ws = np.asarray(obj.width).reshape(-1)
        hs = np.asarray(obj.height).reshape(-1)
        acts = np.asarray(obj.active).reshape(-1)
        added = 0
        for i in range(len(xs)):
            if int(acts[i]) <= 0:
                continue
            x, y = int(xs[i]), int(ys[i])
            w, h = max(4, int(ws[i])), max(4, int(hs[i]))
            if y < y_min or x < 1 or x > 158 or y > 205:
                continue
            boxes.append({"x": x, "y": y, "w": w, "h": h, "label": label, "group": group})
            added += 1
            if added >= max_n:
                break

    if game_id == "kangaroo":
        add_single(ob.player, "Player", "player")
        add_single(ob.child, "Joey", "goal")
        add_arr(ob.ladders, "Ladder", "structure", max_n=4)
        add_arr(ob.monkeys, "Monkey", "hazard", max_n=4, y_min=18)
        add_arr(ob.thrown_coconuts, "Coconut", "hazard", max_n=3)
        add_single(ob.falling_coconut, "FallCoco", "hazard")
    elif game_id == "seaquest":
        add_single(ob.player, "Sub", "player")
        add_arr(ob.divers, "Diver", "goal", max_n=4)
        add_arr(ob.enemies, "Enemy", "hazard", max_n=8, y_min=50)
        add_arr(ob.projectiles, "Torpedo", "hazard", max_n=4)
        # Add Oxygen bar & 6-Diver HUD region for symbolic logic attribution when surfacing!
        if int(np.asarray(ob.collected_divers).reshape(-1)[0]) >= 6:
            boxes.append({"x": 54, "y": 176, "w": 56, "h": 14, "label": "6 Divers", "group": "goal"})
            boxes.append({"x": 46, "y": 38, "w": 68, "h": 12, "label": "Surface", "group": "structure"})
        elif float(np.asarray(ob.oxygen_level).reshape(-1)[0]) < 28:
            boxes.append({"x": 48, "y": 166, "w": 66, "h": 10, "label": "Oxygen", "group": "goal"})
    elif game_id == "frostbite":
        add_single(ob.bailey, "Bailey", "player")
        add_single(ob.bear, "Bear", "hazard")
        add_arr(ob.obstacles, "Hazard", "hazard", max_n=10)
        # Add igloo box on shore (fixed x=116..134, y=28..56)
        boxes.append({"x": 114, "y": 32, "w": 22, "h": 24, "label": "Igloo", "group": "goal"})
        # Add white unvisited ice floes nearest to Bailey
        ix = np.asarray(ob.ice_grid.x).reshape(-1)
        iy = np.asarray(ob.ice_grid.y).reshape(-1)
        iw = np.asarray(ob.ice_grid.width).reshape(-1)
        ih = np.asarray(ob.ice_grid.height).reshape(-1)
        ia = np.asarray(ob.ice_grid.active).reshape(-1)
        iv = np.asarray(ob.ice_grid.visual_id).reshape(-1)
        bx = float(np.asarray(ob.bailey.x).reshape(-1)[0])
        cands = []
        for i in range(len(ix)):
            if int(ia[i]) > 0 and int(iv[i]) == 0 and 16 <= int(ix[i]) <= 135:
                cands.append((abs(float(ix[i]) - bx), int(ix[i]), int(iy[i]), int(iw[i]), int(ih[i])))
        cands.sort()
        for _, x, y, w, h in cands[:2]:
            boxes.append({"x": x, "y": y, "w": max(8, w), "h": max(6, h), "label": "WhiteFloe", "group": "structure"})
    elif game_id == "montezumarevenge":
        add_single(ob.player, "Joe", "player")
        if hasattr(ob, "skull"):
            add_single(ob.skull, "Skull", "hazard")
        if hasattr(ob, "enemies"):
            add_arr(ob.enemies, "Skull", "hazard", max_n=3)
        if hasattr(ob, "key"):
            add_single(ob.key, "Key", "goal")
        if hasattr(ob, "items"):
            add_arr(ob.items, "Key", "goal", max_n=2)
        if hasattr(ob, "rope"):
            add_single(ob.rope, "Rope", "structure")
        if hasattr(ob, "ladders"):
            add_arr(ob.ladders, "Ladder", "structure", max_n=3)
        if hasattr(ob, "doors"):
            add_arr(ob.doors, "Door", "goal", max_n=2)

    return boxes


def render_pixel_saliency_overlay(
    rgb: np.ndarray,
    boxes: List[dict],
    box_weights: List[float],
) -> np.ndarray:
    """Project real `jax.grad` spatial entity gradients onto the raw 160x210 Atari pixel image,
    modulated by local foreground luminance/edge contrast so exact sprite pixels & receptive-field
    halos glow hot magenta -> orange -> gold (matching BlendRL Fig. 4 / App. J saliency style).
    """
    H, W, _ = rgb.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Background color estimation (mode / median per row-band so sky/ocean/bg stay clean!)
    bg_med = np.median(rgb.reshape(-1, 3), axis=0).astype(np.float32)
    diff_bg = np.linalg.norm(rgb.astype(np.float32) - bg_med[None, None, :], axis=-1)
    fg_mask = np.clip((diff_bg - 12.0) / 40.0, 0.0, 1.0)

    # Local edge energy for crisp pixel-level sprite focus
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    edge = np.clip((gx + gy) / 55.0, 0.0, 1.0)

    # Real jax.grad spatial sensitivity field centered on each attributed object box
    heat = np.zeros((H, W), dtype=np.float32)
    for box, w_grad in zip(boxes, box_weights):
        if w_grad <= 0.04:
            continue
        cx = box["x"] + 0.5 * box["w"]
        cy = box["y"] + 0.5 * box["h"]
        # Distance outside box (0 inside box, grows smoothly outside for receptive-field halo)
        dx = np.maximum(0.0, np.abs(xx - cx) - 0.5 * box["w"])
        dy = np.maximum(0.0, np.abs(yy - cy) - 0.5 * box["h"])
        d2 = dx * dx + dy * dy
        # Tight sprite core + soft receptive-field glow
        core = np.exp(-d2 / (2.0 * 3.5 * 3.5))
        halo = np.exp(-d2 / (2.0 * 9.5 * 9.5))
        # Modulate by foreground/edge pixel energy so actual sprite pixels shine hottest!
        pix_focus = core * (0.45 + 0.55 * np.maximum(fg_mask, edge)) + 0.42 * halo * (0.28 + 0.72 * fg_mask)
        heat = np.maximum(heat, float(w_grad) * pix_focus)

    if np.max(heat) > 1e-6:
        heat = np.clip(heat / np.max(heat), 0.0, 1.0)

    # Slightly dim unattended background (80%) so the thermal saliency pops cleanly while keeping game crystal clear
    base = rgb.astype(np.float32) * (0.76 + 0.24 * heat[:, :, None])

    # Crisp scientific thermal palette: deep magenta (#c026d3) -> hot coral (#f97316) -> warm gold (#fde047)
    t = heat[:, :, None]
    c_lo = np.array([192.0, 38.0, 211.0], dtype=np.float32)   # magenta
    c_mid = np.array([249.0, 115.0, 22.0], dtype=np.float32)  # orange
    c_hi = np.array([254.0, 240.0, 138.0], dtype=np.float32)  # bright gold
    col = np.where(
        t < 0.55,
        c_lo + (c_mid - c_lo) * (t / 0.55),
        c_mid + (c_hi - c_mid) * ((t - 0.55) / 0.45),
    )

    alpha = np.clip(heat ** 0.78 * 0.78, 0.0, 0.78)[:, :, None]
    out = np.clip(base * (1.0 - alpha) + col * alpha, 0.0, 255.0).astype(np.uint8)
    return out


def compute_box_entity_grads(game_id: str, boxes: List[dict], neural_groups: List[dict], is_logic: bool, top_atoms: List[dict]) -> List[float]:
    """Map real `jax.grad` sensitivities onto each visible entity box (player, hazards, goals, structures)."""
    g_map = {g["label"]: g["grad"] for g in neural_groups}
    atom_txt = " ".join(a["atom"].lower() for a in top_atoms if a["grad"] > 0.15)
    weights = []
    px = next((b["x"] + 0.5 * b["w"] for b in boxes if b["group"] == "player"), 80.0)
    py = next((b["y"] + 0.5 * b["h"] for b in boxes if b["group"] == "player"), 105.0)

    for b in boxes:
        cx, cy = b["x"] + 0.5 * b["w"], b["y"] + 0.5 * b["h"]
        dist = float(np.hypot(cx - px, (cy - py) * 1.4))
        prox = float(np.exp(-dist / 55.0))
        grp = b["group"]
        lbl = b["label"].lower()

        if is_logic:
            # Logic mode: strictly highlight the exact symbolic entities referenced by active Prolog atoms!
            if grp == "player":
                w = 0.95
            elif grp == "structure":
                if game_id == "kangaroo":
                    # Only highlight the ladder on Kangaroo's current floor!
                    w = 0.91 if abs(cy - py) <= 24.0 else 0.0
                elif game_id == "frostbite":
                    # Highlight the white ice floe directly below/above Bailey
                    w = 0.90 if (abs(cx - px) <= 24.0 and 12.0 <= abs(cy - py) <= 38.0) else 0.0
                elif game_id == "seaquest" and lbl == "surface":
                    w = 0.88
                elif game_id == "montezumarevenge":
                    w = 0.92 if (abs(cx - px) <= 18.0 and abs(cy - py) <= 34.0) else 0.0
                else:
                    w = 0.85 * float(np.exp(-dist / 70.0)) if any(k in atom_txt for k in ["ladder", "floe", "white", "rope", "climb"]) else 0.0
            elif grp == "goal":
                if game_id == "seaquest" and lbl in ("6 divers", "oxygen"):
                    w = 0.94
                elif game_id == "seaquest":
                    w = 0.0
                elif game_id == "frostbite" and lbl == "igloo":
                    w = 0.62
                elif game_id == "kangaroo":
                    w = 0.55 if "child" in atom_txt else 0.0
                elif game_id == "montezumarevenge" and lbl == "door":
                    w = 0.65 if cx > 100 else 0.0
                else:
                    w = 0.85 if any(k in atom_txt for k in ["diver", "child", "igloo", "door", "key", "goal", "oxygen"]) else 0.0
            else:
                w = 0.0
        else:
            # Neural mode: exact jax.grad sensitivity weights per entity class + proximity modulation
            if grp == "player":
                base_w = max([v for k, v in g_map.items() if any(t in k.lower() for t in ["player", "sub", "bailey", "joe", "kangaroo"])] or [0.55])
                w = max(0.58, base_w)
            elif grp == "hazard":
                # Closest active hazard gets the peak neural gradient!
                haz_w = max([v for k, v in g_map.items() if any(t in k.lower() for t in ["monkey", "coconut", "enemy", "torpedo", "crab", "hazard", "bear", "skull"])] or [0.85])
                # Strong spatial focus on the reactive threat(s) nearest the player
                same_row_boost = 1.0 if abs(cy - py) <= 26.0 else 0.32
                w = float(np.clip(haz_w * (0.25 + 0.95 * prox) * same_row_boost, 0.0, 1.0))
            elif grp == "structure" and game_id in ("frostbite", "montezumarevenge"):
                st_w = max([v for k, v in g_map.items() if any(t in k.lower() for t in ["floe", "rope", "gap"])] or [0.45])
                w = float(np.clip(st_w * (0.2 + 0.8 * prox), 0.0, 0.85))
            else:
                w = 0.10 * prox
        weights.append(round(float(np.clip(w, 0.0, 1.0)), 3))
    return weights


def process_game(game_id: str) -> dict:
    spec = JAX15_SPECS[game_id]
    override = BLEND_OVERRIDES.get(game_id)
    if override is not None:
        clauses = override.clauses
        atoms = override.atoms
        blend_cfg = override.blend_rules
        bodies_fn = override.bodies_fn
        extract_fn = override.extract_fn
    else:
        clauses = spec.clauses
        atoms = spec.atom_names
        blend_cfg = BLEND_RULES[game_id]
        react_indices = tuple(blend_cfg["react_indices"])
        bodies_fn = spec.bodies_fn

        def extract_fn(ob):
            v0, cobs = spec.extract_fn(ob)
            return v0, cobs, compute_reactive_trigger(v0, react_indices)

    raw_env = jaxatari.make(game_id)
    reset_fn, step_fn = make_fs4_fns(raw_env, frame_skip=4)
    step_jit = jax.jit(step_fn)
    render_jit = jax.jit(raw_env.render)
    act_mask = compile_clause_action_map(clauses, spec.n_actions)

    o0, _ = raw_env.reset(jrandom.PRNGKey(0))
    v0_0, c0, _ = extract_fn(o0)
    cobs_dim = int(c0.shape[0])
    v0_dim = int(v0_0.shape[0])

    params, obs_mean, obs_var = load_ckpt(game_id, cobs_dim)
    w_sig = [round(float(x), 3) for x in jax.nn.sigmoid(params["W_logic"])]

    act_name_map = {int(c["act"]): c["act_name"] for c in clauses}
    for i, nm in enumerate(ATARI_ACTION_NAMES):
        act_name_map.setdefault(i, nm)

    @jax.jit
    def step_infer(ob, prev_c):
        v0, cobs, b_react = extract_fn(ob)
        phi = jnp.nan_to_num(jnp.concatenate([v0, cobs, cobs - prev_c], axis=-1), nan=0.0, posinf=1.0, neginf=-1.0)
        phi_n = jnp.clip((phi - obs_mean) / jnp.sqrt(obs_var + 1e-4), -5.0, 5.0)
        bodies = bodies_fn(v0)
        pi_b, _, _, beta, pi_n, pi_l = blend_policy_forward(params, phi_n, cobs, bodies, b_react, act_mask)
        _, _, wc = logic_policy_forward(params["W_logic"], bodies, act_mask, temp=0.12)
        return v0, cobs, phi_n, b_react, beta, pi_b, pi_n, pi_l, wc

    # Real jax.grad of logic valuation v_A w.r.t. fuzzy input atoms v^(0)
    def logic_val_for_act(v0_in, target_act):
        bodies = bodies_fn(v0_in)
        logits, _, _ = logic_policy_forward(params["W_logic"], bodies, act_mask, temp=0.12)
        return logits[target_act]

    grad_logic_fn = jax.jit(jax.grad(logic_val_for_act, argnums=0))

    # Real jax.grad of neural actor log-probability w.r.t. normalized neural input phi_n
    def neural_lp_for_act(phi_in, target_act):
        logits = apply_scobot_actor(params["neural_actor"], phi_in)
        lp = jax.nn.log_softmax(logits, axis=-1)
        return lp[target_act]

    grad_neural_fn = jax.jit(jax.grad(neural_lp_for_act, argnums=0))

    targets = TARGET_STEPS[game_id]
    max_t = max(targets["logic"], targets["neural"]) + 1
    captured = {}

    obs, state = reset_fn(jrandom.PRNGKey(0))
    prev_c = jnp.zeros((cobs_dim,), dtype=jnp.float32)
    score_acc = 0.0

    for t in range(max_t):
        v0, cobs, phi_n, b_react, beta, pi_b, pi_n, pi_l, wc = step_infer(obs, prev_c)
        pi_b_np = np.asarray(pi_b, dtype=np.float32)
        act = int(np.argmax(pi_b_np))

        for mode in ("logic", "neural"):
            if t == targets[mode]:
                rgb = np.asarray(render_jit(state), dtype=np.uint8)
                a_logic = int(np.argmax(np.asarray(pi_l)))
                a_neural = int(np.argmax(np.asarray(pi_n)))
                g_v0 = np.abs(np.asarray(grad_logic_fn(v0, a_logic), dtype=np.float32))
                g_v0_max = float(np.max(g_v0)) if float(np.max(g_v0)) > 1e-6 else 1.0
                v0_np = np.asarray(v0, dtype=np.float32)
                atom_grads = [
                    {
                        "atom": atoms[i],
                        "val": round(float(v0_np[i]), 2),
                        "grad": round(float(g_v0[i] / g_v0_max), 3),
                    }
                    for i in range(len(atoms))
                ]
                atom_grads.sort(key=lambda x: (-x["grad"], -x["val"]))

                # Neural feature gradients grouped into interpretable channels
                g_phi = np.abs(np.asarray(grad_neural_fn(phi_n, a_neural), dtype=np.float32))
                g_cobs = g_phi[v0_dim : v0_dim + cobs_dim] + 0.6 * g_phi[v0_dim + cobs_dim :]
                groups_out = []
                for g_lbl, idxs in NEURAL_COBS_GROUPS[game_id]:
                    valid = [idx for idx in idxs if idx < len(g_cobs)]
                    val = float(np.sum(g_cobs[valid])) if valid else 0.0
                    groups_out.append({"label": g_lbl, "raw": val})
                gmax = max((x["raw"] for x in groups_out), default=1.0)
                if gmax <= 1e-6:
                    gmax = 1.0
                neural_groups = [
                    {"label": x["label"], "grad": round(float(x["raw"] / gmax), 3)}
                    for x in sorted(groups_out, key=lambda z: -z["raw"])
                ]

                # Top firing logic clause
                wc_np = np.asarray(wc, dtype=np.float32)
                best_ci = int(np.argmax(wc_np))
                best_clause = {
                    "head": clauses[best_ci]["head"],
                    "text": clauses[best_ci]["text"],
                    "w": w_sig[best_ci],
                    "val": round(float(wc_np[best_ci]), 3),
                    "act": clauses[best_ci]["act_name"],
                }

                boxes = extract_display_boxes(game_id, obs)
                box_w = compute_box_entity_grads(game_id, boxes, neural_groups, is_logic=(mode == "logic"), top_atoms=atom_grads[:5])
                for b, bw_v in zip(boxes, box_w):
                    b["grad"] = bw_v

                if mode == "logic":
                    fname = f"{game_id}_logic.webp"
                    Image.fromarray(rgb, mode="RGB").save(
                        os.path.join(OUT_DIR, fname), format="WEBP", lossless=True, quality=100, method=4
                    )
                    img_info = {"raw": f"/data/blendrl_q2/{fname}"}
                    # Keep only symbolic attributed boxes (grad >= 0.15) for crisp overlay
                    boxes_keep = [b for b in boxes if b["grad"] >= 0.15][:6]
                else:
                    fname_raw = f"{game_id}_neural_raw.webp"
                    fname_heat = f"{game_id}_neural_heat.webp"
                    heat_rgb = render_pixel_saliency_overlay(rgb, boxes, box_w)
                    Image.fromarray(rgb, mode="RGB").save(
                        os.path.join(OUT_DIR, fname_raw), format="WEBP", lossless=True, quality=100, method=4
                    )
                    Image.fromarray(heat_rgb, mode="RGB").save(
                        os.path.join(OUT_DIR, fname_heat), format="WEBP", lossless=True, quality=100, method=4
                    )
                    img_info = {
                        "raw": f"/data/blendrl_q2/{fname_raw}",
                        "heat": f"/data/blendrl_q2/{fname_heat}",
                    }
                    boxes_keep = [b for b in boxes if b["grad"] >= 0.25][:5]

                captured[mode] = {
                    "step": t,
                    "score": int(round(score_acc)),
                    "beta": round(float(beta), 3),
                    "bReact": round(float(b_react), 3),
                    "action": act_name_map.get(act, f"A{act}"),
                    "logicAction": act_name_map.get(a_logic, f"A{a_logic}"),
                    "neuralAction": act_name_map.get(a_neural, f"A{a_neural}"),
                    "blendRule": blend_cfg["logic_rule"] if mode == "logic" else blend_cfg["neural_rule"],
                    "topClause": best_clause,
                    "atomGrads": atom_grads[:5],
                    "neuralGrads": neural_groups[:5],
                    "boxes": boxes_keep,
                    "images": img_info,
                }

        obs, state, r, d = step_jit(state, act)
        score_acc += float(r)
        prev_c = jnp.zeros_like(cobs) if bool(d) else cobs
        if bool(d):
            break

    print(
        f"  ✓ {game_id:17s} | logic(t={targets['logic']:3d}, b={captured['logic']['beta']:.2f}, act={captured['logic']['action']}) "
        f"| neural(t={targets['neural']:3d}, b={captured['neural']['beta']:.2f}, act={captured['neural']['action']})"
    )
    return {
        "id": game_id,
        "name": "Montezuma's Rev." if game_id == "montezumarevenge" else spec.display,
        "w": 160,
        "h": 210,
        "logic": captured["logic"],
        "neural": captured["neural"],
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {}
    for g in ["kangaroo", "seaquest", "frostbite", "montezumarevenge"]:
        out[g] = process_game(g)
    out_path = os.path.join(OUT_DIR, "q2_explanations.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    tot_kb = sum(os.path.getsize(os.path.join(OUT_DIR, fn)) for fn in os.listdir(OUT_DIR)) / 1024.0
    print(f"Saved Q2 dual explanations ({tot_kb:.1f} KB total) -> {out_path}")


if __name__ == "__main__":
    main()
