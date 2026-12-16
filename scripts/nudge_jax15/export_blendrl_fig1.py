#!/usr/bin/env python3
"""Export 256-frame live trained pure-JAX BlendRL rollouts across all 15 JAXAtari-15
environments using compact 16x16 (2560x3360) lossless WebP sprite sheets.

Each game outputs into `public/data/blendrl_fig1/`:
  - `<game>_s0.webp` (256 frames in 16x16 = 2560x3360 lossless WebP)
  - `<game>.json`    (per-frame beta(s), b_react(s), max_pi_neural, max_pi_logic,
                      blended action probs, neural action probs, logic action probs,
                      active Prolog clause firings, and blending rule weights)
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import List, Tuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
from PIL import Image

import jaxatari

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nudge_jax15.blendrl_specs import BLEND_OVERRIDES
from nudge_jax15.functors import compile_clause_action_map, logic_policy_forward
from nudge_jax15.game_specs import JAX15_ORDER, JAX15_SPECS
from nudge_jax15.run_blendrl_jax15 import (
    BLEND_RULES,
    blend_policy_forward,
    compute_reactive_trigger,
)
from nudge_jax15.trainer import make_fs4_fns


RESULTS_JSON = "/Users/kantoz/.gemini/antigravity-cli/brain/8874ac4a-2c5e-4451-b240-1080a2470d0d/scratch/blendrl_jax15_results.json"
CKPT_DIR = "/Users/kantoz/.gemini/antigravity-cli/brain/8874ac4a-2c5e-4451-b240-1080a2470d0d/scratch/blendrl_ckpts"
OUT_DIR = "/Users/kantoz/Documents/k4ntz.github.io/public/data/blendrl_fig1"

# Start step (fs4 frames) to capture the richest 256-frame neuro-symbolic switching arc
HIGHLIGHT_STARTS = {
    "kangaroo": 75,    # Ladders (Logic) -> Monkey Punch +200 (Neural β=0.91) -> Joey Rescue +1,600 (Logic)
    "seaquest": 230,   # Shark/Sub rapid fire & torpedo weave (Neural β=0.97) -> 6-Diver Surface Rescue (Logic β=0.18)
    "frostbite": 750,  # Level 3->4 (+1,990 pts): Crab/Goose/Bear evasion (Neural β=0.86) <-> Igloo Entry (Logic β=0.18)
}

NUM_FRAMES = 256
SHEET_COLS = 16
SHEET_ROWS = 16
FRAMES_PER_SHEET = SHEET_COLS * SHEET_ROWS  # 256 -> 1 single crisp WebP per game!

ATARI_ACTION_NAMES = [
    "NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN",
    "UPRIGHT", "UPLEFT", "DOWNRIGHT", "DOWNLEFT",
    "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE",
    "UPRIGHTFIRE", "UPLEFTFIRE", "DOWNRIGHTFIRE", "DOWNLEFTFIRE",
]


def load_ckpt(game_id: str, cobs_dim: int) -> Tuple[dict, jnp.ndarray, jnp.ndarray]:
    z = np.load(os.path.join(CKPT_DIR, f"{game_id}_blendrl.npz"))
    na = [
        (jnp.asarray(z["na_w0"]), jnp.asarray(z["na_b0"])),
        (jnp.asarray(z["na_w1"]), jnp.asarray(z["na_b1"])),
        (jnp.asarray(z["na_w2"]), jnp.asarray(z["na_b2"])),
    ]
    # Dummy critics (unused during inference)
    dummy_c = [
        (jnp.zeros((z["obs_mean"].shape[0], 64), dtype=jnp.float32), jnp.zeros((64,), dtype=jnp.float32)),
        (jnp.zeros((64, 64), dtype=jnp.float32), jnp.zeros((64,), dtype=jnp.float32)),
        (jnp.zeros((64, 1), dtype=jnp.float32), jnp.zeros((1,), dtype=jnp.float32)),
    ]
    dummy_oc = [
        (jnp.zeros((cobs_dim, 64), dtype=jnp.float32), jnp.zeros((64,), dtype=jnp.float32)),
        (jnp.zeros((64, 64), dtype=jnp.float32), jnp.zeros((64,), dtype=jnp.float32)),
        (jnp.zeros((64, 1), dtype=jnp.float32), jnp.zeros((1,), dtype=jnp.float32)),
    ]
    params = {
        "W_logic": jnp.asarray(z["W_logic"]),
        "blend_w": jnp.asarray(z["blend_w"]),
        "neural_actor": na,
        "neural_critic": dummy_c,
        "oc_critic": dummy_oc,
    }
    return params, jnp.asarray(z["obs_mean"]), jnp.asarray(z["obs_var"])


def export_game(game_id: str, res_entry: dict) -> Tuple[float, float]:
    spec = JAX15_SPECS[game_id]
    override = BLEND_OVERRIDES.get(game_id)
    if override is not None:
        clauses = override.clauses
        blend_cfg = override.blend_rules
        bodies_fn = override.bodies_fn

        def extract_with_react(ob):
            return override.extract_fn(ob)
    else:
        clauses = spec.clauses
        blend_cfg = BLEND_RULES[game_id]
        react_indices = tuple(blend_cfg["react_indices"])
        bodies_fn = spec.bodies_fn

        def extract_with_react(ob):
            v0, cobs = spec.extract_fn(ob)
            return v0, cobs, compute_reactive_trigger(v0, react_indices)

    raw_env = jaxatari.make(game_id)
    reset_fn, step_fn = make_fs4_fns(raw_env, frame_skip=4)
    step_jit = jax.jit(step_fn)
    render_jit = jax.jit(raw_env.render)
    act_mask = compile_clause_action_map(clauses, spec.n_actions)

    o0, _ = raw_env.reset(jrandom.PRNGKey(0))
    _, c0, _ = extract_with_react(o0)
    cobs_dim = int(c0.shape[0])

    params, obs_mean, obs_var = load_ckpt(game_id, cobs_dim)
    w_sig = [round(float(x), 3) for x in jax.nn.sigmoid(params["W_logic"])]

    @jax.jit
    def infer_step(ob, prev_c):
        v0, cobs, b_react = extract_with_react(ob)
        phi = jnp.nan_to_num(
            jnp.concatenate([v0, cobs, cobs - prev_c], axis=-1), nan=0.0, posinf=1.0, neginf=-1.0
        )
        phi_n = jnp.clip((phi - obs_mean) / jnp.sqrt(obs_var + 1e-4), -5.0, 5.0)
        bodies = bodies_fn(v0)
        pi_b, _, _, beta, pi_n, pi_l = blend_policy_forward(
            params, phi_n, cobs, bodies, b_react, act_mask
        )
        _, _, wc = logic_policy_forward(params["W_logic"], bodies, act_mask, temp=0.12)
        return pi_b, pi_n, pi_l, beta, b_react, wc, cobs

    # Pick display actions (compact 5-6 most relevant actions)
    act_name_map = {}
    for c in clauses:
        act_name_map[int(c["act"])] = c["act_name"]
    for a_i in range(spec.n_actions):
        if a_i not in act_name_map and a_i < len(ATARI_ACTION_NAMES):
            act_name_map[a_i] = ATARI_ACTION_NAMES[a_i]

    obs, state = reset_fn(jrandom.PRNGKey(0))
    prev_c = jnp.zeros((cobs_dim,), dtype=jnp.float32)

    rgbs: List[np.ndarray] = []
    frames_meta: List[dict] = []
    score_acc = 0.0
    action_usage_neural = {}
    action_usage_logic = {}

    # Fast-forward to highlight window if specified so the 256-frame clip showcases rich System 1 <-> System 2 switching
    start_step = HIGHLIGHT_STARTS.get(game_id, 0)
    for pre_t in range(start_step):
        pi_b, _, _, _, _, _, cobs = infer_step(obs, prev_c)
        act = int(np.argmax(np.asarray(pi_b, dtype=np.float32)))
        obs, state, r, d = step_jit(state, act)
        score_acc += float(r)
        prev_c = jnp.zeros_like(cobs) if bool(d) else cobs
        if bool(d):
            obs, state = reset_fn(jrandom.PRNGKey(200 + pre_t))
            score_acc = 0.0

    for t in range(NUM_FRAMES):
        img = np.asarray(render_jit(state), dtype=np.uint8)
        rgbs.append(img)

        pi_b, pi_n, pi_l, beta, b_react, wc, cobs = infer_step(obs, prev_c)
        pi_b_np = np.asarray(pi_b, dtype=np.float32)
        pi_n_np = np.asarray(pi_n, dtype=np.float32)
        pi_l_np = np.asarray(pi_l, dtype=np.float32)
        wc_np = np.asarray(wc, dtype=np.float32)

        act = int(np.argmax(pi_b_np))
        act_n = int(np.argmax(pi_n_np))
        act_l = int(np.argmax(pi_l_np))
        al = act_name_map.get(act, f"A{act}")
        al_n = act_name_map.get(act_n, f"A{act_n}")
        al_l = act_name_map.get(act_l, f"A{act_l}")

        action_usage_neural[al_n] = action_usage_neural.get(al_n, 0) + 1
        action_usage_logic[al_l] = action_usage_logic.get(al_l, 0) + 1

        # Top 4 firing logic clauses
        top_c_idx = np.argsort(-wc_np)[:4]
        top_clauses = [[int(i), round(float(wc_np[i]), 3)] for i in top_c_idx]

        # Compact top-5 action probs for blended, neural, logic
        top_acts = np.argsort(-pi_b_np)[:5]
        probs_b = [[act_name_map.get(int(a), f"A{a}"), round(float(pi_b_np[a]), 2)] for a in top_acts]

        frames_meta.append({
            "t": t,
            "sc": round(score_acc, 1),
            "al": al,
            "aln": al_n,
            "all": al_l,
            "b": round(float(beta), 3),
            "br": round(float(b_react), 2),
            "mn": round(float(np.max(pi_n_np)), 3),
            "ml": round(float(np.max(pi_l_np)), 3),
            "pb": probs_b,
            "tc": top_clauses,
        })

        obs, state, r, d = step_jit(state, act)
        score_acc += float(r)
        prev_c = jnp.zeros_like(cobs) if bool(d) else cobs
        if bool(d):
            obs, state = reset_fn(jrandom.PRNGKey(200 + t))
            score_acc = 0.0

    # Save 16x16 lossless WebP sheet
    h, w, _ = rgbs[0].shape
    canvas = np.zeros((SHEET_ROWS * h, SHEET_COLS * w, 3), dtype=np.uint8)
    for i, fr in enumerate(rgbs):
        r = i // SHEET_COLS
        c = i % SHEET_COLS
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = fr
    fname = f"{game_id}_s0.webp"
    out_webp = os.path.join(OUT_DIR, fname)
    Image.fromarray(canvas, mode="RGB").save(out_webp, format="WEBP", lossless=True, quality=100, method=4)
    w_kb = os.path.getsize(out_webp) / 1024.0

    bundle = {
        "id": game_id,
        "name": spec.display,
        "w": w,
        "h": h,
        "fps": 12,
        "mean": res_entry["blendrl_mean"],
        "std": res_entry["blendrl_std"],
        "betaMean": res_entry["beta_mean"],
        "betaReact": res_entry["beta_reactive"],
        "betaCalm": res_entry["beta_calm"],
        "blendWeights": res_entry["blend_weights"],
        "blendRules": blend_cfg,
        "clauses": [
            {"head": c["head"], "text": c["text"], "act": c["act_name"], "w": w_sig[i]}
            for i, c in enumerate(clauses)
        ],
        "actionDist": {
            "neural": sorted(action_usage_neural.items(), key=lambda kv: -kv[1])[:5],
            "logic": sorted(action_usage_logic.items(), key=lambda kv: -kv[1])[:5],
        },
        "sheets": {
            "cols": SHEET_COLS,
            "rows": SHEET_ROWS,
            "perSheet": FRAMES_PER_SHEET,
            "urls": [f"/data/blendrl_fig1/{fname}"],
        },
        "tracks": {
            "blendrl": {"frames": frames_meta},
        },
    }
    out_json = os.path.join(OUT_DIR, f"{game_id}.json")
    with open(out_json, "w") as f:
        json.dump(bundle, f, separators=(",", ":"))
    j_kb = os.path.getsize(out_json) / 1024.0
    print(
        f"  ✓ {game_id:17s} | 256f | webp={w_kb:5.1f}KB json={j_kb:5.1f}KB | "
        f"beta={res_entry['beta_mean']:.2f} (r={res_entry['beta_reactive']:.2f}, c={res_entry['beta_calm']:.2f})",
        flush=True,
    )
    return w_kb, j_kb


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=str, default="")
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(RESULTS_JSON) as f:
        res = json.load(f)
    target_games = [g.strip() for g in args.games.split(",") if g.strip()] if args.games else list(JAX15_ORDER)
    t0 = time.perf_counter()
    tot_w, tot_j = 0.0, 0.0
    for g in target_games:
        if g not in res:
            continue
        wkb, jkb = export_game(g, res[g])
        tot_w += wkb
        tot_j += jkb
    print(f"Exported BlendRL Figure 1 scenes in {time.perf_counter() - t0:.1f}s | WebP={tot_w/1024:.2f}MB JSON={tot_j/1024:.2f}MB")


if __name__ == "__main__":
    main()
