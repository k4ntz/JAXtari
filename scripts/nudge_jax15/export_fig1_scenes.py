#!/usr/bin/env python3
"""Export 512-frame live trained pure-JAX NUDGE rollouts for all 15 JAXAtari-15 games
plus Asterix* (16 games total) using compact 16x16 lossless WebP sprite sheets.

Each game produces:
  - `<game>_s0.webp` (2560x3360 lossless WebP, frames 0..255)
  - `<game>_s1.webp` (2560x3360 lossless WebP, frames 256..511)
  - `<game>.json` (per-frame action probs, rule firing valuations, exact jax.grad
    input-atom attributions, and compact relational arrow object coordinates)

Every sheet stays well below 4096x4096 so it decodes reliably on iOS Safari,
Android Chrome, and desktop browsers with 0ms random-access scrubbing.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
from PIL import Image

import jaxatari
from jaxatari.animation import extract_semantic_objects

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nudge_jax15.functors import compile_clause_action_map, logic_policy_forward
from nudge_jax15.game_specs import JAX15_ORDER, JAX15_SPECS
from nudge_jax15.trainer import make_fs4_fns
from train_nudge_jaxatari import (
    ASTERIX_ATOM_NAMES,
    ASTERIX_CLAUSE_SPECS,
    asterix_extract_atoms,
    asterix_logic_forward,
)


RESULTS_JSON = "/Users/kantoz/.gemini/antigravity-cli/brain/8874ac4a-2c5e-4451-b240-1080a2470d0d/scratch/nudge_jax15_final.json"
LEGACY_SCENES = "/Users/kantoz/Documents/k4ntz.github.io/public/data/nudge_atari_scenes.json"
OUT_DIR = "/Users/kantoz/Documents/k4ntz.github.io/public/data/nudge_fig1"

NUM_FRAMES = 512
SHEET_COLS = 16
SHEET_ROWS = 16
FRAMES_PER_SHEET = SHEET_COLS * SHEET_ROWS  # 256 -> 2 sheets for 512 frames

HUD_IGNORE_PREFIXES = (
    "score", "player_score", "enemy_score", "lives", "life", "oxygen",
    "fuel", "clock", "timer", "level", "stage", "wave", "round", "digit",
    "igloo_status", "temperature", "ammo", "shield_bar", "hud", "wall",
)


def save_webp_sheets(game_id: str, rgbs: List[np.ndarray]) -> Tuple[dict, float]:
    """Pack RGB frames into 16x16 (2560x3360) lossless WebP sprite sheets."""
    h, w, _ = rgbs[0].shape
    n = len(rgbs)
    n_sheets = (n + FRAMES_PER_SHEET - 1) // FRAMES_PER_SHEET
    urls = []
    total_kb = 0.0

    for s_idx in range(n_sheets):
        chunk = rgbs[s_idx * FRAMES_PER_SHEET : (s_idx + 1) * FRAMES_PER_SHEET]
        rows = (len(chunk) + SHEET_COLS - 1) // SHEET_COLS
        canvas = np.zeros((rows * h, SHEET_COLS * w, 3), dtype=np.uint8)
        for i, fr in enumerate(chunk):
            r = i // SHEET_COLS
            c = i % SHEET_COLS
            canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = fr

        fname = f"{game_id}_s{s_idx}.webp"
        out_p = os.path.join(OUT_DIR, fname)
        Image.fromarray(canvas, mode="RGB").save(out_p, format="WEBP", lossless=True, quality=100, method=4)
        total_kb += os.path.getsize(out_p) / 1024.0
        urls.append(f"/data/nudge_fig1/{fname}")

    return {"cols": SHEET_COLS, "rows": SHEET_ROWS, "perSheet": FRAMES_PER_SHEET, "urls": urls}, total_kb


def pick_relation_arrow(objs: Dict[str, List[int]], top_clause_head: str, top_val: float) -> Optional[dict]:
    player_key = None
    for cand in ("player", "chicken", "ship", "skier", "car"):
        if cand in objs and objs[cand][4] > 0:
            player_key = cand
            break
    if player_key is None:
        return None

    px = objs[player_key][0] + 0.5 * objs[player_key][2]
    py = objs[player_key][1] + 0.5 * objs[player_key][3]

    best_k = None
    best_d = 1e9
    for k, arr in objs.items():
        if k == player_key or arr[4] <= 0:
            continue
        kl = k.lower()
        if any(kl.startswith(p) for p in HUD_IGNORE_PREFIXES):
            continue
        x, y, w, h, _ = arr
        if y < 18 or (w >= 140 and h <= 16):
            continue
        cx, cy = x + 0.5 * w, y + 0.5 * h
        d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        if d < 3.0:
            continue
        if d < best_d:
            best_d = d
            best_k = k

    if best_k is None:
        return None

    short_lbl = top_clause_head.replace("(X)", "")
    return {
        "from": player_key,
        "to": best_k,
        "label": f"{short_lbl} ({top_val:.2f})",
    }


def export_jax15_game(game_id: str, saved_entry: dict, num_frames: int = NUM_FRAMES) -> float:
    t0 = time.perf_counter()
    spec = JAX15_SPECS[game_id]
    raw_env = jaxatari.make(game_id)
    reset_fn, step_fn = make_fs4_fns(raw_env, frame_skip=4)
    j_reset = jax.jit(reset_fn)
    j_step = jax.jit(step_fn)
    j_render = jax.jit(raw_env.render)

    act_mask = compile_clause_action_map(spec.clauses, spec.n_actions)
    W_arr = jnp.asarray(saved_entry["best_W"], dtype=jnp.float32)
    w_sig = jax.nn.sigmoid(W_arr)
    temp = 0.08

    @jax.jit
    def policy_step(obs):
        v0, _ = spec.extract_fn(obs)
        bodies = spec.bodies_fn(v0)
        logits, v_act, wc = logic_policy_forward(W_arr, bodies, act_mask, temp=temp)
        probs = jax.nn.softmax(logits)
        act = jnp.argmax(logits)
        return v0, bodies, v_act, wc, probs, act

    def grad_for_action(v0_in, act_idx):
        def fn(v):
            bodies = spec.bodies_fn(v)
            _, v_act, _ = logic_policy_forward(W_arr, bodies, act_mask, temp=temp)
            return v_act[act_idx]
        return jnp.abs(jax.grad(fn)(v0_in))

    j_grad = jax.jit(grad_for_action)

    act_name_map = {}
    for c in spec.clauses:
        act_name_map[int(c["act"])] = c["act_name"]
    display_acts = sorted(act_name_map.keys())
    if len(display_acts) > 6:
        scored = {}
        for i, c in enumerate(spec.clauses):
            a = int(c["act"])
            scored[a] = max(scored.get(a, -1.0), float(w_sig[i]))
        display_acts = sorted(sorted(scored, key=lambda a: -scored[a])[:6])

    # Run enough steps so we capture a rich, continuous 512-frame rollout
    warmup = 0 if game_id in ("montezumarevenge", "freeway", "skiing") else 8
    obs, st = j_reset(jrandom.PRNGKey(0))
    cum_score = 0.0
    rgbs: List[np.ndarray] = []
    frames_out: List[dict] = []

    for step_i in range(warmup + num_frames):
        v0, bodies, v_act, wc, probs, act = policy_step(obs)
        act_int = int(act)

        if step_i >= warmup:
            grads = j_grad(v0, jnp.int32(act_int))
            rgbs.append(np.asarray(j_render(st), dtype=np.uint8))

            raw_objs = extract_semantic_objects(obs)
            o_dict = {k: [int(v["x"]), int(v["y"]), int(v["w"]), int(v["h"]), int(v["active"])] for k, v in raw_objs.items()}

            rv = [round(float(x), 2) for x in np.asarray(wc)]
            tr = int(np.argmax(rv))
            top_head = spec.clauses[tr]["head"]
            rel = pick_relation_arrow(o_dict, top_head, rv[tr])
            compact_o = {}
            if rel:
                for rk in (rel["from"], rel["to"]):
                    if rk in o_dict:
                        compact_o[rk] = o_dict[rk]

            act_lbl = act_name_map.get(act_int, f"A{act_int}")
            a_disp_idx = display_acts.index(act_int) if act_int in display_acts else -1
            disp_probs = [round(float(probs[a]), 2) for a in display_acts]

            frames_out.append({
                "o": compact_o,
                "a": a_disp_idx,
                "al": act_lbl,
                "sc": int(round(cum_score)),
                "v0": [round(float(x), 2) for x in np.asarray(v0)],
                "probs": disp_probs,
                "grads": [round(float(x), 2) for x in np.asarray(grads)],
                "rv": rv,
                "tr": tr,
                "rel": rel,
            })

        obs, st, r, done = j_step(st, jnp.int32(act_int))
        cum_score += float(r)
        if bool(done):
            obs, st = j_reset(jrandom.PRNGKey(step_i + 13))
            cum_score = 0.0

    sheets_meta, webp_kb = save_webp_sheets(game_id, rgbs)
    rules_out = [
        {
            "id": c["id"],
            "head": c["head"],
            "act_name": c["act_name"],
            "w": round(float(w_sig[i]), 3),
            "text": c["text"],
        }
        for i, c in enumerate(spec.clauses)
    ]

    bundle = {
        "game": game_id,
        "name": spec.display,
        "cat": spec.category,
        "w": 160,
        "h": 210,
        "fps": 12,
        "trained": True,
        "eval_mean": round(float(saved_entry["nudge_mean"]), 2),
        "eval_std": round(float(saved_entry["nudge_std"]), 2),
        "atoms": list(spec.atom_names),
        "actions": [act_name_map[a] for a in display_acts],
        "rules": rules_out,
        "sheets": sheets_meta,
        "tracks": {"nudge": {"frames": frames_out}},
    }

    raw = json.dumps(bundle, separators=(",", ":"))
    out_path = os.path.join(OUT_DIR, f"{game_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(raw)

    json_kb = len(raw) / 1024.0
    dt = time.perf_counter() - t0
    sc_min = min(f["sc"] for f in frames_out)
    sc_max = max(f["sc"] for f in frames_out)
    print(
        f"  ✓ {game_id:17s} | {len(frames_out):3d}f | webp={webp_kb:5.1f}KB + json={json_kb:5.1f}KB "
        f"(tot={webp_kb+json_kb:5.1f}KB) | sc=[{sc_min}..{sc_max}] | {dt:.1f}s",
        flush=True,
    )
    return webp_kb + json_kb


def export_asterix_512(num_frames: int = NUM_FRAMES) -> float:
    t0 = time.perf_counter()
    legacy = json.load(open(LEGACY_SCENES, "r", encoding="utf-8"))
    ax_old = legacy["games"]["asterix"]
    # Invert saved sigmoid weights w -> log-weights W
    w_list = [max(1e-4, min(1.0 - 1e-4, float(r["w"]))) for r in ax_old["rules"]]
    W_arr = jnp.asarray([math.log(w / (1.0 - w)) for w in w_list], dtype=jnp.float32)

    raw_env = jaxatari.make("asterix")
    reset_fn, step_fn = make_fs4_fns(raw_env, frame_skip=4)
    j_reset = jax.jit(reset_fn)
    j_step = jax.jit(step_fn)
    j_render = jax.jit(raw_env.render)
    ax_acts = ["NOOP", "UP", "RIGHT", "LEFT", "DOWN"]

    @jax.jit
    def policy_step(obs):
        v0, _ = asterix_extract_atoms(obs)
        logits, v_act, wc = asterix_logic_forward(W_arr, v0, temp=0.08)
        probs = jax.nn.softmax(logits)
        act = jnp.argmax(logits)
        return v0, v_act, wc, probs, act

    def grad_for_action(v0_in, act_idx):
        def fn(v):
            _, v_act, _ = asterix_logic_forward(W_arr, v, temp=0.08)
            return v_act[act_idx]
        return jnp.abs(jax.grad(fn)(v0_in))

    j_grad = jax.jit(grad_for_action)

    warmup = 16
    obs, st = j_reset(jrandom.PRNGKey(2))
    cum_score = 0.0
    rgbs: List[np.ndarray] = []
    frames_out: List[dict] = []

    for step_i in range(warmup + num_frames):
        v0, v_act, wc, probs, act = policy_step(obs)
        act_int = int(act)

        if step_i >= warmup:
            grads = j_grad(v0, jnp.int32(act_int))
            rgbs.append(np.asarray(j_render(st), dtype=np.uint8))

            raw_objs = extract_semantic_objects(obs)
            o_dict = {k: [int(v["x"]), int(v["y"]), int(v["w"]), int(v["h"]), int(v["active"])] for k, v in raw_objs.items()}
            rv = [round(float(x), 2) for x in np.asarray(wc)]
            tr = int(np.argmax(rv))
            top_head = ASTERIX_CLAUSE_SPECS[tr]["text"].split(":-")[0].strip()
            rel = pick_relation_arrow(o_dict, top_head, rv[tr])
            compact_o = {}
            if rel:
                for rk in (rel["from"], rel["to"]):
                    if rk in o_dict:
                        compact_o[rk] = o_dict[rk]

            frames_out.append({
                "o": compact_o,
                "a": act_int,
                "al": ax_acts[act_int],
                "sc": int(round(cum_score)),
                "v0": [round(float(x), 2) for x in np.asarray(v0)],
                "probs": [round(float(p), 2) for p in np.asarray(probs)],
                "grads": [round(float(x), 2) for x in np.asarray(grads)],
                "rv": rv,
                "tr": tr,
                "rel": rel,
            })

        obs, st, r, done = j_step(st, jnp.int32(act_int))
        cum_score += float(r)
        if bool(done):
            obs, st = j_reset(jrandom.PRNGKey(step_i + 19))
            cum_score = 0.0

    sheets_meta, webp_kb = save_webp_sheets("asterix", rgbs)
    bundle = {
        "game": "asterix",
        "name": "Asterix*",
        "cat": "Paper Atari",
        "w": 160,
        "h": 210,
        "fps": 12,
        "trained": True,
        "eval_mean": ax_old.get("eval_mean", 1633.33),
        "eval_std": ax_old.get("eval_std", 1389.98),
        "atoms": ASTERIX_ATOM_NAMES,
        "actions": ax_acts,
        "rules": ax_old["rules"],
        "sheets": sheets_meta,
        "tracks": {"nudge": {"frames": frames_out}},
    }

    raw = json.dumps(bundle, separators=(",", ":"))
    out_path = os.path.join(OUT_DIR, "asterix.json")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(raw)

    json_kb = len(raw) / 1024.0
    dt = time.perf_counter() - t0
    sc_min = min(f["sc"] for f in frames_out)
    sc_max = max(f["sc"] for f in frames_out)
    print(
        f"  ✓ {'asterix':17s} | {len(frames_out):3d}f | webp={webp_kb:5.1f}KB + json={json_kb:5.1f}KB "
        f"(tot={webp_kb+json_kb:5.1f}KB) | sc=[{sc_min}..{sc_max}] | {dt:.1f}s",
        flush=True,
    )
    return webp_kb + json_kb


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        results = json.load(f)

    total_kb = 0.0
    print(f"Exporting {NUM_FRAMES}-frame WebP sprite-sheet NUDGE Figure 1 scenes -> {OUT_DIR}", flush=True)
    total_kb += export_asterix_512(NUM_FRAMES)
    for g in JAX15_ORDER:
        total_kb += export_jax15_game(g, results[g], num_frames=NUM_FRAMES)

    print(f"\nDONE! Total across all 16 games (512 frames each): {total_kb/1024:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
