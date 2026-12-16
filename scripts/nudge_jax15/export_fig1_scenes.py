#!/usr/bin/env python3
"""Export live trained pure-JAX NUDGE rollouts for all 15 JAXAtari-15 games (+ Asterix)
as compact per-game JSON scene bundles for Figure 1 of the NUDGE blog post.

Each bundle includes:
  - Pixel-perfect palette-indexed PNG frames from JAXAtari's native `env.render(state)`
  - Semantic object bounding boxes `o` + live relational arrow `rel`
  - Exact PPO-learned Prolog clauses & weights (`rules`) from `nudge_jax15_final.json`
  - Per-frame live rule firing valuations (`rv`, `tr`)
  - Exact live `jax.grad` input-atom attributions (`grads` = |∂v_A / ∂v^(0)|) & `v0`
  - Live action probability distribution (`probs`, `a`, `al`)
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from typing import Dict, List, Optional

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


RESULTS_JSON = "/Users/kantoz/.gemini/antigravity-cli/brain/8874ac4a-2c5e-4451-b240-1080a2470d0d/scratch/nudge_jax15_final.json"
LEGACY_SCENES = "/Users/kantoz/Documents/k4ntz.github.io/public/data/nudge_atari_scenes.json"
OUT_DIR = "/Users/kantoz/Documents/k4ntz.github.io/public/data/nudge_fig1"

HUD_IGNORE_PREFIXES = (
    "score", "player_score", "enemy_score", "lives", "life", "oxygen",
    "fuel", "clock", "timer", "level", "stage", "wave", "round", "digit",
    "igloo_status", "temperature", "ammo", "shield_bar", "hud", "wall",
)


def rgb_to_data_url(rgb: np.ndarray) -> str:
    img = Image.fromarray(rgb, mode="RGB").convert("P", palette=Image.ADAPTIVE, colors=32)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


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
        if y < 18 or (w >= 140 and h <= 16):  # skip full-width bars / HUD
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


def export_one_game(game_id: str, saved_entry: dict, num_frames: int = 64) -> dict:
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

    # Map display actions (unique actions used by clauses, preserving natural order, max 6)
    act_name_map = {}
    for c in spec.clauses:
        act_name_map[int(c["act"])] = c["act_name"]
    display_acts = sorted(act_name_map.keys())
    if len(display_acts) > 6:
        # Keep top-weighted distinct actions
        scored = {}
        for i, c in enumerate(spec.clauses):
            a = int(c["act"])
            scored[a] = max(scored.get(a, -1.0), float(w_sig[i]))
        display_acts = sorted(sorted(scored, key=lambda a: -scored[a])[:6])

    # Run a generous rollout to pick the most vivid, scoring/active 64-frame window
    max_rollout = 480 if game_id in ("montezumarevenge", "frostbite", "kangaroo", "pong", "breakout") else 320
    obs, st = j_reset(jrandom.PRNGKey(0))
    history = []
    cum_score = 0.0
    for step_i in range(max_rollout):
        v0, bodies, v_act, wc, probs, act = policy_step(obs)
        act_int = int(act)
        grads = j_grad(v0, jnp.int32(act_int))

        history.append({
            "st": st,
            "obs": obs,
            "act": act_int,
            "score": float(cum_score),
            "v0": np.asarray(v0, dtype=np.float32),
            "wc": np.asarray(wc, dtype=np.float32),
            "probs": np.asarray(probs, dtype=np.float32),
            "grads": np.asarray(grads, dtype=np.float32),
        })
        obs, st, r, done = j_step(st, jnp.int32(act_int))
        cum_score += float(r)
        if bool(done):
            if len(history) >= num_frames + 10:
                break
            obs, st = j_reset(jrandom.PRNGKey(step_i + 7))

    # Choose best 64-frame window (high score change + diverse firing clauses)
    if len(history) <= num_frames:
        start_i = 0
    else:
        best_i = 0
        best_metric = -1e18
        skip_init = 2 if game_id in ("montezumarevenge", "freeway", "skiing") else 12
        for i in range(min(skip_init, len(history) - num_frames), len(history) - num_frames + 1, 2):
            win = history[i:i + num_frames]
            d_score = win[-1]["score"] - win[0]["score"]
            # For Skiing (negative per-step timer), prefer active steering + early gates
            if game_id == "skiing":
                d_score = 0.0
            n_uniq_rules = len(set(int(np.argmax(h["wc"])) for h in win))
            n_uniq_acts = len(set(h["act"] for h in win))
            avg_grad = float(np.mean([np.max(h["grads"]) for h in win]))
            metric = d_score * 10.0 + n_uniq_rules * 8.0 + n_uniq_acts * 5.0 + avg_grad * 4.0
            if metric > best_metric:
                best_metric = metric
                best_i = i
        start_i = best_i

    chosen = history[start_i:start_i + num_frames]
    frames_out = []
    for h in chosen:
        rgb = np.asarray(j_render(h["st"]), dtype=np.uint8)
        img_uri = rgb_to_data_url(rgb)
        raw_objs = extract_semantic_objects(h["obs"])
        o_dict = {k: [int(v["x"]), int(v["y"]), int(v["w"]), int(v["h"]), int(v["active"])] for k, v in raw_objs.items()}

        rv = [round(float(x), 2) for x in h["wc"]]
        tr = int(np.argmax(rv))
        top_head = spec.clauses[tr]["head"]
        rel = pick_relation_arrow(o_dict, top_head, rv[tr])
        # Keep only the objects referenced by the relational arrow so pellet/block arrays don't bloat JSON
        compact_o = {}
        if rel:
            for rk in (rel["from"], rel["to"]):
                if rk in o_dict:
                    compact_o[rk] = o_dict[rk]

        act_int = h["act"]
        act_lbl = act_name_map.get(act_int, f"A{act_int}")
        if act_int in display_acts:
            a_disp_idx = display_acts.index(act_int)
        else:
            a_disp_idx = -1

        disp_probs = [round(float(h["probs"][a]), 2) for a in display_acts]
        sc_val = int(round(h["score"]))

        frames_out.append({
            "img": img_uri,
            "o": compact_o,
            "a": a_disp_idx,
            "al": act_lbl,
            "sc": sc_val,
            "v0": [round(float(x), 2) for x in h["v0"]],
            "probs": disp_probs,
            "grads": [round(float(x), 2) for x in h["grads"]],
            "rv": rv,
            "tr": tr,
            "rel": rel,
        })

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
        "tracks": {"nudge": {"frames": frames_out}},
    }

    raw = json.dumps(bundle, separators=(",", ":"))
    out_path = os.path.join(OUT_DIR, f"{game_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(raw)

    dt = time.perf_counter() - t0
    sc_min = min(f["sc"] for f in frames_out)
    sc_max = max(f["sc"] for f in frames_out)
    print(
        f"  ✓ {game_id:17s} | {len(frames_out):2d} frames | {len(raw)/1024:5.1f} KB | "
        f"clip_sc=[{sc_min}..{sc_max}] | rules={len(rules_out):2d} | atoms={len(spec.atom_names):2d} | {dt:.1f}s",
        flush=True,
    )
    return bundle


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        results = json.load(f)

    total_kb = 0.0
    print(f"Exporting all 15 JAXAtari-15 NUDGE Figure 1 scenes -> {OUT_DIR}", flush=True)
    for g in JAX15_ORDER:
        export_one_game(g, results[g], num_frames=64)
        total_kb += os.path.getsize(os.path.join(OUT_DIR, f"{g}.json")) / 1024.0

    # Also copy Asterix from the existing trained nudge_atari_scenes.json into OUT_DIR/asterix.json
    if os.path.exists(LEGACY_SCENES):
        legacy = json.load(open(LEGACY_SCENES, "r", encoding="utf-8"))
        ax = legacy.get("games", {}).get("asterix")
        if ax:
            ax["name"] = "Asterix*"
            ax["cat"] = "Paper Atari"
            raw_ax = json.dumps(ax, separators=(",", ":"))
            ax_path = os.path.join(OUT_DIR, "asterix.json")
            with open(ax_path, "w", encoding="utf-8") as f:
                f.write(raw_ax)
            kb = len(raw_ax) / 1024.0
            total_kb += kb
            print(f"  ✓ {'asterix':17s} | copied trained vector bundle ({kb:5.1f} KB)", flush=True)

    print(f"\nDONE! Total across 16 per-game lazy JSON bundles: {total_kb/1024:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
