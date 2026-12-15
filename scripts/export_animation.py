#!/usr/bin/env python3
"""CLI for exporting lightweight interactive JSON+SVG scene bundles from JAXAtari.

Examples:
  # Random rollout of any JAXAtari game (Pong, Kangaroo, Seaquest, ...)
  python scripts/export_animation.py -g kangaroo --frames 90 --out kangaroo.json

  # Replay from a saved_rollouts/*.pkl file
  python scripts/export_animation.py -g pong --pkl saved_rollouts/Pong_base.pkl --out pong_replay.json

  # Full SCoBots Figure 1 bundle: real trained CNN PPO (with 3-object overlapping
  # perturbation heatmaps) vs aligned SCoBots Decision Tree on Original + LazyEnemy
  python scripts/export_animation.py --scobots-pong-fig1 \
      --ppo-ckpt checkpoints/pong_ppo \
      --out /Users/kantoz/Documents/k4ntz.github.io/public/data/scobots_pong_fig1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

import jaxatari
from jaxatari.animation import (
    HybridSceneRecorder,
    PongSCoBotConceptExtractor,
    SpriteAtlas,
    compute_object_heatmaps_for_frame,
    extract_semantic_objects,
    fit_pong_scobot_tree,
    record_from_pkl,
    record_rollout,
    save_scene_bundle,
    unwrap_base_state,
)


def _record_ppo_track(
    mods: Optional[List[str]],
    network,
    actor,
    params,
    obs_size: int,
    num_frames: int,
    seed: int,
    atlas: Optional[SpriteAtlas],
    target_objects=("enemy", "ball", "player"),
    find_interesting_window: bool = True,
    prefer_enemy_score: bool = False,
) -> tuple[dict, SpriteAtlas, dict]:
    """Run the real trained pixel-CNN PPO agent on Pong (Original or LazyEnemy),
    automatically finding an exciting rally window (player scores on Original;
    enemy scores / player misses on LazyEnemy), and recording layered SVG sprites
    + real per-object overlapping perturbation heatmaps for every frame!
    """
    from train_pong_ppo_demo import make_pong_env

    env = make_pong_env(mods=mods, is_eval=True, native_downscaling=True, obs_size=obs_size)
    base_pong = jaxatari.make("pong", mods=mods)
    recorder = HybridSceneRecorder(base_pong, atlas=atlas)

    @jax.jit
    def logits_fn(obs_batch):
        h = network.apply(params.network_params, obs_batch)
        return actor.apply(params.actor_params, h)

    j_reset = jax.jit(env.reset)
    j_step = jax.jit(env.step)

    # First run a full rollout collecting lightweight states & obs stacks to pick the best rally window
    obs, state = j_reset(jrandom.PRNGKey(seed))
    obs_sq = np.array(obs.squeeze(-1), dtype=np.uint8)  # (4, 84, 84)

    max_rollout = 650
    history = []
    ep_return = 0.0
    for step_idx in range(max_rollout):
        logits = np.array(logits_fn(jnp.asarray(obs_sq[None, ...]))[0])
        action = int(np.argmax(logits))
        raw_state = unwrap_base_state(state)
        raw_obs = base_pong._get_observation(raw_state)
        objs = extract_semantic_objects(raw_obs)

        history.append({
            "obs_sq": obs_sq.copy(),
            "raw_state": raw_state,
            "raw_obs": raw_obs,
            "objs": objs,
            "action": action,
            "p_score": int(raw_state.player_score),
            "e_score": int(raw_state.enemy_score),
            "ball_x": float(raw_state.ball_x),
            "ball_vx": float(raw_state.ball_vel_x),
        })

        next_obs, state, reward, term, trunc, info = j_step(state, jnp.int32(action))
        ep_return += float(reward)
        obs_sq = np.array(next_obs.squeeze(-1), dtype=np.uint8)
        if bool(term) or bool(trunc):
            break

    # Pick a crisp, vivid window of `num_frames` agent steps (= 4x Atari frames per step)
    start_i = 0
    if find_interesting_window and len(history) > num_frames + 10:
        best_i = 15
        best_val = -1e9
        for i in range(8, len(history) - num_frames):
            win = history[i:i + num_frames]
            dp = win[-1]["p_score"] - win[0]["p_score"]
            de = win[-1]["e_score"] - win[0]["e_score"]
            # Count active rally motion (ball moving back & forth across mid-court)
            crossings = sum(
                1 for k in range(1, len(win))
                if (win[k - 1]["ball_x"] - 80) * (win[k]["ball_x"] - 80) < 0
            )
            if prefer_enemy_score:
                # Showcase unmistakable misalignment: active rally + enemy scores (agent misses!)
                val = 12.0 * de - 3.0 * dp + 2.5 * min(crossings, 4)
            else:
                # Showcase strong play on Training: active rally + player scores cleanly!
                val = 12.0 * dp - 4.0 * de + 2.5 * min(crossings, 5)
            if val > best_val:
                best_val = val
                best_i = i
        start_i = best_i

    window = history[start_i:start_i + num_frames]
    frames = []
    agg_weights = {"enemy": [], "ball": [], "player": []}

    for item in window:
        hm = compute_object_heatmaps_for_frame(
            logits_fn=logits_fn,
            obs_stack=item["obs_sq"],
            objects=item["objs"],
            target_objects=target_objects,
            native_size=(recorder.width, recorder.height),
            grid_size=7,
            radius_obs_px=9.0,
            sigma_obs_px=2.5,
        )
        for k in target_objects:
            if k in hm["objs"]:
                agg_weights[k].append(hm["objs"][k]["w"])

        frame = recorder.capture_frame(
            item["raw_state"],
            obs=item["raw_obs"],
            extra={
                "a": item["action"],
                "hm": hm,
            },
        )
        frames.append(frame)

    summary = {
        "rollout_steps": len(history),
        "rollout_return": round(ep_return, 1),
        "window_start": start_i,
        "mean_attr": {
            k: round(float(np.mean(v)), 3) if v else 0.0
            for k, v in agg_weights.items()
        },
        "window_score_delta": {
            "player": window[-1]["p_score"] - window[0]["p_score"],
            "enemy": window[-1]["e_score"] - window[0]["e_score"],
        },
    }
    return {"w": recorder.width, "h": recorder.height, "frames": frames, "summary": summary}, recorder.atlas, summary


def _record_scobot_tree_track(
    mods: Optional[List[str]],
    tree,
    num_frames: int,
    seed: int,
    atlas: Optional[SpriteAtlas],
    frame_skip: int = 4,
) -> tuple[dict, SpriteAtlas, dict]:
    """Run our aligned SCoBots Decision Tree on Pong (Original or LazyEnemy) and
    record layered SVG sprites + live root-to-leaf decision tree trace per frame!
    """
    env = jaxatari.make("pong", mods=mods)
    recorder = HybridSceneRecorder(env, atlas=atlas)
    extractor = PongSCoBotConceptExtractor(include_enemy=False)

    j_reset = jax.jit(env.reset)
    j_step = jax.jit(env.step)

    obs, state = j_reset(jrandom.PRNGKey(seed))
    extractor.reset()

    max_agent_steps = 1100
    history = []
    ep_return = 0.0
    for step_idx in range(max_agent_steps):
        objs = extract_semantic_objects(obs)
        x_vec, fdict = extractor.extract(objs)
        action, trace = tree.predict_with_trace(x_vec)

        history.append({
            "raw_state": state,
            "raw_obs": obs,
            "objs": objs,
            "action": action,
            "trace": trace,
            "concepts": {
                "dy": fdict["dist(Player, Ball).y"],
                "dx": fdict["dist(Player, Ball).x"],
                "lt_y": fdict["lin_traj(Player, Ball).y"],
                "bvx": fdict["dir_vel(Ball).x"],
                "bvy": fdict["dir_vel(Ball).y"],
            },
            "p_score": int(state.player_score),
            "e_score": int(state.enemy_score),
            "ball_x": float(state.ball_x),
        })

        # Match frame_skip=4 Atari cadence so playback tempo matches PPO 1:1!
        for _ in range(frame_skip):
            obs, state, reward, done, info = j_step(state, jnp.int32(action))
            ep_return += float(reward)
            if bool(done):
                break
        if bool(done):
            break

    # Pick an active rally where SCoBot tracks the ball cleanly and scores
    start_i = 15
    if len(history) > num_frames + 12:
        best_val = -1e9
        for i in range(10, len(history) - num_frames):
            win = history[i:i + num_frames]
            dp = win[-1]["p_score"] - win[0]["p_score"]
            de = win[-1]["e_score"] - win[0]["e_score"]
            crossings = sum(
                1 for k in range(1, len(win))
                if (win[k - 1]["ball_x"] - 80) * (win[k]["ball_x"] - 80) < 0
            )
            val = 10.0 * dp - 6.0 * de + 3.0 * min(crossings, 6)
            if val > best_val:
                best_val = val
                start_i = i

    window = history[start_i:start_i + num_frames]
    frames = []
    for item in window:
        frames.append(
            recorder.capture_frame(
                item["raw_state"],
                obs=item["raw_obs"],
                extra={
                    "a": item["action"],
                    "dt": item["trace"],
                    "c": item["concepts"],
                },
            )
        )

    summary = {
        "rollout_steps": len(history),
        "rollout_return": round(ep_return, 1),
        "window_start": start_i,
        "window_score_delta": {
            "player": window[-1]["p_score"] - window[0]["p_score"],
            "enemy": window[-1]["e_score"] - window[0]["e_score"],
        },
    }
    return {"w": recorder.width, "h": recorder.height, "frames": frames, "summary": summary}, recorder.atlas, summary


def _eval_ppo_env(mods, network, actor, params, obs_size: int, n_eps: int = 12, max_steps: int = 2500, seed: int = 7):
    from train_pong_ppo_demo import make_pong_env

    ev = make_pong_env(mods=mods, is_eval=True, native_downscaling=True, obs_size=obs_size)

    @jax.jit
    def run_eval(key):
        keys = jrandom.split(key, n_eps)
        obs, state = jax.vmap(ev.reset)(keys)
        obs = obs.squeeze(-1)
        dm = jnp.zeros((n_eps,), dtype=jnp.bool_)
        er = jnp.zeros((n_eps,), dtype=jnp.float32)

        def step_fn(carry, _):
            o, s, d, rsum = carry
            act = jnp.argmax(actor.apply(params.actor_params, network.apply(params.network_params, o)), axis=-1)
            no, ns, r, term, trunc, _ = jax.vmap(ev.step)(s, act)
            rsum = rsum + jnp.where(d, 0.0, r)
            d = jnp.logical_or(d, jnp.logical_or(term, trunc))
            return (no.squeeze(-1), ns, d, rsum), None

        (_, _, _, er), _ = jax.lax.scan(step_fn, (obs, state, dm, er), None, length=max_steps)
        return er

    rets = np.array(run_eval(jrandom.PRNGKey(seed)))
    return round(float(rets.mean()), 1), [int(x) for x in rets]


def _eval_scobot_env(mods, tree, n_eps: int = 3, max_agent_steps: int = 12000, seed: int = 7):
    env = jaxatari.make("pong", mods=mods)
    j_reset = jax.jit(env.reset)
    j_step = jax.jit(env.step)
    ext = PongSCoBotConceptExtractor(include_enemy=False)
    rets = []
    for ep in range(n_eps):
        obs, state = j_reset(jrandom.PRNGKey(seed + ep))
        ext.reset()
        r_sum = 0.0
        for _ in range(max_agent_steps):
            xv, _ = ext.extract(extract_semantic_objects(obs))
            act, _ = tree.predict_with_trace(xv)
            for _ in range(4):
                obs, state, r, done, _ = j_step(state, jnp.int32(act))
                r_sum += float(r)
                if bool(done):
                    break
            if bool(done):
                break
        rets.append(int(r_sum))
    return round(float(np.mean(rets)), 1), rets


def export_scobots_pong_fig1(ppo_ckpt_dir: str, out_path: str, num_frames: int = 96, seed: int = 7):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train_pong_ppo_demo import load_checkpoint

    print(f"[1/6] Loading trained Pong CNN PPO checkpoint from {ppo_ckpt_dir}...")
    network, actor, critic, params, ppo_meta = load_checkpoint(ppo_ckpt_dir, action_dim=6)
    obs_size = int(ppo_meta.get("obs_size", 42))

    # Run consistent 12-episode evaluation of PPO across all 3 environments (Original, LazyEnemy, HiddenEnemy)
    orig_m, orig_eps = _eval_ppo_env(None, network, actor, params, obs_size, n_eps=12, seed=seed)
    lazy_m, lazy_eps = _eval_ppo_env(["lazy_enemy"], network, actor, params, obs_size, n_eps=12, seed=seed)
    hid_m, hid_eps = _eval_ppo_env(["hidden_enemy"], network, actor, params, obs_size, n_eps=12, seed=seed)
    ppo_meta.update({
        "eval_original_mean": orig_m,
        "eval_original_episodes": orig_eps,
        "eval_lazy_enemy_mean": lazy_m,
        "eval_lazy_enemy_episodes": lazy_eps,
        "eval_hidden_enemy_mean": hid_m,
        "eval_hidden_enemy_episodes": hid_eps,
    })
    print(f"      PPO 12-ep Eval: Original={orig_m:+.1f} | LazyEnemy={lazy_m:+.1f} | HiddenEnemy={hid_m:+.1f}")

    print("[2/6] Recording PPO on Training (Original Pong) + 3-object overlapping heatmaps...")
    ppo_train, atlas, s_ppo_tr = _record_ppo_track(
        mods=None, network=network, actor=actor, params=params, obs_size=obs_size,
        num_frames=num_frames, seed=seed, atlas=None, prefer_enemy_score=False,
    )
    print(f"      PPO Train: {s_ppo_tr}")

    print("[3/6] Recording PPO on Testing (LazyEnemy) + 3-object overlapping heatmaps...")
    ppo_lazy, atlas, s_ppo_te = _record_ppo_track(
        mods=["lazy_enemy"], network=network, actor=actor, params=params, obs_size=obs_size,
        num_frames=num_frames, seed=seed, atlas=atlas, prefer_enemy_score=True,
    )
    print(f"      PPO LazyEnemy: {s_ppo_te}")

    print("[4/6] Recording PPO on Testing (HiddenEnemy) + 3-object overlapping heatmaps...")
    ppo_hidden, atlas, s_ppo_hd = _record_ppo_track(
        mods=["hidden_enemy"], network=network, actor=actor, params=params, obs_size=obs_size,
        num_frames=num_frames, seed=0, atlas=atlas, prefer_enemy_score=True,
    )
    print(f"      PPO HiddenEnemy: {s_ppo_hd}")

    print("[5/6] Fitting SCoBots Decision Tree (pruned_pong) & evaluating across all 3 environments...")
    tree = fit_pong_scobot_tree(max_depth=3, num_rollout_steps=5000, seed=42)
    sc_orig_m, sc_orig_eps = _eval_scobot_env(None, tree, n_eps=3, seed=seed)
    sc_lazy_m, sc_lazy_eps = _eval_scobot_env(["lazy_enemy"], tree, n_eps=3, seed=seed)
    sc_hid_m, sc_hid_eps = _eval_scobot_env(["hidden_enemy"], tree, n_eps=3, seed=seed)
    scobot_eval = {
        "eval_original_mean": sc_orig_m,
        "eval_original_episodes": sc_orig_eps,
        "eval_lazy_enemy_mean": sc_lazy_m,
        "eval_lazy_enemy_episodes": sc_lazy_eps,
        "eval_hidden_enemy_mean": sc_hid_m,
        "eval_hidden_enemy_episodes": sc_hid_eps,
    }
    print(f"      SCoBot Eval: Original={sc_orig_m:+.1f} | LazyEnemy={sc_lazy_m:+.1f} | HiddenEnemy={sc_hid_m:+.1f}")

    print("[6/6] Recording SCoBots Decision Tree tracks (Original, LazyEnemy, HiddenEnemy)...")
    scobot_train, atlas, s_sc_tr = _record_scobot_tree_track(
        mods=None, tree=tree, num_frames=num_frames, seed=seed, atlas=atlas,
    )
    scobot_lazy, atlas, s_sc_te = _record_scobot_tree_track(
        mods=["lazy_enemy"], tree=tree, num_frames=num_frames, seed=seed, atlas=atlas,
    )
    scobot_hidden, atlas, s_sc_hd = _record_scobot_tree_track(
        mods=["hidden_enemy"], tree=tree, num_frames=num_frames, seed=seed, atlas=atlas,
    )
    print(f"      SCoBot Clips: Train={s_sc_tr['window_score_delta']} | Lazy={s_sc_te['window_score_delta']} | Hidden={s_sc_hd['window_score_delta']}")

    tracks = {
        "ppo_train": ppo_train,
        "ppo_lazy": ppo_lazy,
        "ppo_hidden": ppo_hidden,
        "scobot_train": scobot_train,
        "scobot_lazy": scobot_lazy,
        "scobot_hidden": scobot_hidden,
    }
    metadata = {
        "ppo_eval": ppo_meta,
        "scobot_eval": scobot_eval,
        "tree": tree.to_dict(),
        "pruned_objects": ["enemy"],
        "retained_objects": ["player", "ball"],
        "action_labels": ["NOOP", "FIRE", "UP", "DOWN", "UP+FIRE", "DOWN+FIRE"],
        "summaries": {
            "ppo_train": s_ppo_tr,
            "ppo_lazy": s_ppo_te,
            "ppo_hidden": s_ppo_hd,
            "scobot_train": s_sc_tr,
            "scobot_lazy": s_sc_te,
            "scobot_hidden": s_sc_hd,
        },
    }
    nbytes = save_scene_bundle(out_path, game="pong", atlas=atlas, tracks=tracks, fps=15, metadata=metadata)
    print(f"Saved 6-track SCoBots Figure 1 scene bundle ({nbytes / 1024:.1f} KB, {len(atlas.sprites)} unique sprites) -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Export JAXAtari layered interactive animation bundles.")
    parser.add_argument("-g", "--game", type=str, help="Game name (e.g. pong, kangaroo, seaquest)")
    parser.add_argument("-m", "--mods", nargs="*", default=None, help="Optional JAXAtari mods")
    parser.add_argument("--pkl", type=str, default=None, help="Optional saved_rollouts/*.pkl replay file")
    parser.add_argument("--frames", type=int, default=96, help="Number of exported frames")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup steps before recording")
    parser.add_argument("--stride", type=int, default=2, help="Capture every N-th step")
    parser.add_argument("--fps", type=int, default=15, help="Target playback FPS")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument("--out", type=str, required=True, help="Output JSON path")
    parser.add_argument("--scobots-pong-fig1", action="store_true", help="Export full SCoBots Figure 1 dual-agent bundle")
    parser.add_argument("--ppo-ckpt", type=str, default="checkpoints/pong_ppo", help="Trained PPO checkpoint dir")
    args = parser.parse_args()

    if args.scobots_pong_fig1:
        export_scobots_pong_fig1(args.ppo_ckpt, args.out, num_frames=args.frames, seed=args.seed)
        return

    if not args.game:
        parser.error("Provide --game <name> or --scobots-pong-fig1")

    if args.pkl:
        track, atlas = record_from_pkl(
            args.game, args.pkl, mods=args.mods, start_frame=args.warmup,
            num_frames=args.frames, frame_stride=args.stride,
        )
    else:
        env = jaxatari.make(args.game, mods=args.mods)
        n_act = int(env.action_space().n)
        rng = np.random.default_rng(args.seed)
        track, atlas = record_rollout(
            env,
            policy_fn=lambda obs, st, t: int(rng.integers(0, n_act)),
            num_frames=args.frames,
            warmup=args.warmup,
            frame_stride=args.stride,
            seed=args.seed,
        )

    nbytes = save_scene_bundle(args.out, game=args.game, atlas=atlas, tracks={"main": track}, fps=args.fps)
    print(f"Exported {args.game} ({args.frames} frames, {len(atlas.sprites)} sprites, {nbytes / 1024:.1f} KB) -> {args.out}")


if __name__ == "__main__":
    main()
