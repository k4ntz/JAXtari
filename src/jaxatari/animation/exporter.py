"""Multi-source animation exporter for JAXAtari web scene bundles.

Supports:
  1. Recording any policy callable `(obs, raw_state, step) -> action` on any JAXAtari game/mod.
  2. Recording from existing `saved_rollouts/*.pkl` replay files.
  3. Synchronized multi-track counterfactual exports (e.g., Training vs LazyEnemy,
     Deep RL CNN PPO with real per-object overlapping heatmaps vs SCoBots Decision Tree).
"""
from __future__ import annotations

import json
import os
import pickle
from typing import Any, Callable, Dict, List, Optional, Sequence

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

import jaxatari
from jaxatari.animation.recorder import (
    HybridSceneRecorder,
    extract_semantic_objects,
    unwrap_base_env,
    unwrap_base_state,
)
from jaxatari.animation.svg_atlas import SpriteAtlas


def record_rollout(
    env,
    policy_fn: Callable[[Any, Any, int], int],
    num_frames: int = 120,
    warmup: int = 0,
    frame_stride: int = 2,
    seed: int = 42,
    initial_state: Any = None,
    atlas: Optional[SpriteAtlas] = None,
    per_frame_hook: Optional[Callable[[Any, Any, int, int, dict], dict]] = None,
) -> tuple[dict, SpriteAtlas]:
    """Record a single track of layered vector frames from `env` under `policy_fn`.

    Args:
        env: Any JAXAtari environment (raw or modded).
        policy_fn: Callable `(obs, state, step_idx) -> int` returning an action index.
        num_frames: Number of exported animation frames to capture.
        warmup: Steps to run before starting capture.
        frame_stride: Capture every `frame_stride`-th env step (default `2` for crisp 15–30fps clips).
        seed: PRNG seed for reset.
        initial_state: Optional explicit starting `EnvState` (enables exact counterfactual branching!).
        atlas: Optional shared `SpriteAtlas` across multiple tracks in one bundle.
        per_frame_hook: Optional callable `(obs, state, step_idx, action, objects) -> extra_dict`.

    Returns:
        `(track_dict, atlas)`
    """
    recorder = HybridSceneRecorder(env, atlas=atlas)
    j_reset = jax.jit(env.reset)
    j_step = jax.jit(env.step)

    key = jrandom.PRNGKey(seed)
    if initial_state is not None:
        state = initial_state
        with jax.disable_jit():
            obs = recorder.base_env._get_observation(unwrap_base_state(state))
    else:
        obs, state = j_reset(key)

    total_steps = warmup + num_frames * frame_stride
    frames: List[dict] = []

    for step_idx in range(total_steps):
        action = int(policy_fn(obs, state, step_idx))
        if step_idx >= warmup and (step_idx - warmup) % frame_stride == 0:
            raw_state = unwrap_base_state(state)
            objects = extract_semantic_objects(obs)
            extra = {"a": action}
            if per_frame_hook is not None:
                hook_data = per_frame_hook(obs, state, step_idx, action, objects)
                if hook_data:
                    extra.update(hook_data)
            frames.append(recorder.capture_frame(raw_state, obs=obs, extra=extra))
            if len(frames) >= num_frames:
                break

        obs, state, reward, done, info = j_step(state, jnp.int32(action))
        if bool(done):
            key, rk = jrandom.split(key)
            obs, state = j_reset(rk)

    track = {
        "w": recorder.width,
        "h": recorder.height,
        "frames": frames,
    }
    return track, recorder.atlas


def record_from_pkl(
    game: str,
    pkl_path: str,
    mods: Optional[Sequence[str]] = None,
    start_frame: int = 0,
    num_frames: int = 120,
    frame_stride: int = 2,
    atlas: Optional[SpriteAtlas] = None,
) -> tuple[dict, SpriteAtlas]:
    """Export an interactive layered scene track directly from a `saved_rollouts/*.pkl` file."""
    with open(pkl_path, "rb") as f:
        save_data = pickle.load(f)
    trajectory = save_data["trajectory"]

    env = jaxatari.make(game, mods=list(mods) if mods else None)
    recorder = HybridSceneRecorder(env, atlas=atlas)

    frames: List[dict] = []
    end_idx = min(len(trajectory), start_frame + num_frames * frame_stride)
    for idx in range(start_frame, end_idx, frame_stride):
        step_data = trajectory[idx]
        raw_state = unwrap_base_state(step_data["state"])
        action = int(step_data.get("action", 0))
        frames.append(recorder.capture_frame(raw_state, extra={"a": action}))

    return {"w": recorder.width, "h": recorder.height, "frames": frames}, recorder.atlas


def save_scene_bundle(
    output_path: str,
    game: str,
    atlas: SpriteAtlas,
    tracks: Dict[str, dict],
    fps: int = 15,
    metadata: Optional[dict] = None,
) -> int:
    """Write a compact, web-ready JSON scene bundle and return byte size."""
    first_track = next(iter(tracks.values()))
    bundle = {
        "v": 1,
        "game": game,
        "w": first_track["w"],
        "h": first_track["h"],
        "fps": fps,
        "atlas": atlas.to_dict(),
        "tracks": {
            k: {tk: tv for tk, tv in v.items() if tk not in ("w", "h")}
            for k, v in tracks.items()
        },
    }
    if metadata:
        bundle["meta"] = metadata

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    raw = json.dumps(bundle, separators=(",", ":"))
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(raw)
    return len(raw.encode("utf-8"))
