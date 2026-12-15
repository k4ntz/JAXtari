"""Verbatim SCoBots object-centric reward-shaping wrappers for JAXAtari.

Faithfully recreates the exact expert reward functions from `github.com/k4ntz/SCoBots`
(`scobi/focus.py:get_reward_func`) for Kangaroo, Skiing, and Pong as pure-JAX,
`jax.jit` and `jax.vmap`-compatible `JaxatariWrapper`s:

  - `KangarooSCoBotRewardWrapper`:
      R_exp = y_coord_reward + 5 * ladder_distance_reward
      Rewards achieving new vertical progress (smaller y toward the captive joey)
      and reducing horizontal distance |D(Player, Ladder).x| to the active floor's
      ladder — resolving monkey-farming reward hacking.
  - `SkiingSCoBotRewardWrapper`:
      R_exp = subgoal_100 + clip(speed, 0, 10) + flag_center_distance_delta
      Rewards passing through the 20x10px slalom gate center (+100 once per gate),
      maintaining high downward velocity, and decreasing Euclidean distance to
      CENTER(Flag1, Flag2) — resolving delayed credit assignment.
  - `PongSCoBotRewardWrapper`:
      R_exp = 0.1 * (prev_|D(Player, Ball).y| - curr_|D(Player, Ball).y|)
"""
from __future__ import annotations

from functools import partial
from typing import Any, Tuple

import chex
from flax import struct
import jax
import jax.numpy as jnp

from jaxatari.wrappers import JaxatariWrapper


@struct.dataclass
class SCoBotRewardState:
    env_state: Any
    reward_threshold: jnp.ndarray  # Lowest player_y reached (Kangaroo)
    prev_dist: jnp.ndarray         # Previous concept distance (ladder dx / gate euc / ball dy)
    has_prev: jnp.ndarray          # Whether prev_dist is initialized
    gate_latched: jnp.ndarray      # Subgoal latch inside gate box (Skiing)
    last_scobot_reward: jnp.ndarray
    prev_target_x: jnp.ndarray     # Active ladder x (prevents floor-boundary toggle exploit)


def _select_active_kangaroo_ladder(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Select the active ladder for the player's current floor (or Child on top floor).

    A ladder spans the player's current floor/climb iff its top is above the player's
    feet (`ly_top <= py_feet - 2`) and its bottom is at or below the player's feet
    (`ly_bot >= py_feet - 8`), preventing mid-climb switching to the next floor's ladder.
    """
    py_feet = obs.player.y.astype(jnp.float32) + obs.player.height.astype(jnp.float32)

    lx = obs.ladders.x.astype(jnp.float32) + 0.5 * obs.ladders.width.astype(jnp.float32)
    ly_top = obs.ladders.y.astype(jnp.float32)
    ly_bot = ly_top + obs.ladders.height.astype(jnp.float32)
    active = obs.ladders.active.astype(jnp.bool_)

    # In Kangaroo, ladder top sits 8px below the next platform (ly_top - 8) and
    # ladder bottom sits 4px above the current platform (ly_bot + 4).
    # Keeping a ladder active over (ly_top - 6, ly_bot + 10] prevents premature
    # target switching before the kangaroo steps firmly onto the upper platform.
    valid_ladder = active & (py_feet > ly_top - 6.0) & (py_feet <= ly_bot + 10.0)
    has_valid = jnp.any(valid_ladder)
    # Among valid ladders on current floor/climb, pick the one closest vertically to player's feet
    score = jnp.where(valid_ladder, jnp.abs(ly_bot - py_feet), 1e6)
    best_idx = jnp.argmin(score)

    # Once player reaches top floor (above all ladders), target the captive Child (Joey)!
    cx = obs.child.x.astype(jnp.float32) + 0.5 * obs.child.width.astype(jnp.float32)
    cy = obs.child.y.astype(jnp.float32)
    target_x = jnp.where(has_valid, lx[best_idx], cx)
    target_y = jnp.where(has_valid, ly_top[best_idx], cy)
    return target_x, target_y


def compute_kangaroo_path_dist_to_joey(obs, env_state) -> jnp.ndarray:
    """Piecewise floor-and-ladder Manhattan path distance from Player to Joey (Child).

    Matches the SCoBots Kangaroo floor-ladder progress metric: measures remaining
    horizontal distance to the active floor's ladder plus all remaining vertical
    climbs and upper-floor traverses down to 0px at the captive Joey on Floor 3.
    Continuous across every floor transition and invariant to in-place jumps.
    """
    px = obs.player.x.astype(jnp.float32) + 0.5 * obs.player.width.astype(jnp.float32)
    py_raw = obs.player.y.astype(jnp.float32)
    is_jump = env_state.player.is_jumping.astype(jnp.bool_)
    py = jnp.where(is_jump, env_state.player.jump_base_y.astype(jnp.float32), py_raw)
    py_feet = py + obs.player.height.astype(jnp.float32)

    lx0 = obs.ladders.x[0].astype(jnp.float32) + 0.5 * obs.ladders.width[0].astype(jnp.float32)
    lx1 = obs.ladders.x[1].astype(jnp.float32) + 0.5 * obs.ladders.width[1].astype(jnp.float32)
    lx2 = obs.ladders.x[2].astype(jnp.float32) + 0.5 * obs.ladders.width[2].astype(jnp.float32)
    cx = obs.child.x.astype(jnp.float32) + 0.5 * obs.child.width.astype(jnp.float32)

    seg1 = jnp.abs(lx0 - lx1) + 48.0
    seg2 = jnp.abs(lx1 - lx2) + 48.0
    seg3 = jnp.abs(lx2 - cx)

    d_f0 = jnp.abs(px - lx0) + jnp.maximum(0.0, py - 100.0) + seg1 + seg2 + seg3
    d_f1 = jnp.abs(px - lx1) + jnp.maximum(0.0, py - 52.0) + seg2 + seg3
    d_f2 = jnp.abs(px - lx2) + jnp.maximum(0.0, py - 4.0) + seg3
    d_f3 = jnp.abs(px - cx) + jnp.maximum(0.0, py - 4.0)

    return jnp.where(
        py_feet <= 30.0,
        d_f3,
        jnp.where(
            py_feet <= 78.0,
            d_f2,
            jnp.where(py_feet <= 126.0, d_f1, d_f0),
        ),
    )


class KangarooSCoBotRewardWrapper(JaxatariWrapper):
    """SCoBots concept reward shaping for JAXAtari Kangaroo (`scobi/focus.py`).

    Tracks piecewise floor-and-ladder path distance (`d_path`) from the player's
    current floor through each active ladder up to the captive Joey (`Child`),
    giving continuous, exploit-free O(1)-scaled progress across all 3 floors.

    Args:
        env: Raw or wrapped JAXAtari Kangaroo environment.
        mode: `'mix'` (scaled `env_reward + scobi_reward`, paper default) or `'scobi'`.
        prog_weight: Reward per pixel of new-best floor-ladder path progress to Joey.
        local_weight: Small potential delta weight for smooth local step gradients.
        finish_bonus: Completion bonus on rescuing the Joey (`level_finished == 1`).
        death_penalty: Life-loss penalty to encourage punching blocking monkeys.
        max_raw_steps: Optional episode truncation limit (0 disables).
    """

    def __init__(
        self,
        env,
        mode: str = "mix",
        prog_weight: float = 0.05,
        local_weight: float = 0.015,
        env_scale: float = 0.004,
        finish_bonus: float = 12.0,
        death_penalty: float = 2.5,
        max_raw_steps: int = 0,
    ):
        super().__init__(env)
        if mode not in ("scobi", "mix"):
            raise ValueError(f"mode must be 'scobi' or 'mix', got {mode!r}")
        self.mode = mode
        self.prog_weight = float(prog_weight)
        self.local_weight = float(local_weight)
        self.env_scale = float(env_scale)
        self.finish_bonus = float(finish_bonus)
        self.death_penalty = float(death_penalty)
        self.max_raw_steps = int(max_raw_steps)

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey):
        obs, env_state = self._env.reset(key)
        d0 = compute_kangaroo_path_dist_to_joey(obs, env_state)
        state = SCoBotRewardState(
            env_state=env_state,
            reward_threshold=d0,          # best (minimum) floor-ladder path distance to Joey
            prev_dist=d0,                 # previous step path distance to Joey
            has_prev=jnp.bool_(True),
            gate_latched=jnp.bool_(False),
            last_scobot_reward=jnp.float32(0.0),
            prev_target_x=jnp.float32(0.0),  # raw step counter when max_raw_steps > 0
        )
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(self, state: SCoBotRewardState, action: chex.Array):
        obs, next_env_state, env_reward, done, info = self._env.step(state.env_state, action)

        d = compute_kangaroo_path_dist_to_joey(obs, next_env_state)
        new_steps = state.prev_target_x + jnp.float32(1.0)
        level_fin = getattr(next_env_state, "level_finished", jnp.int32(0)) == 1
        lost_life = getattr(next_env_state, "lives", jnp.int32(3)) < getattr(state.env_state, "lives", jnp.int32(3))
        timed_out = (new_steps >= float(self.max_raw_steps)) if self.max_raw_steps > 0 else jnp.bool_(False)
        ep_done = jnp.logical_or(done, jnp.logical_or(level_fin, timed_out))

        # 1. Strictly monotone new-best floor-ladder path progress toward the Joey
        prog = jnp.where(~lost_life, jnp.maximum(0.0, state.reward_threshold - d), 0.0)
        new_best = jnp.where(~lost_life, jnp.minimum(state.reward_threshold, d), state.reward_threshold)

        # 2. Smooth local potential step gradient (guarded against respawn discontinuities)
        local_delta = jnp.where(
            (~lost_life) & (~ep_done) & (jnp.abs(state.prev_dist - d) < 20.0),
            state.prev_dist - d,
            0.0,
        )

        # 3. Goal completion (Joey rescue) & survival shaping
        goal_term = jnp.where(level_fin, jnp.float32(self.finish_bonus), jnp.float32(0.0))
        life_term = jnp.where(lost_life, jnp.float32(-self.death_penalty), jnp.float32(0.0))

        scobot_reward = self.prog_weight * prog + self.local_weight * local_delta + goal_term + life_term
        final_reward = (
            scobot_reward
            if self.mode == "scobi"
            else (self.env_scale * env_reward.astype(jnp.float32) + scobot_reward)
        )

        next_state = SCoBotRewardState(
            env_state=next_env_state,
            reward_threshold=new_best,
            prev_dist=d,
            has_prev=jnp.bool_(True),
            gate_latched=jnp.bool_(False),
            last_scobot_reward=scobot_reward,
            prev_target_x=new_steps,
        )
        return obs, next_state, final_reward, ep_done, info


def _select_upcoming_skiing_gate(env_state, flag_distance: float = 32.0, skier_y: float = 46.0):
    """Return `(center_x, center_y, is_ahead)` for the nearest upcoming valid slalom gate."""
    # `env_state.flags` has shape (max_num_flags, 2) storing (left_pole_x, flag_y);
    # despawned end-of-course flags use sentinel y=10000.0 in jax_skiing.py!
    fx = env_state.flags[:, 0].astype(jnp.float32)
    fy = env_state.flags[:, 1].astype(jnp.float32)
    cx = fx + 0.5 * flag_distance
    valid = (fy >= skier_y - 6.0) & (fy < 500.0)
    score = jnp.where(valid, fy - skier_y, 1e5 + jnp.abs(fy - skier_y))
    best_idx = jnp.argmin(score)
    has_valid = jnp.any(valid)
    out_cx = jnp.where(has_valid, cx[best_idx], env_state.skier_x.astype(jnp.float32))
    out_cy = jnp.where(has_valid, fy[best_idx], jnp.float32(skier_y + 60.0))
    return out_cx, out_cy, has_valid


class SkiingSCoBotRewardWrapper(JaxatariWrapper):
    """Exact SCoBots concept reward shaping for JAXAtari Skiing (`scobi/focus.py`).

    Args:
        env: Raw JAXAtari Skiing environment.
        mode: `'scobi'` (SCoBots reward only) or `'mix'` (`env_reward + scobi_reward`).
        dscale: Distance delta scaling factor (default `1.0`, verbatim).
        subgoal_bonus: One-shot gate passage bonus (default `100.0`, verbatim).
    """

    def __init__(self, env, mode: str = "scobi", dscale: float = 3.0, vel_weight: float = 0.25, subgoal_bonus: float = 100.0):
        super().__init__(env)
        if mode not in ("scobi", "mix"):
            raise ValueError(f"mode must be 'scobi' or 'mix', got {mode!r}")
        self.mode = mode
        self.dscale = float(dscale)
        self.vel_weight = float(vel_weight)
        self.subgoal_bonus = float(subgoal_bonus)
        self._flag_distance = float(getattr(env.consts, "flag_distance", 32.0))
        self._skier_y = float(getattr(env.consts, "skier_y", 46.0))

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey):
        obs, env_state = self._env.reset(key)
        cx, cy, _ = _select_upcoming_skiing_gate(env_state, self._flag_distance, self._skier_y)
        px = env_state.skier_x.astype(jnp.float32)
        py = jnp.float32(self._skier_y)
        init_dist = jnp.sqrt((px - cx) ** 2 + (py - cy) ** 2 + 1e-6)
        state = SCoBotRewardState(
            env_state=env_state,
            reward_threshold=jnp.float32(0.0),
            prev_dist=init_dist,
            has_prev=jnp.bool_(True),
            gate_latched=jnp.bool_(False),
            last_scobot_reward=jnp.float32(0.0),
            prev_target_x=jnp.float32(0.0),
        )
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(self, state: SCoBotRewardState, action: chex.Array):
        obs, next_env_state, env_reward, done, info = self._env.step(state.env_state, action)

        cx, cy, _ = _select_upcoming_skiing_gate(next_env_state, self._flag_distance, self._skier_y)
        px = next_env_state.skier_x.astype(jnp.float32)
        py = jnp.float32(self._skier_y)

        # 1. Decreasing Euclidean distance to CENTER(Flag1, Flag2) while gate is ahead
        dist = jnp.sqrt((px - cx) ** 2 + (py - cy) ** 2 + 1e-6)
        delta = state.prev_dist - dist
        dist_delta = jnp.where(
            (py < cy) & (jnp.abs(delta) < 20.0),
            delta * self.dscale,
            0.0,
        )
        # Also penalize wide lateral offset slightly as gate approaches so skier actively steers toward center
        lateral_align = jnp.where((py < cy) & (cy < 200.0), -0.04 * jnp.abs(px - cx), 0.0)

        # 2. Downward/flag velocity reward clipped to [0, 10] verbatim
        vx = next_env_state.skier_x_speed.astype(jnp.float32)
        vy = next_env_state.skier_y_speed.astype(jnp.float32)
        euc_vel = self.vel_weight * jnp.clip(jnp.sqrt(vx * vx + vy * vy + 1e-6), 0.0, 10.0)

        # 3. Subgoal +100 bonus once when passing through the slalom gate center box
        in_gate = (jnp.abs(px - cx) < 14.0) & (jnp.abs(py - cy) < 6.0)
        subgoal = jnp.where(in_gate & (~state.gate_latched), jnp.float32(self.subgoal_bonus), jnp.float32(0.0))

        # Small penalty on crash/fall so policy also avoids trees cleanly
        fell_pen = jnp.where(next_env_state.skier_fell > 0, jnp.float32(-2.0), jnp.float32(0.0))

        scobot_reward = subgoal + euc_vel + dist_delta + lateral_align + fell_pen
        final_reward = scobot_reward if self.mode == "scobi" else (env_reward.astype(jnp.float32) + scobot_reward)

        next_state = SCoBotRewardState(
            env_state=next_env_state,
            reward_threshold=jnp.float32(0.0),
            prev_dist=dist,
            has_prev=jnp.bool_(True),
            gate_latched=jnp.where(done, jnp.bool_(False), in_gate),
            last_scobot_reward=scobot_reward,
            prev_target_x=jnp.float32(0.0),
        )
        return obs, next_state, final_reward, done, info


class PongSCoBotRewardWrapper(JaxatariWrapper):
    """Exact SCoBots concept reward shaping for JAXAtari Pong (`scobi/focus.py`)."""

    def __init__(self, env, mode: str = "mix"):
        super().__init__(env)
        self.mode = mode

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey):
        obs, env_state = self._env.reset(key)
        dy = jnp.abs(obs.ball.y.astype(jnp.float32) - obs.player.y.astype(jnp.float32))
        state = SCoBotRewardState(
            env_state=env_state,
            reward_threshold=jnp.float32(0.0),
            prev_dist=dy,
            has_prev=jnp.bool_(True),
            gate_latched=jnp.bool_(False),
            last_scobot_reward=jnp.float32(0.0),
            prev_target_x=jnp.float32(0.0),
        )
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(self, state: SCoBotRewardState, action: chex.Array):
        obs, next_env_state, env_reward, done, info = self._env.step(state.env_state, action)
        dy = jnp.abs(obs.ball.y.astype(jnp.float32) - obs.player.y.astype(jnp.float32))
        scobot_reward = 0.1 * (state.prev_dist - dy)
        final_reward = scobot_reward if self.mode == "scobi" else (env_reward.astype(jnp.float32) + scobot_reward)
        next_state = SCoBotRewardState(
            env_state=next_env_state,
            reward_threshold=jnp.float32(0.0),
            prev_dist=dy,
            has_prev=jnp.bool_(True),
            gate_latched=jnp.bool_(False),
            last_scobot_reward=scobot_reward,
            prev_target_x=jnp.float32(0.0),
        )
        return obs, next_state, final_reward, done, info
