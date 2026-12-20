"""Jaxtari Wrappers"""
from absl.logging import info

import functools
import types
import warnings
from typing import Any, Dict, Tuple, Union, Optional, Callable
from dataclasses import is_dataclass, asdict

import chex
from flax import struct
import jax
import jax.image as jim
import jax.numpy as jnp
from jax import flatten_util
from jaxtari.environment import EnvState, ObjectObservation, JaxtariAction as Action
import jaxtari.spaces as spaces
import numpy as np

class JaxtariWrapper(object):
    """Base class for JAXAtark wrappers."""

    def __init__(self, env):
        self._env = env

    # provide proxy access to regular attributes of wrapped object
    def __getattr__(self, name):
        return getattr(self._env, name)
    
class NoiseWrapper(JaxtariWrapper):
    """
    Adds object-detector noise to object-centric observations: Gaussian jitter on the object
    geometry and whole-object missed detections.
    Apply this wrapper between AtariWrapper and the observation wrappers
    (ObjectCentricWrapper, PixelObsWrapper, or PixelAndObjectCentricWrapper).

    Args:
        env: The environment to wrap (typically AtariWrapper).
        detect_prob: Probability that an object instance is detected. Each instance is kept or
                     missed with one draw per step; a missed instance has ALL of its fields
                     (geometry, active, visual_id, state, ...) set to 0 together, so it reads
                     exactly like an absent object. At 1.0, nothing is dropped.
        std_dev: Standard deviation (in pixels) of the Gaussian noise added to the geometry
                 fields x, y, width, height and orientation of every instance. All other fields
                 (active, visual_id, state) stay exact. At 0.0, no noise is added.

    The wrapper operates on the raw pytree observation (before flattening). Each
    ``ObjectObservation`` node is one object group whose fields share a leading instance
    dimension (e.g. 12 sharks). Per step and per instance:
        1. Add N(0, std_dev) to x, y, width, height and orientation; width and height are
           clipped at 0.
        2. With probability (1 - detect_prob), zero out every field of the instance.
    Leaves outside ``ObjectObservation`` nodes (e.g. score or lives counters) are not object
    detections and pass through without noise or dropping. Noisy observations are float32.

    Example:
        base_env = jaxtari.make("Pong")
        env = AtariWrapper(base_env)
        env = NoiseWrapper(env, detect_prob=0.95, std_dev=0.5)  # relatively realistic detector settings
        env = ObjectCentricWrapper(env, frame_stack_size=4)
    """

    JITTERED_FIELDS = ("x", "y", "width", "height", "orientation")

    def __init__(self, env, detect_prob: float = 1.0, std_dev: float = 0.0):
        super().__init__(env)
        self.detect_prob = detect_prob
        self.std_dev = std_dev
        self._observation_space = self._env.observation_space()

    def observation_space(self) -> spaces.Space:
        """Pass through the observation space unchanged."""
        return self._observation_space

    @functools.partial(jax.jit, static_argnums=(0,))
    def _add_noise_to_obs(self, obs: chex.ArrayTree, key: chex.PRNGKey) -> chex.ArrayTree:
        """
        Add Gaussian noise to the geometry of each object instance,
        then randomly drop entire instances.
        """
        is_object = lambda node: isinstance(node, ObjectObservation)
        nodes, treedef = jax.tree.flatten(obs, is_leaf=is_object)
        keys = jax.random.split(key, len(nodes))

        def process_object(obj, key):
            obj = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), obj)
            drop_key, *noise_keys = jax.random.split(key, len(self.JITTERED_FIELDS) + 1)
            # 1. Add Gaussian noise to the geometry fields (sizes stay non-negative)
            noisy = {
                name: getattr(obj, name) + jax.random.normal(nk, getattr(obj, name).shape) * self.std_dev
                for name, nk in zip(self.JITTERED_FIELDS, noise_keys)
            }
            noisy["width"] = jnp.maximum(noisy["width"], 0.0)
            noisy["height"] = jnp.maximum(noisy["height"], 0.0)
            obj = obj.replace(**noisy)
            # 2. Randomly drop (zero out) entire instances: one draw per instance, shared by all fields
            keep = jax.random.bernoulli(drop_key, p=self.detect_prob, shape=obj.x.shape)
            drop = lambda leaf: jnp.where(
                keep.reshape(keep.shape + (1,) * (leaf.ndim - keep.ndim)), leaf, jnp.zeros_like(leaf))
            return jax.tree.map(drop, obj)

        noisy_nodes = [
            process_object(node, k) if is_object(node) else jnp.asarray(node, jnp.float32)
            for node, k in zip(nodes, keys)
        ]
        return jax.tree.unflatten(treedef, noisy_nodes)

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[chex.ArrayTree, Any]:
        """Reset the environment and apply noise to the initial observation."""
        return self._reset_active(key, True)

    @functools.partial(jax.jit, static_argnums=(0,))
    def _reset_active(self, key: chex.PRNGKey, active: chex.Array = True) -> Tuple[chex.ArrayTree, Any]:
        """Reset the environment and apply noise to the initial observation."""
        if self.std_dev > 0.0 or self.detect_prob < 1.0:
            obs_key, env_key = jax.random.split(key)
            obs, env_state = _reset_with_active(self._env, env_key, active)
            obs = self._add_noise_to_obs(obs, obs_key)
        else:
            obs, env_state = _reset_with_active(self._env, key, active)
        return obs, env_state

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        state: Any,
        action: int,
    ) -> Tuple[chex.ArrayTree, Any, float, bool, bool, Dict[str, Any]]:
        """
        Step the environment and apply noise to the observation.
        When noise is enabled, splits the state's PRNG key:
        one part for noise, the rest for the inner env.
        """
        if self.std_dev > 0.0 or self.detect_prob < 1.0:
            noise_key, inner_key = jax.random.split(state.key)
            state_for_inner = state.replace(key=inner_key)
            obs, next_state, reward, terminated, truncated, info = self._env.step(
                state_for_inner, action
            )
            obs = self._add_noise_to_obs(obs, noise_key)
        else:
            obs, next_state, reward, terminated, truncated, info = self._env.step(
                state, action
            )
        return obs, next_state, reward, terminated, truncated, info


class MultiRewardWrapper(JaxtariWrapper):
    """
    Allows providing multiple reward functions to be computed at every step.
    Apply this wrapper directly after the base environment, before any other wrappers.
    """

    def __init__(self, env, reward_funcs: list[Callable]):
        super().__init__(env)
        assert isinstance(reward_funcs, list) and len(reward_funcs) > 0, "reward_funcs must be a non-empty list of callables" 
        self._reward_funcs = reward_funcs

    @functools.partial(jax.jit, static_argnums=(0,))
    def _get_all_rewards(self, previous_state: EnvState, state: EnvState) -> chex.Array:
        """Compute multiple rewards based on the provided reward functions."""
        if self._reward_funcs is None:
            return jnp.zeros(1)
        rewards = jnp.array(
            [reward_func(previous_state, state) for reward_func in self._reward_funcs]
        )
        return rewards

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(self, state: EnvState, action: int) -> Tuple[chex.Array, EnvState, float, bool, Dict]: 
        obs, new_state, reward, done, info = self._env.step(state, action)
        all_rewards = self._get_all_rewards(state, new_state)
        # Convert info to dict: handle NamedTuple (has _asdict) or dataclass (use asdict)
        if hasattr(info, '_asdict'):
            info = info._asdict()
        elif is_dataclass(info):
            info = asdict(info)
        info["all_rewards"] = all_rewards
        return obs, new_state, reward, done, info 


def _find_atari_wrapper(env) -> Optional["AtariWrapper"]:
    """Return the ``AtariWrapper`` in ``env``'s wrapper chain, or ``None``."""
    current = env
    while isinstance(current, JaxtariWrapper):
        if isinstance(current, AtariWrapper):
            return current
        current = current._env
    return None


def _has_atari_wrapper(env) -> bool:
    """Check whether an AtariWrapper exists anywhere in the wrapper chain."""
    return _find_atari_wrapper(env) is not None


def _reset_with_active(env, key: chex.PRNGKey, active: chex.Array = True):
    """Use the private mask protocol only for built-ins; honor custom resets."""
    if type(env) in (
        AtariWrapper, NoiseWrapper, ObjectCentricWrapper, PixelObsWrapper,
        PixelAndObjectCentricWrapper, PixelAndObjectObsWrapper,
    ):
        return env._reset_active(key, active)
    return env.reset(key)


def _tree_where(condition: chex.Array, x, y):
    """Select ``x`` when ``condition`` is true, else ``y`` (works under ``vmap``)."""
    return jax.tree.map(lambda a, b: jnp.where(condition, a, b), x, y)


def _bcast_where(condition: chex.Array, x, y):
    """Like ``_tree_where``, but broadcasts a leading/batch ``condition`` over leaf dims."""
    def select(a, b):
        cond = jnp.asarray(condition)
        if cond.ndim > 0 and a.ndim >= cond.ndim:
            cond = cond.reshape(cond.shape + (1,) * (a.ndim - cond.ndim))
        return jnp.where(cond, a, b)

    return jax.tree.map(select, x, y)


def speculative_cond(pred_fn: Callable, rare_fn: Callable, common_fn: Callable):
    """Skip batched rare work when no lane needs it, preserving ``cond`` AD.

    Branches must be pure. Batched execution computes the common branch for all
    lanes and, if any predicate is true, the rare branch for all lanes. Nested
    vmaps retain a scalar guard. Differentiation uses ordinary ``lax.cond``;
    its usual batching and differentiation limitations still apply.
    """
    from jax.custom_batching import custom_vmap

    def batchable(predicate, rare, common):
        @custom_vmap
        def forward(*args):
            pred = jnp.asarray(predicate(*args))
            if pred.ndim == 0:
                return jax.lax.cond(pred, rare, common, *args)
            out = common(*args)
            return jax.lax.cond(
                jnp.any(pred),
                lambda out: _bcast_where(pred, rare(*args), out),
                lambda out: out,
                out,
            )

        @forward.def_vmap
        def rule(axis_size, in_batched, *args):
            del axis_size
            in_axes = tuple(jax.tree.map(lambda b: 0 if b else None, ib) for ib in in_batched)
            batched = batchable(
                jax.vmap(predicate, in_axes=in_axes),
                jax.vmap(rare, in_axes=in_axes),
                jax.vmap(common, in_axes=in_axes),
            )
            out = batched(*args)
            return out, jax.tree.map(lambda _: True, out)

        return forward

    forward = batchable(pred_fn, rare_fn, common_fn)

    def reference(*args):
        return jax.lax.cond(pred_fn(*args), rare_fn, common_fn, *args)

    # Keep batching ahead of differentiation. A custom_jvp around custom_vmap
    # can batch an already-linearized cond, inserting stop_gradient on tangents
    # in JAX 0.7 (jax-ml/jax#22011). This small operation instead delegates AD
    # to the ordinary cond at the current batch shape.
    from jaxtari._conditional import conditional_call

    return lambda *args: conditional_call(forward, reference, *args)


def _reduce_frame_skip_infos(infos: list) -> Dict[Any, Any]:
    """Fold per-skip info dicts the same way the old ``lax.scan`` + reduce did."""
    def reduce_info(k, values):
        if k in ["env_reward", "all_rewards"]:
            return jnp.sum(jnp.stack(values), axis=0)
        if k == "env_done":
            return jnp.any(jnp.stack(values))
        return values[-1]

    keys = infos[0].keys()
    return {k: reduce_info(k, [info[k] for info in infos]) for k in keys}


@struct.dataclass
class AtariState:
    env_state: Any
    key: chex.PRNGKey
    step: int
    prev_action: int
    # True after a life was lost (episodic_life and first_fire): the next step presses FIRE.
    fire_pending: chex.Array = False
    
class AtariWrapper(JaxtariWrapper):
    """
    Wrapper for Atari environments that applies Atari-specific control logic.
    Returns single-step, single-frame observations from the wrapped base env.
    Args:
        env: The environment to wrap.
        sticky_actions: Sticky action probability in [0, 1]. Defaults to 0.25.
        episodic_life: Loss of life -> terminated. Does not reset the environment. Defaults to True.
        first_fire: Take FIRE action on reset and, together with episodic_life, on the step after
            a lost life (games such as Breakout wait for FIRE to serve again). Defaults to True.
        noop_max: Max number of no-op actions to take on reset. Defaults to 30.
        full_action_space: Use full action space of 18 actions. Defaults to False (minimal action set).
        max_frames_per_episode: Maximum number of frames per episode before truncation. Defaults to 108,000 (30 minutes at 60fps).

    Note: Typically, this wrapper is followed by PixelObsWrapper, ObjectCentricWrapper or PixelAndObjectCentricWrapper.
    Frame-skipping, max-pooling, frame-stacking and reward clipping are handled in those.
    """
    def __init__(self, env, sticky_actions: float = 0.25, episodic_life: bool = True, first_fire: bool = True, noop_max: int = 30, full_action_space: bool = False, max_frames_per_episode: int = 108_000):
        super().__init__(env)
        self._env = env
        self.sticky_actions = float(np.clip(sticky_actions, 0.0, 1.0))
        self.episodic_life = episodic_life
        self.first_fire = first_fire
        self.noop_reset = False if noop_max == 0 else True
        self.noop_max = noop_max
        self.full_action_space = full_action_space
        self.max_frames_per_episode = max_frames_per_episode

        # --- 1) HANDLE FULL ACTION SPACE LOGIC ---
        # If requested, swap the environment's (minimal) action set for the full identity set.
        # This keeps each game env "clean" while enabling a central switch for experimentation.
        if self.full_action_space and hasattr(self._env, "ACTION_SET"):
            # Overwrite the instance attribute with [0, 1, ... 17]
            self._env.ACTION_SET = jnp.arange(18, dtype=jnp.int32)

        # --- 2) RESOLVE CORRECT 'FIRE' ACTION INDEX ---
        # The wrapped env expects an *index* into ACTION_SET (agent action), not the ALE action constant.
        self.fire_action_index: int = int(Action.FIRE)  # fallback if env doesn't expose ACTION_SET
        self.first_fire = first_fire

        if hasattr(self._env, "ACTION_SET"):
            # Convert to numpy for search (safe in __init__)
            action_set_np = np.array(self._env.ACTION_SET)
            fire_indices = np.where(action_set_np == int(Action.FIRE))[0]
            if len(fire_indices) > 0:
                self.fire_action_index = int(fire_indices[0])
            else:
                # Game has no FIRE action (e.g. Freeway).
                # Disable first_fire to prevent sending a random command by mistake.
                self.first_fire = False

        self._observation_space = self._env.observation_space()

    def observation_space(self) -> spaces.Space:
        """Returns the single-frame base observation space."""
        return self._observation_space
    
    def image_space(self) -> spaces.Box:
        """Returns the image space."""
        return self._env.image_space()

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[chex.Array, AtariState]:
        return self._reset_active(key, True)

    @functools.partial(jax.jit, static_argnums=(0,))
    def _reset_active(self, key: chex.PRNGKey, active: chex.Array = True) -> Tuple[chex.Array, AtariState]:
        # Split keys for all potential random operations
        env_key, wrapper_key, noop_key = jax.random.split(key, 3)
        obs, env_state = self._env.reset(env_key)
        step = jnp.array(0, dtype=jnp.int32)
        prev_action = jnp.array(0, dtype=jnp.int32)

        # ========== NOOP RESET ==========
        # Python `if`: noop_reset / first_fire are static __init__ flags. Using
        # lax.cond here would still trace both branches into every reset jaxpr.
        if self.noop_reset:
            num_noops = jax.random.randint(noop_key, shape=(), minval=0, maxval=self.noop_max + 1)
            # During speculative autoreset under vmap, non-done lanes are discarded
            # after the call; zeroing their noop count prevents them from inflating
            # the batch-wide fori_loop upper bound while keeping done lanes exact.
            num_noops = jnp.where(active, num_noops, jnp.int32(0))

            # Snapshot from the initial reset; under vmap, lax.cond(reset) would
            # evaluate a full env.reset on every noop iteration for every env.
            initial_obs, initial_env_state = obs, env_state

            def noop_body_fn(i, loop_carry):
                current_obs, current_env_state = loop_carry
                next_obs, next_env_state, reward, done, info = self._env.step(
                    current_env_state, Action.NOOP
                )
                # If a noop ends the episode, restore the initial reset snapshot.
                next_obs = _tree_where(done, initial_obs, next_obs)
                next_env_state = _tree_where(done, initial_env_state, next_env_state)
                return next_obs, next_env_state

            # Dynamic upper bound: under vmap this runs until the batch max.
            obs, env_state = jax.lax.fori_loop(0, num_noops, noop_body_fn, (obs, env_state))
            step = step + num_noops

        # ========== FIRST FIRE ==========
        if self.first_fire:
            obs, env_state, _, _, _ = self._env.step(env_state, self.fire_action_index)
            step = step + 1
            prev_action = jnp.asarray(self.fire_action_index, dtype=jnp.int32)

        return obs, AtariState(env_state, wrapper_key, step, prev_action,
                               jnp.asarray(False))

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(self, state: AtariState, action: int) -> Tuple[chex.Array, AtariState, float, bool, bool, Dict[Any, Any]]:
        step_key, next_state_key = jax.random.split(state.key)

        use_sticky_action = jax.random.uniform(step_key, shape=()) < self.sticky_actions
        new_action = jnp.where(use_sticky_action, state.prev_action, action)
        refire = self.episodic_life and self.first_fire  # static flags
        if refire:
            # FIRE after a lost life, like the FIRE on reset (not subject to sticky actions).
            new_action = jnp.where(state.fire_pending, self.fire_action_index, new_action)
        obs, new_env_state, reward, env_done, infos = self._env.step(state.env_state, new_action)

        terminated = env_done
        life_lost = jnp.asarray(False)
        if self.episodic_life:
            # If the player has lost a life, we consider the episode done
            if hasattr(state.env_state, "lives"):
                life_lost = jnp.logical_and(state.env_state.lives > 0, new_env_state.lives < state.env_state.lives)
            elif hasattr(state.env_state, "lives_lost"):
                life_lost = new_env_state.lives_lost > state.env_state.lives_lost
            terminated = jnp.logical_or(terminated, life_lost)
        fire_pending = jnp.logical_and(life_lost, jnp.logical_not(env_done)) if refire \
            else jnp.asarray(False)

        if hasattr(infos, '_asdict'):
            # It's a namedtuple or similar, convert to dict
            info_items = infos._asdict().items()
        elif is_dataclass(infos):
            # It's a dataclass, convert to dict
            info_items = asdict(infos).items()
        else:
            # It's already a dict
            info_items = infos.items()

        info_dict = {k: v for k, v in info_items}

        next_state = AtariState(new_env_state, next_state_key, state.step + 1, new_action,
                                fire_pending)

        # store actual done - not affected by episodic life
        info_dict["env_done"] = env_done

        # store actual reward in info dict before clipping
        info_dict["env_reward"] = reward

        truncated = (state.step + 1 >= self.max_frames_per_episode)
        return obs, next_state, reward, terminated, truncated, info_dict


def _unroll_frame_skip(env, atari_state: AtariState, action: int, frame_skip: int):
    """Unroll a static ``frame_skip`` of ``env.step`` calls.

    Prefer this over nesting ``lax.scan`` inside an outer rollout ``scan``: on GPU
    the nested scan was several× slower for the same number of base steps.
    """
    rewards = []
    terminations = []
    truncations = []
    infos = []
    obs = None
    env_states = []
    for _ in range(frame_skip):
        obs, atari_state, reward, terminated, truncated, info = env.step(atari_state, action)
        rewards.append(reward)
        terminations.append(terminated)
        truncations.append(truncated)
        infos.append(info)
        env_states.append(atari_state.env_state)
    return (
        atari_state,
        obs,
        env_states,
        jnp.stack(rewards),
        jnp.stack(terminations),
        jnp.stack(truncations),
        _reduce_frame_skip_infos(infos),
    )


@struct.dataclass
class ObjectCentricState:
    atari_state: AtariState
    obs_stack: jax.Array

class ObjectCentricWrapper(JaxtariWrapper):
    """
    Wrapper for Atari environments that returns stacked object-centric observations.
    The output observation is a 2D array of shape (frame_stack_size, num_features).
    Apply this wrapper after the AtariWrapper!
    """

    def __init__(self, env, frame_stack_size: int = 4, frame_skip: int = 4, clip_reward: bool = True):
        super().__init__(env)
        atari_wrapper = _find_atari_wrapper(env)
        assert atari_wrapper is not None, "ObjectCentricWrapper must be applied after AtariWrapper"
        self._speculative_autoreset = bool(atari_wrapper.noop_reset or atari_wrapper.first_fire)
        self.frame_stack_size = frame_stack_size
        self.frame_skip = frame_skip
        self.clip_reward = clip_reward

        # Calculate exact bounds for the flattened single-frame observation.
        single_frame_space = self._env.observation_space()
        lows, highs = [], []

        for leaf_space in jax.tree.leaves(single_frame_space):
            if isinstance(leaf_space, spaces.Box):
                low_arr = np.broadcast_to(leaf_space.low, leaf_space.shape).flatten()
                high_arr = np.broadcast_to(leaf_space.high, leaf_space.shape).flatten()
                lows.append(low_arr)
                highs.append(high_arr)
            elif isinstance(leaf_space, spaces.Discrete):
                lows.append(np.array([0], dtype=leaf_space.dtype))
                highs.append(np.array([leaf_space.n - 1], dtype=leaf_space.dtype))
            else:
                raise TypeError(f"Unsupported space type for flattening: {type(leaf_space)}")

        if not lows:
            raise ValueError("The observation space appears to be empty or contain unsupported types.")

        single_frame_lows = np.concatenate(lows)
        single_frame_highs = np.concatenate(highs)

        self._observation_space = spaces.Box(
            low=single_frame_lows,
            high=single_frame_highs,
            shape=(self.frame_stack_size, int(single_frame_lows.shape[0])),
            dtype=jnp.float32
        )

    def observation_space(self) -> spaces.Box:
        """Returns a Box space for the flattened observation."""
        return self._observation_space

    @functools.partial(jax.jit, static_argnums=(0,))
    def _flatten_single_obs(self, obs):
        """Flatten a single object-centric observation using ravel_pytree."""
        return flatten_util.ravel_pytree(obs)[0].astype(jnp.float32)

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(
        self, key: chex.PRNGKey
    ) -> Tuple[chex.Array, ObjectCentricState]:
        return self._reset_active(key, True)

    @functools.partial(jax.jit, static_argnums=(0,))
    def _reset_active(
        self, key: chex.PRNGKey, active: chex.Array = True
    ) -> Tuple[chex.Array, ObjectCentricState]:
        obs, atari_state = _reset_with_active(self._env, key, active)
        flat_obs = self._flatten_single_obs(obs)
        obs_stack = jnp.stack([flat_obs] * self.frame_stack_size)
        return obs_stack, ObjectCentricState(atari_state, obs_stack)

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        state: ObjectCentricState,
        action: int,
    ) -> Tuple[chex.Array, ObjectCentricState, float, bool, bool, Dict[Any, Any]]:
        atari_state, latest_obs, _, rewards, terminations, truncations, info_dict = _unroll_frame_skip(
            self._env, state.atari_state, action, self.frame_skip
        )

        flat_latest_obs = self._flatten_single_obs(latest_obs)
        obs_stack = jnp.concatenate([state.obs_stack[1:], jnp.expand_dims(flat_latest_obs, axis=0)], axis=0)

        reward = jnp.sum(rewards)
        if self.clip_reward:
            reward = jnp.sign(reward)

        terminated = terminations.any()
        truncated = truncations.any()
        # Autoreset (gym SAME_STEP): real reset(key). Use speculative_cond when reset
        # runs noop/fire steps; when reset is a single base init (noop_max=0,
        # first_fire=False), direct _bcast_where avoids a lax.cond kernel break per step.
        done = jnp.logical_or(info_dict["env_done"], truncated)
        step_state = ObjectCentricState(atari_state, obs_stack)
        if self._speculative_autoreset:
            obs_stack, oc_state = speculative_cond(
                lambda done, state: done,
                lambda done, state: _reset_with_active(self, state.atari_state.key, done),
                lambda done, state: (state.obs_stack, state),
            )(done, step_state)
        else:
            obs_stack, oc_state = _bcast_where(
                done, _reset_with_active(self, atari_state.key, done), (obs_stack, step_state)
            )
        return obs_stack, oc_state, reward, terminated, truncated, info_dict


@functools.partial(jax.jit, static_argnames=('sigma',))
def _gaussian_blur_2d_nchw(image: chex.Array, sigma: float = 0.7) -> chex.Array:
    """Depthwise separable Gaussian blur for NCHW images (used by preprocess_image)."""
    # image input: [N, C, H, W]
    c = image.shape[1]
    radius = int(sigma * 3)
    size = radius * 2 + 1
    x = jnp.linspace(-radius, radius, size)
    phi_x = jnp.exp(-0.5 * (x / sigma)**2)
    phi_x = (phi_x / phi_x.sum()).astype(image.dtype)

    h_kernel = phi_x[None, None, None, :]
    h_kernel = jnp.tile(h_kernel, (c, 1, 1, 1))

    v_kernel = phi_x[None, None, :, None]
    v_kernel = jnp.tile(v_kernel, (c, 1, 1, 1))

    out = jax.lax.conv_general_dilated(
        image, h_kernel, (1, 1), padding='SAME',
        feature_group_count=c,
        dimension_numbers=('NCHW', 'OIHW', 'NCHW')
    )
    out = jax.lax.conv_general_dilated(
        out, v_kernel, (1, 1), padding='SAME',
        feature_group_count=c,
        dimension_numbers=('NCHW', 'OIHW', 'NCHW')
    )
    return out


@functools.partial(jax.jit, static_argnums=(0,))
def preprocess_image(class_instance: JaxtariWrapper, image: chex.Array) -> chex.Array:
    """Applies resizing and grayscaling to a single image frame."""
    image = image.astype(jnp.float32)

    # Has to use a standard Python `if` since jax.lax.cond would fail due to different shapes. This is possible since do_pixel_resize is a static parameter.
    if class_instance.do_pixel_resize:
        image = jim.resize(image, (class_instance.pixel_resize_shape[0], class_instance.pixel_resize_shape[1], image.shape[-1]), method='bilinear')
    
    # applies grayscale if enabled with the same method as for resize
    if class_instance.grayscale:
        image = jnp.dot(image, jnp.array([0.2989, 0.5870, 0.1140]))[..., jnp.newaxis] # numbers for grayscale transformation as in https://en.wikipedia.org/wiki/Luma_(video)

    # Apply gaussian smoothing to natively downscaled images to get similar effect to actual downscaling
    if class_instance.native_downscaling and class_instance.smooth_image:
        image_gauss = _gaussian_blur_2d_nchw(image[None].transpose(0, 3, 1, 2))
        image = image_gauss.squeeze().reshape(image.shape)
    
    return image.astype(jnp.uint8)

@struct.dataclass 
class PixelState:
    atari_state: AtariState
    image_stack: jax.Array

class PixelObsWrapper(JaxtariWrapper):
    """
    Wrapper for Atari environments that returns the flattened pixel observations.
    Apply this wrapper after the AtariWrapper!
    """
    # TODO: remove do_pixel_resize and resize whenever a different shape / grayscale is given?
    def __init__(self, env, do_pixel_resize: bool = False, pixel_resize_shape: tuple[int, int] = (84, 84), grayscale: bool = False, use_native_downscaling: bool = False, smooth_image: bool = False, frame_stack_size: int = 4, frame_skip: int = 4, max_pooling: bool = True, clip_reward: bool = True):
        super().__init__(env)
        assert _has_atari_wrapper(env), "PixelObsWrapper must be applied after AtariWrapper"
        self.frame_stack_size = frame_stack_size
        self.frame_skip = frame_skip
        self.max_pooling = max_pooling
        self.clip_reward = clip_reward
        self.smooth_image = smooth_image
        self.native_downscaling = False

        # Walk the wrapper chain to find the base environment
        base_env = self._env
        while isinstance(base_env, JaxtariWrapper):
            base_env = base_env._env

        if do_pixel_resize and use_native_downscaling:
            # call helper from modifications to make sure that applied mods remain applied after native downscaling (lazy import to avoid circular dependency)
            from jaxtari.modification import apply_native_downscaling
            self.do_pixel_resize, self.grayscale = apply_native_downscaling(
                base_env, pixel_resize_shape, grayscale
            )
            self.pixel_resize_shape = pixel_resize_shape
            self.native_downscaling = True
        else:
            self.do_pixel_resize = do_pixel_resize
            self.pixel_resize_shape = pixel_resize_shape
            self.grayscale = grayscale

        # Dynamically calculate the final observation space shape
        # If we hot-swapped, image_space() will now return the correct small size automatically
        final_shape = self._env.image_space().shape
        
        # If we are doing wrapper-side resizing (legacy), we still calculate manually
        if self.do_pixel_resize:
            height, width = self.pixel_resize_shape
            final_shape = (height, width, final_shape[2])
        if self.grayscale:
            final_shape = (*final_shape[:2], 1)

        # Create the space for a single preprocessed frame
        image_space = spaces.Box(low=0, high=255, shape=final_shape, dtype=jnp.uint8)
        # Stack the single-frame space
        self._observation_space = spaces.stack_space(image_space, self.frame_stack_size)

    def observation_space(self) -> spaces.Space:
        """Returns the stacked image space."""
        return self._observation_space

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[chex.Array, PixelState]:
        return self._reset_active(key, True)

    @functools.partial(jax.jit, static_argnums=(0,))
    def _reset_active(self, key: chex.PRNGKey, active: chex.Array = True) -> Tuple[chex.Array, PixelState]:
        _, atari_state = _reset_with_active(self._env, key, active)
        image = self._env.render(atari_state.env_state)
        processed_image = preprocess_image(self, image)

        image_stack = jnp.stack([processed_image] * self.frame_stack_size)
        return image_stack, PixelState(atari_state, image_stack)
    
    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        state: PixelState,
        action: int,
    ) -> Tuple[chex.Array, PixelState, float, bool, bool, Dict[Any, Any]]:
        atari_state, _, env_states, rewards, terminations, truncations, info_dict = _unroll_frame_skip(
            self._env, state.atari_state, action, self.frame_skip
        )

        last_env_state = env_states[-1]
        if self.max_pooling and self.frame_skip > 1:
            image = self._env.render(last_env_state)
            prev_image = self._env.render(env_states[-2])
            latest_image = jnp.maximum(image, prev_image)
        else:
            latest_image = self._env.render(last_env_state)
        processed_image = preprocess_image(self, latest_image)
        image_stack = jnp.concatenate([state.image_stack[1:], jnp.expand_dims(processed_image, axis=0)], axis=0)

        reward = jnp.sum(rewards)
        if self.clip_reward:
            reward = jnp.sign(reward)
        terminated = terminations.any()
        truncated = truncations.any()
        # Autoreset (gym SAME_STEP): real reset(key), skipped under vmap when none done.
        done = jnp.logical_or(info_dict["env_done"], truncated)
        step_state = PixelState(atari_state, image_stack)
        image_stack, pixel_state = speculative_cond(
            lambda done, state: done,
            lambda done, state: _reset_with_active(self, state.atari_state.key, done),
            lambda done, state: (state.image_stack, state),
        )(done, step_state)
        return image_stack, pixel_state, reward, terminated, truncated, info_dict

@struct.dataclass 
class PixelAndObjectCentricState:
    atari_state: AtariState
    image_stack: jax.Array
    obs_stack: Any

class PixelAndObjectCentricWrapper(JaxtariWrapper):
    """
    Wrapper for Atari environments that returns the flattened pixel observations and object-centric observations.
    Apply this wrapper after the AtariWrapper!
    """
    
    def __init__(self, env, do_pixel_resize: bool = False, pixel_resize_shape: tuple[int, int] = (84, 84), grayscale: bool = False, use_native_downscaling: bool = False, smooth_image: bool = False, frame_stack_size: int = 4, frame_skip: int = 4, max_pooling: bool = True, clip_reward: bool = True):
        super().__init__(env)
        assert _has_atari_wrapper(env), "PixelAndObjectCentricWrapper must be applied after AtariWrapper"
        self.frame_stack_size = frame_stack_size
        self.frame_skip = frame_skip
        self.max_pooling = max_pooling
        self.clip_reward = clip_reward
        self.smooth_image = smooth_image
        self.native_downscaling = False
        
        # Walk the wrapper chain to find the base environment
        base_env = self._env
        while isinstance(base_env, JaxtariWrapper):
            base_env = base_env._env

        if do_pixel_resize and use_native_downscaling:
            # call helper from modifications to make sure that applied mods remain applied after native downscaling (lazy import to avoid circular dependency)
            from jaxtari.modification import apply_native_downscaling
            self.do_pixel_resize, self.grayscale = apply_native_downscaling(
                base_env, pixel_resize_shape, grayscale
            )
            self.pixel_resize_shape = pixel_resize_shape
            self.native_downscaling = True
        else:
            self.do_pixel_resize = do_pixel_resize
            self.pixel_resize_shape = pixel_resize_shape
            self.grayscale = grayscale

        # Part 1: Define the stacked image space.
        # If we hot-swapped, image_space() will now return the correct small size automatically
        final_shape = self._env.image_space().shape
        
        # If we are doing wrapper-side resizing (legacy), we still calculate manually
        if self.do_pixel_resize:
            height, width = self.pixel_resize_shape
            final_shape = (height, width, final_shape[2])
        if self.grayscale:
            final_shape = (*final_shape[:2], 1)
        
        image_space = spaces.Box(low=0, high=255, shape=final_shape, dtype=jnp.uint8)
        stacked_image_space = spaces.stack_space(image_space, self.frame_stack_size)

        # Part 2: Define the FLATTENED object space with exact bounds.
        single_frame_space = self._env.observation_space()
        lows, highs = [], []

        for leaf_space in jax.tree.leaves(single_frame_space):
            if isinstance(leaf_space, spaces.Box):
                low_arr = np.broadcast_to(leaf_space.low, leaf_space.shape).flatten()
                high_arr = np.broadcast_to(leaf_space.high, leaf_space.shape).flatten()
                lows.append(low_arr)
                highs.append(high_arr)
            elif isinstance(leaf_space, spaces.Discrete):
                lows.append(np.array([0], dtype=leaf_space.dtype))
                highs.append(np.array([leaf_space.n - 1], dtype=leaf_space.dtype))
            else:
                raise TypeError(f"Unsupported space type for flattening: {type(leaf_space)}")
        
        if not lows:
            raise ValueError("The observation space appears to be empty or contain unsupported types.")

        single_frame_lows = np.concatenate(lows)
        single_frame_highs = np.concatenate(highs)

        stacked_object_space_flat = spaces.Box(
            low=single_frame_lows,
            high=single_frame_highs,
            shape=(self.frame_stack_size, int(single_frame_lows.shape[0])),
            dtype=jnp.float32
        )

        # Part 3: Combine them into the final Tuple space.
        self._observation_space = spaces.Tuple((
            stacked_image_space,
            stacked_object_space_flat
        ))

    def observation_space(self) -> spaces.Tuple:
        """Returns a Tuple space containing stacked image and object spaces."""
        return self._observation_space
    
    @functools.partial(jax.jit, static_argnums=(0,))
    def _flatten_single_obs(self, obs):
        """Flatten a single object-centric observation using ravel_pytree."""
        return flatten_util.ravel_pytree(obs)[0].astype(jnp.float32)
    
    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(
        self, key: chex.PRNGKey
    ) -> Tuple[Tuple[chex.Array, chex.Array], PixelAndObjectCentricState]:
        return self._reset_active(key, True)

    @functools.partial(jax.jit, static_argnums=(0,))
    def _reset_active(
        self, key: chex.PRNGKey, active: chex.Array = True
    ) -> Tuple[Tuple[chex.Array, chex.Array], PixelAndObjectCentricState]:
        obs, atari_state = _reset_with_active(self._env, key, active)
        flat_obs = self._flatten_single_obs(obs)
        obs_stack = jnp.stack([flat_obs] * self.frame_stack_size)

        image = self._env.render(atari_state.env_state)
        processed_image = preprocess_image(self, image)
        image_stack = jnp.stack([processed_image] * self.frame_stack_size)

        new_state = PixelAndObjectCentricState(atari_state, image_stack, obs_stack)
        return (image_stack, obs_stack), new_state
    
    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        state: PixelAndObjectCentricState,
        action: int,
    ) -> Tuple[Tuple[chex.Array, chex.Array], PixelAndObjectCentricState, float, bool, bool, Dict[Any, Any]]:
        atari_state, latest_obs, env_states, rewards, terminations, truncations, info_dict = _unroll_frame_skip(
            self._env, state.atari_state, action, self.frame_skip
        )

        flat_latest_obs = self._flatten_single_obs(latest_obs)
        obs_stack = jnp.concatenate([state.obs_stack[1:], jnp.expand_dims(flat_latest_obs, axis=0)], axis=0)

        last_env_state = env_states[-1]
        if self.max_pooling and self.frame_skip > 1:
            image = self._env.render(last_env_state)
            prev_image = self._env.render(env_states[-2])
            latest_image = jnp.maximum(image, prev_image)
        else:
            latest_image = self._env.render(last_env_state)

        processed_image = preprocess_image(self, latest_image)
        image_stack = jnp.concatenate([state.image_stack[1:], jnp.expand_dims(processed_image, axis=0)], axis=0)

        reward = jnp.sum(rewards)
        if self.clip_reward:
            reward = jnp.sign(reward)
        terminated = terminations.any()
        truncated = truncations.any()
        # Autoreset (gym SAME_STEP): real reset(key), skipped under vmap when none done.
        done = jnp.logical_or(info_dict["env_done"], truncated)
        step_state = PixelAndObjectCentricState(atari_state, image_stack, obs_stack)
        out_obs, pixel_oc_state = speculative_cond(
            lambda done, state: done,
            lambda done, state: _reset_with_active(self, state.atari_state.key, done),
            lambda done, state: ((state.image_stack, state.obs_stack), state),
        )(done, step_state)
        return out_obs, pixel_oc_state, reward, terminated, truncated, info_dict

class PixelAndObjectObsWrapper(PixelAndObjectCentricWrapper):
    """
    Exactly the same as PixelAndObjectCentricWrapper, but return structured OC-obs instead of flattened array.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pixel_space = self._observation_space.spaces[0]
        object_space = spaces.stack_space(
            self._env.observation_space(), self.frame_stack_size
        )
        self._observation_space = spaces.Tuple((pixel_space, object_space))

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(
        self, key: chex.PRNGKey
    ) -> Tuple[Tuple[chex.Array, Any], PixelAndObjectCentricState]:
        return self._reset_active(key, True)

    @functools.partial(jax.jit, static_argnums=(0,))
    def _reset_active(
        self, key: chex.PRNGKey, active: chex.Array = True
    ) -> Tuple[Tuple[chex.Array, Any], PixelAndObjectCentricState]:
        obs, atari_state = _reset_with_active(self._env, key, active)
        image = self._env.render(atari_state.env_state)
        processed_image = preprocess_image(self, image)
        image_stack = jnp.stack([processed_image] * self.frame_stack_size)

        obs_stack = jax.tree.map(
            lambda leaf: jnp.stack([leaf] * self.frame_stack_size),
            obs,
        )

        new_state = PixelAndObjectCentricState(atari_state, image_stack, obs_stack)
        return (image_stack, obs_stack), new_state
    
    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        state: PixelAndObjectCentricState,
        action: int,
    ) -> Tuple[Tuple[chex.Array, chex.Array], PixelAndObjectCentricState, float, bool, bool, Dict[Any, Any]]:
        atari_state, latest_obs, env_states, rewards, terminations, truncations, info_dict = _unroll_frame_skip(
            self._env, state.atari_state, action, self.frame_skip
        )

        obs_stack = jax.tree.map(
            lambda stack_leaf, obs_leaf: jnp.concatenate(
                [stack_leaf[1:], jnp.expand_dims(obs_leaf, axis=0)], axis=0
            ),
            state.obs_stack,
            latest_obs,
        )

        last_env_state = env_states[-1]
        if self.max_pooling and self.frame_skip > 1:
            image = self._env.render(last_env_state)
            prev_image = self._env.render(env_states[-2])
            latest_image = jnp.maximum(image, prev_image)
        else:
            latest_image = self._env.render(last_env_state)

        processed_image = preprocess_image(self, latest_image)
        image_stack = jnp.concatenate([state.image_stack[1:], jnp.expand_dims(processed_image, axis=0)], axis=0)

        reward = jnp.sum(rewards)
        if self.clip_reward:
            reward = jnp.sign(reward)
        terminated = terminations.any()
        truncated = truncations.any()
        # Autoreset (gym SAME_STEP): real reset(key), skipped under vmap when none done.
        done = jnp.logical_or(info_dict["env_done"], truncated)
        step_state = PixelAndObjectCentricState(atari_state, image_stack, obs_stack)
        out_obs, pixel_oc_state = speculative_cond(
            lambda done, state: done,
            lambda done, state: _reset_with_active(self, state.atari_state.key, done),
            lambda done, state: ((state.image_stack, state.obs_stack), state),
        )(done, step_state)
        return out_obs, pixel_oc_state, reward, terminated, truncated, info_dict


class FlattenObservationWrapper(JaxtariWrapper):
    """
    A wrapper that flattens each leaf array in an observation Pytree.

    Compatible with all the other wrappers, flattens the observations whilst preserving the overarching structure (i.e. if the observation is a tuple of multiple observations, the flattened observation will be a tuple of flattened observations).
    """

    def __init__(self, env):
        super().__init__(env)

        # build the new (flattened) observation space
        original_space = self._env.observation_space()

        def flatten_space(space: spaces.Box) -> spaces.Box:
            # Create flattened low/high arrays by broadcasting the original bounds
            # and then reshaping. This preserves the bounds for each element.
            flat_low = np.broadcast_to(space.low, space.shape).flatten()
            flat_high = np.broadcast_to(space.high, space.shape).flatten()
            
            return spaces.Box(
                low=jnp.array(flat_low),
                high=jnp.array(flat_high),
                dtype=space.dtype
            )
        
        self._observation_space = jax.tree.map(
            flatten_space,
            original_space,
            is_leaf=lambda x: isinstance(x, spaces.Box)
        )

    def observation_space(self) -> spaces.Space:
        """Returns a space where each leaf array is flattened."""
        return self._observation_space

    def _process_obs(self, obs_tree: chex.ArrayTree) -> chex.ArrayTree:
        """Applies .flatten() to each leaf array in the pytree."""
        return jax.tree.map(lambda leaf: leaf.flatten(), obs_tree)

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[chex.ArrayTree, Any]:
        obs, state = self._env.reset(key)
        processed_obs = self._process_obs(obs)
        return processed_obs, state # State can be passed through directly

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        state: Any,
        action: int,
    ) -> Tuple[chex.ArrayTree, Any, float, bool, bool, Dict[str, Any]]:
        obs, next_state, reward, terminated, truncated, info = self._env.step(state, action)
        processed_obs = self._process_obs(obs)
        return processed_obs, next_state, reward, terminated, truncated, info


class NormalizeObservationWrapper(JaxtariWrapper):
    """
    A wrapper that normalizes each leaf in an observation Pytree.
    This wrapper is compatible with any observation structure (Pytrees).
    """

    def __init__(self, env, to_neg_one: bool = False, dtype=jnp.float16):
        super().__init__(env)
        self._to_neg_one = to_neg_one
        self._dtype = dtype

        original_space = self._env.observation_space()

        # Create Pytrees of the same structure as observations, but holding the low/high bounds.
        self._low = jax.tree.map(
            lambda s: jnp.array(s.low, dtype=s.dtype),
            original_space,
            is_leaf=lambda x: isinstance(x, spaces.Box)
        )
        self._high = jax.tree.map(
            lambda s: jnp.array(s.high, dtype=s.dtype),
            original_space,
            is_leaf=lambda x: isinstance(x, spaces.Box)
        )

        # The new observation space will have the same structure, but all leaves
        def _normalize_space(space: spaces.Box) -> spaces.Box:
            low_val = -1.0 if self._to_neg_one else 0.0
            return spaces.Box(
                low=low_val,
                high=1.0,
                shape=space.shape,
                dtype=self._dtype
            )

        self._observation_space = jax.tree.map(
            _normalize_space,
            original_space,
            is_leaf=lambda x: isinstance(x, spaces.Box)
        )

    def observation_space(self) -> spaces.Space:
        """Returns the normalized observation space where leaves are in [0, 1]."""
        return self._observation_space

    def _normalize_leaf(self, obs_leaf, low_leaf, high_leaf):
        """Helper function to normalize a single leaf array."""
        obs_leaf = obs_leaf.astype(self._dtype)
        
        # Calculate the range and scale for normalization
        range_leaf = high_leaf.astype(self._dtype) - low_leaf.astype(self._dtype)
        scale = 1.0 / jnp.where(range_leaf > 1e-8, range_leaf, 1.0)
        
        # Normalize to [0, 1]
        normalized_0_1 = (obs_leaf - low_leaf.astype(self._dtype)) * scale

        # Conditionally shift to [-1, 1] (static Python bool).
        final_normalized = 2.0 * normalized_0_1 - 1.0 if self._to_neg_one else normalized_0_1
        
        # Clip to ensure values are within the target range
        clip_low = -1.0 if self._to_neg_one else 0.0
        return jnp.clip(final_normalized, clip_low, 1.0)

    def _normalize_obs(self, obs: chex.ArrayTree) -> chex.ArrayTree:
        """
        Applies normalization to each leaf array in the observation pytree,
        robustly handling structural mismatches between observation and space Pytrees.
        """
        # Get the leaves of all pytrees. Since the number of leaves and their
        # order is guaranteed to be the same, we can work with the flat lists.
        obs_leaves = jax.tree.leaves(obs)
        low_leaves = jax.tree.leaves(self._low)
        high_leaves = jax.tree.leaves(self._high)

        # Apply the normalization to each corresponding leaf triplet.
        normalized_leaves = [
            self._normalize_leaf(o, l, h)
            for o, l, h in zip(obs_leaves, low_leaves, high_leaves)
        ]

        # Reconstruct the output pytree with the same structure as the input 'obs'.
        return jax.tree.unflatten(jax.tree.structure(obs), normalized_leaves)

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[chex.ArrayTree, Any]:
        obs, state = self._env.reset(key)
        normalized_obs = self._normalize_obs(obs)
        return normalized_obs, state

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        state: Any,
        action: int,
    ) -> Tuple[chex.ArrayTree, Any, float, bool, bool, Dict[str, Any]]:
        obs, next_state, reward, terminated, truncated, info = self._env.step(state, action)
        normalized_obs = self._normalize_obs(obs)
        return normalized_obs, next_state, reward, terminated, truncated, info


@struct.dataclass
class LogState:
    atari_state: Any # Can be any of the states from wrappers above
    episode_returns: float
    episode_lengths: int
    returned_episode_returns: float
    returned_episode_lengths: int

class LogWrapper(JaxtariWrapper):
    """Log episode returns and lengths. An episode ends when the wrapped env returns done=True.
    Uses env_reward from info when present (unclipped); otherwise uses the step reward.
    """

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(
        self, key: chex.PRNGKey
    ) -> Tuple[chex.Array, LogState]:
        obs, atari_state = self._env.reset(key)
        state = LogState(atari_state, 0.0, 0, 0.0, 0)
        return obs, state

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        state: LogState,
        action: int,
    ) -> Tuple[chex.Array, LogState, float, bool, bool, Dict[Any, Any]]:
        obs, atari_state, reward, terminated, truncated, info = self._env.step(state.atari_state, action)
        # use env_reward (unclipped/unchanged) for logging when available
        new_episode_return = state.episode_returns + info.get("env_reward", reward)
        new_episode_length = state.episode_lengths + 1
        # use env_done for logging when available (e.g. to ignore episodic_life)
        done = info.get("env_done", jnp.bool_(terminated))
        done = jnp.logical_or(done, truncated) # truncated episodes are considered done for logging purposes
        state = LogState(
            atari_state=atari_state,
            episode_returns=jnp.where(done, jnp.float32(0), jnp.float32(new_episode_return)),
            episode_lengths=jnp.where(done, jnp.int32(0), jnp.int32(new_episode_length)),
            returned_episode_returns=jnp.where(
                done, jnp.float32(new_episode_return), jnp.float32(state.returned_episode_returns)
            ),
            returned_episode_lengths=jnp.where(
                done, jnp.int32(new_episode_length), jnp.int32(state.returned_episode_lengths)
            ),
        )
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["returned_episode"] = done
        # Still need to return the actual/wrapped termination signal (affected by episodic life)
        return obs, state, reward, terminated, truncated, info

@struct.dataclass
class MultiRewardLogState:
    atari_state: Any # Can be any of the states from wrappers above
    episode_returns_env: float
    episode_returns: chex.Array
    episode_lengths: int
    returned_episode_returns_env: float
    returned_episode_returns: chex.Array
    returned_episode_lengths: int

class MultiRewardLogWrapper(JaxtariWrapper):
    """Log episode returns and lengths for multiple rewards. An episode ends when the wrapped env returns done=True.
    Apply MultiRewardWrapper to the core env when using this wrapper.
    Final logs: 'returned_episode_returns_0', ... for each reward function; env reward in 'returned_episode_env_returns'.
    """

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(
        self, key: chex.PRNGKey,
    ) -> Tuple[chex.Array, MultiRewardLogState]:
        obs, atari_state = self._env.reset(key)
        # Dummy step to get info structure 
        _, _, _, _, _, dummy_info = self._env.step(atari_state, 0)
        rewards_shape_provider = dummy_info.get("all_rewards", jnp.zeros(1))
        episode_returns_init = jnp.zeros_like(rewards_shape_provider)
        state = MultiRewardLogState(atari_state, 0.0, episode_returns_init, 0, 0.0, episode_returns_init, 0)
        return obs, state

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        state: MultiRewardLogState,
        action: int,
    ) -> Tuple[chex.Array, MultiRewardLogState, float, bool, bool, Dict[Any, Any]]:
        obs, atari_state, reward, terminated, truncated, info = self._env.step(state.atari_state, action)
        new_episode_return_env = state.episode_returns_env + info.get("env_reward", reward)
        all_rewards_step = info.get("all_rewards", jnp.zeros_like(state.episode_returns))
        new_episode_return = state.episode_returns + all_rewards_step
        new_episode_length = state.episode_lengths + 1
        done_ = info.get("env_done", jnp.bool_(terminated))
        state = MultiRewardLogState(
            atari_state=atari_state,
            episode_returns_env=jnp.where(done_, jnp.float32(0), jnp.float32(new_episode_return_env)),
            episode_returns=jnp.where(done_, jnp.zeros_like(state.episode_returns), new_episode_return),
            episode_lengths=jnp.where(done_, jnp.int32(0), jnp.int32(new_episode_length)),
            returned_episode_returns_env=jnp.where(
                done_, jnp.float32(new_episode_return_env), jnp.float32(state.returned_episode_returns_env)
            ),
            returned_episode_returns=jnp.where(
                done_, new_episode_return, state.returned_episode_returns
            ),
            returned_episode_lengths=jnp.where(
                done_, jnp.int32(new_episode_length), jnp.int32(state.returned_episode_lengths)
            ),
        )
        info["returned_episode_env_returns"] = state.returned_episode_returns_env
        for i, r in enumerate(new_episode_return):
            info[f"returned_episode_returns_{i}"] = state.returned_episode_returns[i]
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["returned_episode"] = done_
        return obs, state, reward, terminated, truncated, info


class ContinuousActionWrapper(JaxtariWrapper):
    """
    A wrapper that converts a continuous 3D action space into discrete Atari actions.

    Input action format:
        - r: [0, 1]           -> joystick magnitude (distance from center)
        - theta: [-pi, pi]    -> joystick direction in polar coordinates
        - fire: [0, 1]        -> binary fire signal
    Note:
        This wrapper assumes `full_action_space=True` in the underlying Jaxtari
        environment so that all 18 ALE actions are available.
    """

    def __init__(self, env: JaxtariWrapper, tau: float = 0.5):
        super().__init__(env)
        if not getattr(env, 'full_action_space', False):
            raise ValueError(
                "ContinuousActionWrapper requires full_action_space=True in the wrapped AtariWrapper. "
                "Please set full_action_space=True when creating the AtariWrapper."
            )
        self.tau = float(tau)
        # Surfaced so nested getattr checks / further wrappers see the full set.
        self.full_action_space = True
        self.continuous_action_space = spaces.Box(
            low=np.array([0.0, -np.pi, 0.0], dtype=np.float32),
            high=np.array([1.0, np.pi, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self._lookup = self._build_lookup_table()

    def action_space(self) -> spaces.Box:
        """Returns the continuous action space."""
        return self.continuous_action_space

    def _build_lookup_table(self) -> jax.Array:
        """Constructs a static 3D lookup table mapping joystick states to IDs.
        Grid dimensions (3 x 3 x 2): [Left(0)-Center(1)-Right(2) x Down(0)-Center(1)-Up(2) x Fire
        Off(0)-On(1)]
        """
        lookup = np.zeros((3, 3, 2), dtype=np.int32)
        lookup[1, 1, 0] = Action.NOOP
        lookup[1, 1, 1] = Action.FIRE

        lookup[0, 1, 0] = Action.LEFT
        lookup[2, 1, 0] = Action.RIGHT
        lookup[1, 0, 0] = Action.DOWN
        lookup[1, 2, 0] = Action.UP

        lookup[0, 0, 0] = Action.DOWNLEFT
        lookup[2, 0, 0] = Action.DOWNRIGHT
        lookup[0, 2, 0] = Action.UPLEFT
        lookup[2, 2, 0] = Action.UPRIGHT

        lookup[0, 1, 1] = Action.LEFTFIRE
        lookup[2, 1, 1] = Action.RIGHTFIRE
        lookup[1, 0, 1] = Action.DOWNFIRE
        lookup[1, 2, 1] = Action.UPFIRE
        lookup[0, 0, 1] = Action.DOWNLEFTFIRE
        lookup[2, 0, 1] = Action.DOWNRIGHTFIRE
        lookup[0, 2, 1] = Action.UPLEFTFIRE
        lookup[2, 2, 1] = Action.UPRIGHTFIRE

        return jnp.array(lookup)

    @functools.partial(jax.jit, static_argnums=(0,))
    def _convert(self, action: jax.Array) -> jax.Array:
        """
        Convert a continuous action (r, theta, fire) into a discrete ALE action index
        using a 3x3x2 discretization grid.

        ``action`` must have trailing shape ``(3,)`` (optionally batched as ``(..., 3)``).
        Use indexing instead of Python unpacking so scalar / 0-d inputs fail clearly.
        """
        action = jnp.asarray(action, dtype=jnp.float32)
        r = action[..., 0]
        theta = action[..., 1]
        fire = action[..., 2]

        # Calculate Cartesian Coordinates
        x = r * jnp.cos(theta)
        y = r * jnp.sin(theta)
        # Discretize x and y into {-1, 0, 1} based on threshold tau.
        # Shift values by +1 to translate into valid array indices {0, 1, 2}.
        x_idx = (
                (x > self.tau).astype(jnp.int32)
                - (x < -self.tau).astype(jnp.int32)
                + 1
        )
        y_idx = (
                (y > self.tau).astype(jnp.int32)
                - (y < -self.tau).astype(jnp.int32)
                + 1
        )
        # Discretize fire signal into binary state index {0, 1}
        fire_idx = (fire > self.tau).astype(jnp.int32)
        # Lookup discrete ALE action
        return self._lookup[x_idx, y_idx, fire_idx]

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(self, state: Any, action: jax.Array) -> Tuple:
        discrete_action = self._convert(action)
        return self._env.step(state, discrete_action)

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(self, key: Any) -> Tuple:
        return self._env.reset(key)

# Backward-compatible aliases from the jaxatari → jaxtari rename.
JaxatariWrapper = JaxtariWrapper


def __getattr__(name):
    # the detector-based wrapper lives in jaxtari.detection (lazy import avoids a circular import)
    if name in ("YOLOObjectCentricWrapper", "YOLOObjectCentricState"):
        from jaxtari import detection
        return getattr(detection, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
