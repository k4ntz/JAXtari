"""Observation contracts tested with a small asset-free game."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from jaxtari import spaces
from jaxtari import wrappers as w


@struct.dataclass
class Observation:
    coordinates: jax.Array
    score: jax.Array


@struct.dataclass
class State:
    step: jax.Array


class TinyGame:
    ACTION_SET = jnp.array([0], dtype=jnp.int32)

    def _observation(self, state):
        return Observation(
            jnp.full((2, 3), state.step, dtype=jnp.int16), state.step
        )

    def reset(self, key):
        state = State(jnp.int32(0))
        return self._observation(state), state

    def step(self, state, action):
        state = State(state.step + jnp.int32(1))
        return self._observation(state), state, jnp.float32(3), jnp.bool_(False), {}

    def observation_space(self):
        return spaces.Dict({
            "coordinates": spaces.Box(0, 100, (2, 3), jnp.int16),
            "score": spaces.Discrete(101),
        })

    def image_space(self):
        return spaces.Box(0, 255, (8, 6, 3), jnp.uint8)

    def action_space(self):
        return spaces.Discrete(1)

    def render(self, state):
        return jnp.full((8, 6, 3), state.step, dtype=jnp.uint8)


def atari():
    return w.AtariWrapper(TinyGame(), noop_max=0, first_fire=False)


@pytest.mark.parametrize("wrapper", [
    w.PixelObsWrapper, w.PixelAndObjectCentricWrapper, w.PixelAndObjectObsWrapper,
])
@pytest.mark.parametrize("resize", [False, True])
def test_grayscale_space_matches_reset_and_step(wrapper, resize):
    env = wrapper(atari(), grayscale=True, do_pixel_resize=resize,
                  pixel_resize_shape=(5, 4), frame_stack_size=2, frame_skip=1)
    space = env.observation_space()
    pixel_space = space if isinstance(space, spaces.Box) else space.spaces[0]
    expected = (2, 5, 4, 1) if resize else (2, 8, 6, 1)
    assert pixel_space.shape == expected
    obs, state = env.reset(jax.random.key(0))
    stepped = jax.jit(env.step)(state, jnp.int32(0))[0]
    for value in (obs, stepped):
        pixels = value if isinstance(space, spaces.Box) else value[0]
        assert pixels.shape == expected
        assert pixels.dtype == pixel_space.dtype
        assert bool(pixel_space.contains(pixels))


def test_structured_space_preserves_fields_and_stacks_arrays_and_discrete():
    env = w.PixelAndObjectObsWrapper(atari(), frame_stack_size=2, frame_skip=1)
    space = env.observation_space()
    assert isinstance(space.spaces[1], spaces.Dict)
    assert space.spaces[1].spaces["coordinates"].shape == (2, 2, 3)
    assert space.spaces[1].spaces["score"].shape == (2,)
    obs, state = env.reset(jax.random.key(0))
    stepped = jax.jit(env.step)(state, jnp.int32(0))[0]
    for value in (obs, stepped):
        assert isinstance(value[1], Observation)
        assert bool(space.contains(value))
        for declared, actual in zip(jax.tree.leaves(space), jax.tree.leaves(value), strict=True):
            assert declared.shape == actual.shape
            assert declared.dtype == actual.dtype
    sample = space.sample(jax.random.key(1))
    assert bool(space.contains(sample))


@pytest.mark.parametrize("clip_reward,expected", [(True, 1.0), (False, 6.0)])
def test_structured_wrapper_honors_reward_clipping(clip_reward, expected):
    env = w.PixelAndObjectObsWrapper(atari(), frame_skip=2, clip_reward=clip_reward)
    _, state = env.reset(jax.random.key(0))
    _, _, reward, _, _, info = jax.jit(env.step)(state, jnp.int32(0))
    assert float(reward) == expected
    assert float(info["env_reward"]) == 6.0


@pytest.mark.parametrize("wrapper", [
    w.ObjectCentricWrapper, w.PixelObsWrapper, w.PixelAndObjectCentricWrapper,
])
def test_flatten_preserves_declared_dtype_and_values(wrapper):
    inner = wrapper(atari(), frame_stack_size=2, frame_skip=1)
    env = w.FlattenObservationWrapper(inner)
    key = jax.random.key(0)
    original, original_state = inner.reset(key)
    flattened, state = env.reset(key)
    original_step = inner.step(original_state, jnp.int32(0))[0]
    flattened_step = jax.jit(env.step)(state, jnp.int32(0))[0]
    for source, result in ((original, flattened), (original_step, flattened_step)):
        for declared, actual, raw in zip(
            jax.tree.leaves(env.observation_space()), jax.tree.leaves(result),
            jax.tree.leaves(source), strict=True,
        ):
            assert actual.shape == declared.shape
            assert actual.dtype == declared.dtype == raw.dtype
            np.testing.assert_array_equal(actual, np.asarray(raw).flatten())
