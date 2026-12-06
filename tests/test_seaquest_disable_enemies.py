"""Seaquest `disable_enemies`: enemies are inert and hidden, divers keep spawning as in the base game."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxtari

NOOP, RIGHTFIRE, LEFTFIRE, DOWN = 0, 11, 12, 5


def _rollout(mods, actions):
    env = jaxtari.make("seaquest", mods=mods)
    _, state = env.reset(jax.random.PRNGKey(0))

    def body(state, action):
        obs, state, reward, done, _ = env.step(state, action)
        enemies_in_state = jnp.sum(state.shark_positions[:, 2] != 0) + jnp.sum(
            state.sub_positions[:, 2] != 0)
        return state, (state.diver_positions, state.shark_positions, state.sub_positions,
                       state.lives, reward, enemies_in_state, jnp.sum(obs.enemies.active))

    _, out = jax.lax.scan(jax.jit(body), state, jnp.asarray(actions, dtype=jnp.int32))
    return [np.asarray(x) for x in out]


def _diver_spawns(divers):
    active = divers[:, :, 2] != 0
    return int(np.sum(active[1:] & ~active[:-1]))


@pytest.fixture(scope="module")
def patrol_actions():
    # Dive, then patrol left/right while firing; re-dive every 1500 steps.
    t = np.arange(6000)
    return np.where(t % 1500 < 60, DOWN, np.where((t // 120) % 2 == 0, RIGHTFIRE, LEFTFIRE))


def test_noop_matches_base_game():
    """Without player interaction the enemy and diver dynamics equal the base game exactly."""
    actions = np.full(3000, NOOP)
    base = _rollout([], actions)
    mod = _rollout(["disable_enemies"], actions)
    assert base[3].min() == base[3][0], "base player must survive for the comparison"
    for b, m in zip(base[:3], mod[:3]):  # divers, sharks, subs
        np.testing.assert_array_equal(b, m)
    assert _diver_spawns(mod[0]) > 4


def test_divers_keep_spawning_while_diving(patrol_actions):
    divers, _, _, lives, rewards, enemies_in_state, enemies_observed = _rollout(
        ["disable_enemies"], patrol_actions)
    active = divers[:, :, 2] != 0
    new = active[1:] & ~active[:-1]
    # Spawns in the first life must not stop after the opening wave.
    first_life_end = int(np.argmax(lives < lives[0])) or len(lives)
    late_spawns = int(np.sum(new[1000:first_life_end]))
    assert late_spawns >= 4, f"only {late_spawns} diver spawns after step 1000 in the first life"
    # Enemies are simulated but inert: never observed, never shot (no reward).
    assert enemies_in_state.max() > 0
    assert enemies_observed.max() == 0
    assert rewards.sum() == 0
