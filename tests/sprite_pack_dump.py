"""Step games with the sprite pack XDG_DATA_HOME points at and save their game states.

Used by ``test_sprite_pack_equivalence.py`` (one process per pack, since the
sprite directory is resolved per process).

usage: XDG_DATA_HOME=<pack home> python tests/sprite_pack_dump.py OUT_DIR game [game ...]

For each game, saves OUT_DIR/<game>.npz with the flattened numeric game state
at steps 0, 150, 300 and 450 (fixed seed, fixed random actions). Games that
raise are recorded in OUT_DIR/errors.json instead.
"""

from __future__ import annotations

import json
import pathlib
import sys
import traceback

import jax
import jax.random as jr
import numpy as np

import jaxtari
from jaxtari.paths import get_base_sprite_dir

SEGMENT_STEPS = 150
NUM_SEGMENTS = 3


def _flatten(state) -> tuple[np.ndarray, list]:
    leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(state)]
    leaves = [x for x in leaves if np.issubdtype(x.dtype, np.number) or x.dtype == bool]
    signature = [[list(x.shape), str(x.dtype)] for x in leaves]
    flat = np.concatenate([x.astype(np.float64).ravel() for x in leaves]) if leaves else np.zeros(0)
    return flat, signature


def dump_game(game: str, out: pathlib.Path) -> None:
    env = jaxtari.make(game)
    space = env.action_space()

    @jax.jit
    def run(state, key):
        def body(carry, _):
            s, k = carry
            k, ka = jr.split(k)
            _, s, _, _, _ = env.step(s, space.sample(ka))
            return (s, k), None

        (state, key), _ = jax.lax.scan(body, (state, key), None, length=SEGMENT_STEPS)
        return state, key

    _, state = jax.jit(env.reset)(jr.PRNGKey(0))
    key = jr.PRNGKey(1)
    flat, signature = _flatten(state)
    states = [flat]
    for _ in range(NUM_SEGMENTS):
        state, key = run(state, key)
        states.append(_flatten(state)[0])
    np.savez_compressed(out / f"{game}.npz", states=np.stack(states), signature=json.dumps(signature))


def main() -> None:
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    games = sys.argv[2:]
    print("sprite dir:", get_base_sprite_dir(), flush=True)
    errors = {}
    for game in games:
        try:
            dump_game(game, out)
            print(f"{game:30s} ok", flush=True)
        except Exception as exc:  # recorded and compared by the test
            errors[game] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            print(f"{game:30s} FAIL {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    (out / "errors.json").write_text(json.dumps(errors, indent=2))


if __name__ == "__main__":
    main()
