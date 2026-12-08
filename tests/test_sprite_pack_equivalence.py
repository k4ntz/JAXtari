"""ROM pack vs alternative pack: game logic must not depend on the sprite pack.

Some games read sprite files in their logic (collision maps, sprite shapes as
hitboxes, exact colour matches). If the alternative pack changes such a file,
the game plays differently with it. This test steps every game with both packs
(same seed, same actions) and requires identical game states. Images may differ.

Opt-in: runs only with ``--sprite-packs`` and needs both packs installed into
separate data homes:

    JAXTARI_ROM_PACK_HOME=<XDG_DATA_HOME with the ROM pack>
    JAXTARI_ALT_PACK_HOME=<XDG_DATA_HOME with the alternative pack>
    pytest --sprite-packs [--game breakout,pong] tests/test_sprite_pack_equivalence.py

In CI this is the "Sprite pack equivalence" workflow (weekly, manual, or the
``sprite-packs`` PR label).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.sprite_packs

DUMP_SCRIPT = Path(__file__).with_name("sprite_pack_dump.py")
PACK_MARKERS = {
    "rom": ".ownership_confirmed",
    "alt": ".alternative_sprites_installed",
}
DUMP_TIMEOUT_S = 3 * 3600


def _selected_games(config) -> list[str]:
    games_dir = Path(__file__).resolve().parent.parent / "src" / "jaxtari" / "games"
    games = sorted(p.stem.removeprefix("jax_") for p in games_dir.glob("jax_*.py"))
    option = config.getoption("--game")
    if option:
        wanted = {g.strip().lower().replace("_", "").replace("-", "") for g in option.split(",") if g.strip()}
        games = [g for g in games if g.replace("_", "") in wanted]
    return games


def _pack_home(name: str) -> Path:
    env = f"JAXTARI_{name.upper()}_PACK_HOME"
    value = os.environ.get(env)
    if not value:
        pytest.skip(f"{env} is not set")
    home = Path(value)
    marker = home / "jaxtari" / PACK_MARKERS[name]
    assert marker.exists(), f"{env}={home} does not hold the {name} pack (missing {marker})"
    return home


@pytest.fixture(scope="session")
def pack_dumps(request, tmp_path_factory) -> dict[str, Path]:
    homes = {name: _pack_home(name) for name in PACK_MARKERS}
    games = _selected_games(request.config)
    out_root = tmp_path_factory.mktemp("sprite_pack_dumps")

    procs = {}
    for name, home in homes.items():
        env = dict(os.environ, XDG_DATA_HOME=str(home), JAXTARI_SKIP_SPRITE_UPDATE="1")
        log = open(out_root / f"{name}.log", "w")
        procs[name] = (
            subprocess.Popen(
                [sys.executable, str(DUMP_SCRIPT), str(out_root / name), *games],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            ),
            log,
        )
    for name, (proc, log) in procs.items():
        proc.wait(timeout=DUMP_TIMEOUT_S)
        log.close()
        assert proc.returncode == 0, (
            f"{name} dump failed (exit {proc.returncode}):\n" + (out_root / f"{name}.log").read_text()[-4000:]
        )
    return {name: out_root / name for name in PACK_MARKERS}


def _load(dump_dir: Path, game: str):
    errors = json.loads((dump_dir / "errors.json").read_text())
    if game in errors:
        return None, errors[game]
    data = np.load(dump_dir / f"{game}.npz")
    return (data["states"], str(data["signature"])), None


def test_game_state_identical_with_both_packs(game_name, pack_dumps):
    rom, rom_error = _load(pack_dumps["rom"], game_name)
    alt, alt_error = _load(pack_dumps["alt"], game_name)

    if rom_error is not None:
        pytest.skip(f"{game_name} fails with the ROM pack too, not a pack difference:\n{rom_error[:500]}")
    assert alt_error is None, f"{game_name} fails only with the alternative pack:\n{alt_error}"

    (rom_states, rom_sig), (alt_states, alt_sig) = rom, alt
    assert rom_sig == alt_sig, f"{game_name}: game state structure differs between packs"
    for checkpoint, (a, b) in enumerate(zip(rom_states, alt_states)):
        assert np.array_equal(a, b, equal_nan=True), (
            f"{game_name}: game state differs between packs at step {checkpoint * 150} "
            f"({int((a != b).sum())} of {a.size} values)"
        )
