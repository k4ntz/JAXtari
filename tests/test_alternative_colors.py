"""The alternative sprite pack's colour remap must keep greyscale brightness (issue #402)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jaxtari import paths
from jaxtari.rendering.alternative_colors import luma, remap_palette, remap_rgb


def _all_ish_colours():
    steps = np.arange(0, 256, 17)
    return np.stack(np.meshgrid(steps, steps, steps), -1).reshape(-1, 3).astype(np.uint8)


def test_remap_keeps_luma():
    rgb = _all_ish_colours()
    out = np.round(remap_rgb(rgb)).astype(np.uint8)
    assert np.abs(luma(out) - luma(rgb)).max() <= 1.0


def test_black_and_white_unchanged_and_colours_change():
    rgb = np.array([[0, 0, 0], [255, 255, 255], [142, 142, 142], [200, 72, 72]], np.uint8)
    out = remap_palette(rgb)
    assert (out[0] == 0).all() and (out[1] == 255).all()
    assert (out[2] != rgb[2]).any(), "greys get a tint"
    assert (out[3] != rgb[3]).any()


def test_jax_matches_numpy_and_keeps_alpha():
    rgba = np.concatenate([_all_ish_colours(), np.full((16 ** 3, 1), 255, np.uint8)], -1)
    np_out = remap_palette(rgba)
    jnp_out = np.asarray(remap_palette(jnp.asarray(rgba), xp=jnp))
    assert (np_out[:, 3] == 255).all() and (jnp_out[:, 3] == 255).all()
    assert np.abs(np_out.astype(int) - jnp_out.astype(int)).max() <= 1


def test_alternative_sprites_active(tmp_path, monkeypatch):
    canonical, legacy = tmp_path / "jaxtari", tmp_path / "jaxatari"
    canonical.mkdir()
    legacy.mkdir()
    monkeypatch.setattr(paths, "canonical_storage_dir", lambda: canonical)
    monkeypatch.setattr(paths, "legacy_storage_dir", lambda: legacy)

    assert not paths.alternative_sprites_active(canonical)
    (canonical / paths.ALT_SPRITES_MARKER_NAME).touch()
    assert paths.alternative_sprites_active(canonical)
    (canonical / paths.OWNERSHIP_MARKER_NAME).touch()
    assert not paths.alternative_sprites_active(canonical)
