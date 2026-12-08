"""Brightness-preserving colour remap for the alternative (non-ROM) sprite pack.

Every colour keeps its greyscale brightness (BT.601 luma, the weights ALE / OpenCV greyscale
preprocessing use) and only its hue changes: the chroma (Cb, Cr) is rotated in YCbCr while
Y stays fixed. Greys, which have no hue to rotate, get a tint at the same brightness. Where a
rotated colour would leave the RGB cube, its chroma is scaled down, which does not change Y
either. Black and white have no room for chroma and stay black and white.

So greyscale observations see the same contrast as with the ROM sprites (issue #402: a grey
instead of a black Breakout background broke greyscale DQN training), while in colour the
games look different.

It is used twice:
- scripts/create_custom_sprites.py recolours backgrounds and silhouettes with it when it
  builds the alternative pack;
- JaxRenderingUtils.render_from_palette applies it to the palette of every frame when the
  alternative pack is installed, which also reaches colours that game code sets itself.
  Pack colours are therefore rotated twice; at the default 120 degrees every colour ends up
  120 or 240 degrees away from the original hue, never close to it.
"""
import numpy as np

ROTATION_DEG = 120.0   # chroma rotation
GREY_TINT = 28.0       # chroma given to greys (Cb/Cr units)
GREY_TINT_DEG = 200.0  # direction of that tint in the Cb/Cr plane
_GREY_CHROMA = 4.0     # colours with less chroma than this count as grey

_KR, _KG, _KB = 0.299, 0.587, 0.114


def luma(rgb, xp=np):
    """BT.601 luma of (..., 3) RGB values."""
    rgb = rgb.astype(xp.float32)
    return _KR * rgb[..., 0] + _KG * rgb[..., 1] + _KB * rgb[..., 2]


def remap_rgb(rgb, rotation_deg: float = ROTATION_DEG, chroma_scale: float = 1.0, xp=np):
    """
    Remap (..., 3) RGB values (0-255) to new colours with the same luma.

    xp is the array module (numpy or jax.numpy). Returns float values in [0, 255]; round
    and cast to the dtype you need.
    """
    c = rgb.astype(xp.float32)
    y = luma(c, xp)
    cb = (c[..., 2] - y) * 0.564
    cr = (c[..., 0] - y) * 0.713

    a = np.deg2rad(rotation_deg)
    cb, cr = cb * np.cos(a) - cr * np.sin(a), cb * np.sin(a) + cr * np.cos(a)
    cb, cr = cb * chroma_scale, cr * chroma_scale

    grey = xp.hypot(cb, cr) < _GREY_CHROMA
    t = np.deg2rad(GREY_TINT_DEG)
    cb = xp.where(grey, GREY_TINT * np.cos(t), cb)
    cr = xp.where(grey, GREY_TINT * np.sin(t), cr)

    # RGB offset from the grey of the same luma, per channel
    dr = cr / 0.713
    db = cb / 0.564
    dg = -(_KR * dr + _KB * db) / _KG
    d = xp.stack([dr, dg, db], axis=-1)

    # Largest factor in [0, 1] that keeps y + factor * d inside [0, 255]
    yy = y[..., None]
    safe_d = xp.where(d == 0, 1.0, d)
    room = xp.where(d > 0, (255.0 - yy) / safe_d, xp.where(d < 0, -yy / safe_d, xp.inf))
    factor = xp.clip(xp.min(room, axis=-1), 0.0, 1.0)
    return xp.clip(yy + factor[..., None] * d, 0.0, 255.0)


def remap_palette(palette, rotation_deg: float = ROTATION_DEG, xp=np):
    """Remap the RGB channels of a (N, 3) or (N, 4) palette; other channels are kept."""
    new_rgb = xp.round(remap_rgb(palette[..., :3], rotation_deg, xp=xp)).astype(palette.dtype)
    if palette.shape[-1] == 3:
        return new_rgb
    return xp.concatenate([new_rgb, palette[..., 3:]], axis=-1)
