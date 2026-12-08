"""
create_custom_sprites.py — builds the alternative sprite pack from the ROM sprites.

- Regular sprites  → solid rectangle of the median non-transparent pixel colour,
                     same width/height as the original.
- Background arrays → each colour gets a new hue at the same greyscale brightness
                      (jaxtari.rendering.alternative_colors), pixel by pixel, so walls,
                      mazes and playfields keep their layout and greyscale contrast (black
                      stays black); text, logos and other glyph-sized detail become solid
                      blocks.
- Files game logic reads (collision maps, hitbox sprites, exactly matched colours) keep
  what that logic depends on; see VERBATIM_IF_NAME_CONTAINS, SILHOUETTE_GLOBS and
  PINNED_COLOURS.
- .png previews are not copied: they are the original artwork and nothing loads them.

When this pack is installed, the renderer additionally remaps every on-screen colour the
same way (also colours that game code sets), see jaxtari.rendering.alternative_colors.

Usage:
    python scripts/create_custom_sprites.py [--hue-shift DEG] [--saturation-scale S]
                                            [--shift-regular-sprites]
                                            [--regular-sprite-hue-shift DEG]
                                            [--src DIR] [--dst DIR]

Defaults:
    --src  ~/.local/share/jaxtari/sprites  (falls back to ~/.local/share/jaxatari/sprites)
    --dst  ~/.local/share/jaxtari/custom_sprites
    --hue-shift        120   (degrees the background colours' hue is rotated, brightness kept)
    --saturation-scale 1.0   (scales the colourfulness; brightness is kept either way)
    --shift-regular-sprites disabled by default
    --regular-sprite-hue-shift 18 (degrees, only used when flag is enabled)
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from scipy import ndimage

try:
    from jaxtari.rendering.alternative_colors import ROTATION_DEG, remap_rgb
except ImportError:  # running from a checkout without the package installed
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from jaxtari.rendering.alternative_colors import ROTATION_DEG, remap_rgb

try:
    from jaxtari.paths import get_base_sprite_dir, canonical_storage_dir
except ImportError:  # running as a loose script without the package installed
    from platformdirs import user_data_dir

    def get_base_sprite_dir() -> str:
        preferred = Path(user_data_dir("jaxtari")) / "sprites"
        legacy = Path(user_data_dir("jaxatari")) / "sprites"
        if preferred.is_dir():
            return str(preferred)
        if legacy.is_dir():
            return str(legacy)
        return str(preferred)

    def canonical_storage_dir() -> Path:
        return Path(user_data_dir("jaxtari"))

DEFAULT_SRC = Path(get_base_sprite_dir())
DEFAULT_DST = canonical_storage_dir() / "custom_sprites"


# ---------------------------------------------------------------------------
# Files game logic reads (not only the renderer)
#
# The alternative pack must play exactly like the ROM pack, so data that game code turns
# into walls, hitboxes or spawn points keeps what that code depends on. Check a change
# here by running the same seed and actions with both packs and comparing game states.
# ---------------------------------------------------------------------------

# Collision maps are masks, not artwork: copied unchanged. (Alien, Bank Heist, Montezuma)
VERBATIM_IF_NAME_CONTAINS = "collision"

# Sprites whose exact shape matters (hitboxes, visible game state): keep the transparency
# mask, paint it in one new colour (see silhouette).
SILHOUETTE_GLOBS = (
    "montezuma/player/*.npy",            # player collision masks, per pose
    "montezuma/enemies/*.npy",           # spider, snake, bouncing skull
    "montezuma/enemies/**/*.npy",        # rolling skull animation
    "montezuma/items/key.npy",
    "montezuma/items/gem.npy",
    "montezuma/items/amulet.npy",
    "montezuma/items/sword.npy",
    "hauntedhouse/SpriteLight1.npy",     # light radius mask
    "airraid/building_stage_*.npy",      # damage stages: the outline is the game state
)

# Colours game code matches exactly; these pixels keep their colour while the rest is
# recoloured.
PINNED_COLOURS = {
    "miniature_golf/level_*.npy": [(210, 210, 64)],    # _WALL_RGB: course walls
}


def _matches(rel: Path, patterns) -> bool:
    return any(rel.match(p) for p in patterns)


def pinned_colours_for(rel: Path) -> list:
    return [c for pattern, cs in PINNED_COLOURS.items() if rel.match(pattern) for c in cs]


# ---------------------------------------------------------------------------
# Format helpers  (matches loadFrame logic in jax_rendering_utils.py)
# ---------------------------------------------------------------------------

def opaque_mask(arr: np.ndarray) -> np.ndarray:
    """
    Return a boolean mask of visible pixels for either format:
      - RGBA (H, W, 4): alpha > 0
      - RGB  (H, W, 3): not pure black (0,0,0) — same convention as loadFrame
    Works on 3D (single frame) and 4D (stacked frames) arrays.
    """
    if arr.shape[-1] == 4:
        return arr[..., 3] > 0
    else:  # 3-channel RGB, black == transparent
        return ~((arr[..., 0] == 0) & (arr[..., 1] == 0) & (arr[..., 2] == 0))


def median_color(arr: np.ndarray) -> np.ndarray:
    """Per-channel median over visible pixels; returns array matching channel count."""
    mask = opaque_mask(arr)
    visible = arr[mask]  # (N, C)
    if len(visible) == 0:
        mid = np.full(arr.shape[-1], 128, dtype=np.uint8)
        if arr.shape[-1] == 4:
            mid[3] = 255
        return mid
    result = np.median(visible, axis=0).astype(np.uint8)
    if arr.shape[-1] == 4:
        result[3] = 255  # force full alpha for the flat colour
    return result


def solid_rectangle(arr: np.ndarray, hue_shift_deg: float | None = None) -> np.ndarray:
    """
    Fill the entire bounding box with the median colour of the original visible pixels.
    The whole H×W area becomes fully opaque — no shape information is preserved.
    Handles single frames (H, W, C) and stacked batches (N, H, W, C).
    """
    if arr.ndim == 4:
        return np.stack([solid_rectangle(frame, hue_shift_deg) for frame in arr])
    key = padding_colour(arr)
    if key is not None:
        return _solid_rectangle_keyed(arr, key, hue_shift_deg)
    color = median_color(arr)
    if hue_shift_deg is not None:
        color = color.copy()
        color[:3] = np.round(remap_rgb(color[:3], hue_shift_deg)).astype(np.uint8)
    out = np.full_like(arr, color)
    # For RGBA, ensure alpha is fully opaque everywhere
    if arr.shape[-1] == 4:
        out[..., 3] = 255
    # For RGB, ensure no pure-black pixel (which means transparent) slips through
    # if the median happened to land on black, nudge it slightly
    else:
        is_black = (out[..., 0] == 0) & (out[..., 1] == 0) & (out[..., 2] == 0)
        if is_black.all():
            out[..., 0] = 1
    return out


def silhouette_colour(rgb: np.ndarray) -> np.ndarray:
    """
    A colour clearly different from RGB at the same greyscale brightness (new hue; greys
    get a tint). Black and white have no other colour of the same brightness, so they are
    moved slightly; a single-coloured sprite never comes out unchanged.
    """
    out = np.round(remap_rgb(rgb[:3], ROTATION_DEG)).astype(np.uint8)
    if (out == rgb[:3]).all():
        out = np.array([1, 0, 0], np.uint8) if not out.any() else np.array([255, 255, 225], np.uint8)
    return out


def silhouette(arr: np.ndarray) -> np.ndarray:
    """
    Keep exactly which pixels are visible but paint them all in one new colour.

    For sprites the game also uses as pixel-exact hitboxes. The colour is the median of the
    visible pixels passed through silhouette_colour. Transparent pixels are left untouched.
    Handles single frames (H, W, C) and stacked batches (N, H, W, C).
    """
    if arr.ndim == 4:
        return np.stack([silhouette(frame) for frame in arr])
    mask = opaque_mask(arr)
    if not mask.any():
        return arr.copy()
    out = arr.copy()
    out[mask, :3] = silhouette_colour(median_color(arr)[:3])
    return out


def padding_colour(frame: np.ndarray) -> np.ndarray | None:
    """
    Scene colour a sprite is padded with, if it has one.

    Some sprite files carry their scene colour around the object (Air Raid's enemies sit
    on the sky colour) and the game keys that colour out when it loads them. Filling such
    a sprite with its median colour would make it all padding and leave nothing to key.

    Only fully opaque sprites qualify. The padding is the colour all four corners share;
    failing that, opaque black on the border (Galaxian's aliens sit in black, but their
    legs reach two corners). Not simply the most common colour: a checker piece fills
    most of its tile, and keying it out would leave only the black square. The result is
    still a fully opaque rectangle of the same size.
    """
    if frame.shape[0] < 3 or frame.shape[1] < 3 or not opaque_mask(frame).all():
        return None
    corners = np.stack([frame[0, 0], frame[0, -1], frame[-1, 0], frame[-1, -1]])
    if (corners == corners[0]).all():
        key = corners[0]
    else:
        border = np.concatenate([frame[0], frame[-1], frame[1:-1, 0], frame[1:-1, -1]])
        border_black = (border[:, :3] == 0).all(axis=-1)
        if not border_black.any():
            return None
        key = border[border_black][0]
    if (frame == key).all():
        return None  # a single flat colour: nothing to key out
    return key


def _solid_rectangle_keyed(frame: np.ndarray, key: np.ndarray,
                           hue_shift_deg: float | None) -> np.ndarray:
    """Solid rectangle over the non-padding part of FRAME; the padding colour stays."""
    inner = opaque_mask(frame) & ~(frame == key).all(axis=-1)
    ys, xs = np.nonzero(inner)
    fill = solid_rectangle(frame[inner][None], hue_shift_deg)[0, 0]
    if (fill == key).all():
        fill = fill.copy()
        fill[0] = fill[0] + 1 if fill[0] < 255 else fill[0] - 1
    out = np.broadcast_to(key, frame.shape).copy()
    out[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = fill
    return out


DETAIL_MAX_H = 12   # glyph-sized: Atari text, logos and score digits are at most ~10 px tall
DETAIL_MAX_W = 48   # wide enough for a whole word or logo, far short of a lane or wall


def _mode_colour(pixels: np.ndarray) -> np.ndarray:
    colours, counts = np.unique(pixels, axis=0, return_counts=True)
    return colours[counts.argmax()]


def _block_detail(frame: np.ndarray, region: np.ndarray, local_bg: np.ndarray, depth: int) -> None:
    """In place: turn small clusters in REGION that differ from LOCAL_BG into solid blocks."""
    h, w = frame.shape[:2]
    flagged = region & opaque_mask(frame) & ~(frame == local_bg).all(axis=-1)
    labels, _ = ndimage.label(flagged, structure=np.ones((3, 3), dtype=bool))
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        comp = labels[sl] == i
        ch, cw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        on_edge = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w
        if ch <= DETAIL_MAX_H and cw <= DETAIL_MAX_W and not on_edge:
            frame[sl] = np.median(frame[sl][comp], axis=0).astype(frame.dtype)
        elif depth > 0:
            # A large structure (a wall, a box, a band): look for detail drawn on top of it.
            mask = np.zeros(flagged.shape, dtype=bool)
            mask[sl] = comp
            _block_detail(frame, mask, _mode_colour(frame[mask]), depth - 1)


def remove_small_detail(frame: np.ndarray) -> np.ndarray:
    """
    Replace text, logos, score digits and sprite-sized art in a background by solid blocks.

    A pixel is detail when it differs from its row's most common value. Each 8-connected
    cluster of detail that is glyph-sized (at most DETAIL_MAX_H x DETAIL_MAX_W) and does
    not touch the frame edge becomes a block of its median colour, the same treatment
    regular sprites get. Larger clusters (walls, mazes, lanes, terrain) stay as they are,
    but are searched again with their own main colour as the background, which catches
    text drawn inside a box or on a band.
    """
    out = frame.copy()
    row_bg = np.stack([_mode_colour(row) for row in frame])            # (H, C)
    local_bg = np.broadcast_to(row_bg[:, None, :], frame.shape)
    # The image's main colour is floor or sky, never detail. Without this, floor pixels
    # in rows where a wall colour dominates (maze openings) would be blocked out.
    main = _mode_colour(frame.reshape(-1, frame.shape[-1]))
    region = ~(frame == main).all(axis=-1)
    _block_detail(out, region, local_bg, depth=2)
    return out


def recolor_background(arr: np.ndarray, hue_shift_deg: float, sat_scale: float,
                       pinned: list | None = None) -> np.ndarray:
    """
    Recolor a background pixel by pixel, keeping its spatial structure.

    Every distinct colour gets a new hue at the same greyscale brightness (remap_rgb), so
    walls, mazes, lanes and playfields stay where they are and greyscale observations keep
    their contrast. Black stays black and the alpha channel is
    kept exactly, so transparent and black areas (and anything game code derives from
    them) are unchanged. Fully transparent pixels keep their RGB values too, and pixels
    in a PINNED colour (one that game code matches exactly) are left as they are.

    An earlier version flood-filled whole rows with the row's most common non-black
    colour. That painted black playfields in the wall colour (Breakout's grey background,
    issue #402) and erased vertical structure such as Alien's maze. A later HSV hue
    rotation changed brightness by up to ~100 grey levels, which can cost the same contrast.

    Text, logos and other glyph-sized detail are blocked out first (remove_small_detail).

    Handles single frames (H, W, C) and stacked batches (N, H, W, C).
    """
    original = arr
    pin = np.zeros(arr.shape[:-1], dtype=bool)
    for colour in pinned or ():
        pin |= (arr[..., :3] == np.asarray(colour, dtype=arr.dtype)).all(axis=-1)

    if arr.ndim == 4:
        arr = np.stack([remove_small_detail(frame) for frame in arr])
    else:
        arr = remove_small_detail(arr)
    transparent = ~opaque_mask(arr)   # after detail removal, so its blocks stay solid
    out = arr.copy()
    rgb = arr[..., :3].reshape(-1, 3)
    colours, inverse = np.unique(rgb, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)

    mapped = np.round(remap_rgb(colours, hue_shift_deg, sat_scale)).astype(np.uint8)

    black = (colours == 0).all(axis=1)
    mapped[black] = 0
    # A non-black colour must stay non-black (black means "transparent" for RGB sprites).
    mapped[~black & (mapped == 0).all(axis=1)] = 1

    out[..., :3] = mapped[inverse].reshape(arr.shape[:-1] + (3,))
    out[transparent] = arr[transparent]
    out[pin] = original[pin]
    return out


def process_sprites(
    src: Path,
    dst: Path,
    hue_shift: float,
    sat_scale: float,
    shift_regular_sprites: bool,
    regular_sprite_hue_shift: float,
):
    npy_files = list(src.rglob("*.npy"))
    png_files = list(src.rglob("*.png"))
    print(f"Found {len(npy_files)} .npy files and {len(png_files)} .png files under {src}")

    for src_path in npy_files:
        rel = src_path.relative_to(src)
        dst_path = dst / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        arr = np.load(src_path)

        # Treat as background if named "background.npy", inside a "bg/" dir,
        # or if the frame is full-screen sized (largest dimension > 100px)
        frame = arr if arr.ndim == 3 else arr[0]
        is_background = (
            src_path.stem == "background"
            or "bg" in src_path.parts
            or (frame.ndim == 3 and frame.shape[0] > 100 and frame.shape[1] > 100)
        )

        if VERBATIM_IF_NAME_CONTAINS in src_path.stem.lower():
            out_arr = arr
        elif _matches(rel, SILHOUETTE_GLOBS):
            out_arr = silhouette(arr)
        elif is_background:
            out_arr = recolor_background(arr, hue_shift, sat_scale, pinned_colours_for(rel))
        else:
            out_arr = solid_rectangle(
                arr,
                hue_shift_deg=regular_sprite_hue_shift if shift_regular_sprites else None,
            )

        np.save(dst_path, out_arr)

    # The .png files are previews of the original sprites. No game loads them, and copying
    # them would ship the original artwork in the alternative pack, so leave them out.
    if png_files:
        print(f"Skipped {len(png_files)} .png preview files (original artwork, unused at runtime)")

    version = src / ".version"
    if version.exists():
        shutil.copy2(version, dst / ".version")

    print(f"Done. Custom sprites written to {dst}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC,
                        help="Source sprites directory")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST,
                        help="Destination custom_sprites directory")
    parser.add_argument("--hue-shift", type=float, default=ROTATION_DEG,
                        help="Hue rotation of background colours at constant brightness "
                             "(degrees, default 120)")
    parser.add_argument("--saturation-scale", type=float, default=1.0,
                        help="Colourfulness multiplier for backgrounds at constant brightness (default 1.0)")
    parser.add_argument(
        "--shift-regular-sprites",
        action="store_true",
        help="If set, also hue-shift regular (non-background) sprites.",
    )
    parser.add_argument(
        "--regular-sprite-hue-shift",
        type=float,
        default=18.0,
        help="Hue rotation in degrees for regular sprites when --shift-regular-sprites is set (default 18).",
    )
    args = parser.parse_args()

    if not args.src.exists():
        raise SystemExit(f"Source directory not found: {args.src}\n"
                         "Run `python -m jaxtari.install_sprites` first.")

    if args.dst.exists():
        print(f"Destination {args.dst} already exists — overwriting changed files.")

    process_sprites(
        args.src,
        args.dst,
        args.hue_shift,
        args.saturation_scale,
        args.shift_regular_sprites,
        args.regular_sprite_hue_shift,
    )


if __name__ == "__main__":
    main()
