"""Palette-indexed SVG sprite atlas builder for JAXAtari animations.

Converts 2D palette-ID masks (from JaxRenderingUtils SHAPE_MASKS / BACKGROUND)
into ultra-compact SVG path geometry grouped by palette color index. Because
geometry references palette indices rather than hard-coded hex strings, the
web player can render authentic Atari 2600 colors by default while allowing
instant per-game palette overrides.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np


def rgb_to_hex(rgb) -> str:
    r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
    return f"#{r:02x}{g:02x}{b:02x}"


def mask_to_color_paths(mask: np.ndarray, transparent_id: int) -> List[List]:
    """Convert a 2D (H, W) integer palette-ID mask into [[color_id, svg_d], ...].

    Uses horizontal run-length encoding followed by vertical merging of
    identical (x, width, color_id) spans across consecutive rows so rectangular
    Atari sprites (paddles, balls, walls, HUD bars) collapse into 1-2 subpaths.
    """
    mask_np = np.asarray(mask, dtype=np.int32)
    h, w = mask_np.shape
    # color_id -> list of [x, y, rw, rh]
    rects_by_color: Dict[int, List[List[int]]] = {}
    # Active vertical spans from previous row: (x, rw, color_id) -> rect list
    active: Dict[Tuple[int, int, int], List[int]] = {}

    for y in range(h):
        row = mask_np[y]
        next_active: Dict[Tuple[int, int, int], List[int]] = {}
        x = 0
        while x < w:
            cid = int(row[x])
            x_end = x + 1
            while x_end < w and int(row[x_end]) == cid:
                x_end += 1
            if cid != transparent_id:
                rw = x_end - x
                key = (x, rw, cid)
                prev = active.get(key)
                if prev is not None:
                    prev[3] += 1
                    next_active[key] = prev
                else:
                    rect = [x, y, rw, 1]
                    rects_by_color.setdefault(cid, []).append(rect)
                    next_active[key] = rect
            x = x_end
        active = next_active

    paths: List[List] = []
    for cid in sorted(rects_by_color.keys()):
        segs = [f"M{x} {y}h{rw}v{rh}h-{rw}z" for x, y, rw, rh in rects_by_color[cid]]
        paths.append([cid, "".join(segs)])
    return paths


class SpriteAtlas:
    """Deduplicating atlas of palette-indexed SVG sprites."""

    def __init__(self, palette: np.ndarray, transparent_id: int):
        pal = np.asarray(palette)
        if pal.ndim == 2 and pal.shape[1] == 1:
            pal = np.repeat(pal, 3, axis=1)
        self.palette: List[str] = [rgb_to_hex(c) for c in pal]
        self.transparent_id: int = int(transparent_id)
        self._hash_to_id: Dict[str, str] = {}
        self.sprites: Dict[str, dict] = {}

    def register(self, mask: np.ndarray, prefix: str = "s") -> Optional[str]:
        """Register a 2D palette-ID mask; returns None if completely transparent."""
        arr = np.ascontiguousarray(np.asarray(mask, dtype=np.int32))
        if np.all(arr == self.transparent_id):
            return None
        key = f"{prefix}:{arr.shape[0]}x{arr.shape[1]}:" + hashlib.blake2b(
            arr.tobytes(), digest_size=8
        ).hexdigest()
        existing = self._hash_to_id.get(key)
        if existing is not None:
            return existing
        sid = f"{prefix}{len(self._hash_to_id)}"
        paths = mask_to_color_paths(arr, self.transparent_id)
        if not paths:
            return None
        self._hash_to_id[key] = sid
        self.sprites[sid] = {
            "w": int(arr.shape[1]),
            "h": int(arr.shape[0]),
            "p": paths,
        }
        return sid

    def to_dict(self) -> dict:
        return {
            "palette": self.palette,
            "sprites": self.sprites,
        }
