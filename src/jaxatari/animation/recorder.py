"""Hybrid scene recorder for JAXAtari environments.

Wraps any game renderer's `JaxRenderingUtils` instance (`renderer.jr`) with a
`RecordingRenderingUtils` proxy under `jax.disable_jit()`, intercepting every
draw primitive (`render_at`, `render_at_clipped`, `render_at_batch`,
`render_bar`, `draw_rects`, `draw_ladders`, `render_grid_inverse`,
`render_from_palette`) across all 60+ JAXAtari games with zero per-game code.

Simultaneously extracts semantic `ObjectObservation` entities from
`env._get_observation(state)` and auto-tags drawn sprites with semantic names
(`player`, `enemy`, `ball`, etc.) so blog figures can hover, highlight, prune,
or attach live concept arrows and heatmaps to individual game objects.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jaxatari.environment import ObjectObservation
from jaxatari.animation.svg_atlas import SpriteAtlas


def extract_semantic_objects(obs: Any) -> Dict[str, dict]:
    """Flatten an environment observation PyTree into named semantic objects.

    Returns a mapping `name -> {x, y, w, h, cx, cy, active, visual_id, state, orientation}`
    for every active (or tracked) `ObjectObservation`, plus scalar score/HUD
    fields under a separate dict when called via `extract_obs_metadata`.
    """
    objects: Dict[str, dict] = {}

    def _visit(prefix: str, node: Any):
        if isinstance(node, ObjectObservation):
            x = np.asarray(node.x)
            y = np.asarray(node.y)
            w = np.asarray(node.width)
            h = np.asarray(node.height)
            act = np.asarray(node.active)
            vid = np.asarray(node.visual_id)
            st = np.asarray(node.state)
            ori = np.asarray(node.orientation)
            if x.ndim == 0:
                xf, yf, wf, hf = float(x), float(y), float(w), float(h)
                objects[prefix] = {
                    "x": round(xf, 2),
                    "y": round(yf, 2),
                    "w": round(wf, 2),
                    "h": round(hf, 2),
                    "cx": round(xf + wf * 0.5, 2),
                    "cy": round(yf + hf * 0.5, 2),
                    "active": int(act),
                    "visual_id": int(vid),
                    "state": int(st),
                    "orientation": round(float(ori), 2),
                }
            else:
                for i in range(x.shape[0]):
                    xf, yf, wf, hf = float(x[i]), float(y[i]), float(w[i]), float(h[i])
                    objects[f"{prefix}_{i}"] = {
                        "x": round(xf, 2),
                        "y": round(yf, 2),
                        "w": round(wf, 2),
                        "h": round(hf, 2),
                        "cx": round(xf + wf * 0.5, 2),
                        "cy": round(yf + hf * 0.5, 2),
                        "active": int(act[i]) if act.ndim > 0 else int(act),
                        "visual_id": int(vid[i]) if vid.ndim > 0 else int(vid),
                        "state": int(st[i]) if st.ndim > 0 else int(st),
                        "orientation": round(float(ori[i]) if ori.ndim > 0 else float(ori), 2),
                    }
            return

        if hasattr(node, "__dataclass_fields__"):
            for fname in node.__dataclass_fields__:
                key = f"{prefix}.{fname}" if prefix else fname
                _visit(key, getattr(node, fname))
        elif isinstance(node, dict):
            for k, v in node.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                _visit(key, v)
        elif isinstance(node, (tuple, list)) and hasattr(node, "_fields"):
            for fname in node._fields:
                key = f"{prefix}.{fname}" if prefix else fname
                _visit(key, getattr(node, fname))

    _visit("", obs)
    return objects


def extract_scalar_fields(obs: Any) -> Dict[str, float]:
    """Extract scalar (non-ObjectObservation) fields like score_player, score_enemy."""
    scalars: Dict[str, float] = {}

    def _visit(prefix: str, node: Any):
        if isinstance(node, ObjectObservation):
            return
        if hasattr(node, "__dataclass_fields__"):
            for fname in node.__dataclass_fields__:
                key = f"{prefix}.{fname}" if prefix else fname
                _visit(key, getattr(node, fname))
        elif isinstance(node, dict):
            for k, v in node.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                _visit(key, v)
        elif isinstance(node, (int, float, np.number)):
            scalars[prefix] = float(node)
        elif isinstance(node, (jnp.ndarray, np.ndarray)) and np.asarray(node).ndim == 0:
            val = np.asarray(node).item()
            if isinstance(val, (int, float, bool, np.number)):
                scalars[prefix] = int(val) if isinstance(val, (int, bool, np.integer)) else round(float(val), 3)

    _visit("", obs)
    return scalars


def _match_object_tag(x: float, y: float, w: float, h: float, objects: Dict[str, dict]) -> Optional[str]:
    """Match a drawn sprite bounding box to its closest active ObjectObservation."""
    best_name = None
    best_score = 1e9
    cx = x + w * 0.5
    cy = y + h * 0.5
    for name, obj in objects.items():
        if not obj.get("active", 1):
            continue
        ow, oh = obj["w"], obj["h"]
        # Require reasonable size compatibility (prevents walls/HUD digits matching tiny ball)
        if ow <= 0 or oh <= 0:
            continue
        if max(w, ow) / max(min(w, ow), 1.0) > 2.5 or max(h, oh) / max(min(h, oh), 1.0) > 2.5:
            continue
        dist = abs(cx - obj["cx"]) + abs(cy - obj["cy"])
        if dist < best_score and dist <= max(8.0, 0.75 * (ow + oh)):
            best_score = dist
            best_name = name
    return best_name


class RecordingRenderingUtils:
    """Transparent proxy around `JaxRenderingUtils` that logs every draw command."""

    def __init__(self, base_jr, atlas: SpriteAtlas):
        self._base = base_jr
        self._atlas = atlas
        self.bg_id: Optional[str] = None
        self.draws: List[dict] = []
        self.palette_updates: Optional[List[List[int]]] = None

    def reset_frame(self):
        self.bg_id = None
        self.draws = []
        self.palette_updates = None

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def create_object_raster(self, pre_rendered_bg: jnp.ndarray) -> jnp.ndarray:
        self.bg_id = self._atlas.register(np.asarray(pre_rendered_bg), prefix="bg")
        return self._base.create_object_raster(pre_rendered_bg)

    def _record_sprite(self, x, y, sprite_mask, flip_horizontal=False, flip_vertical=False, flip_offset=jnp.array([0, 0])):
        fh = bool(np.asarray(flip_horizontal))
        fv = bool(np.asarray(flip_vertical))
        fo = np.asarray(flip_offset)
        xf = float(np.asarray(x)) - (float(fo[0]) if fh else 0.0)
        yf = float(np.asarray(y)) - (float(fo[1]) if fv else 0.0)
        mask_np = np.asarray(sprite_mask)
        if fh:
            mask_np = np.flip(mask_np, axis=1)
        if fv:
            mask_np = np.flip(mask_np, axis=0)
        sid = self._atlas.register(mask_np, prefix="s")
        if sid is not None:
            self.draws.append({
                "s": sid,
                "x": int(round(xf)),
                "y": int(round(yf)),
                "w": int(mask_np.shape[1]),
                "h": int(mask_np.shape[0]),
            })

    def render_at(self, object_raster, x, y, sprite_mask, flip_horizontal=False, flip_vertical=False, flip_offset=jnp.array([0, 0])):
        self._record_sprite(x, y, sprite_mask, flip_horizontal, flip_vertical, flip_offset)
        return self._base.render_at(object_raster, x, y, sprite_mask, flip_horizontal, flip_vertical, flip_offset)

    def render_at_clipped(self, object_raster, x, y, sprite_mask, flip_horizontal=False, flip_vertical=False, flip_offset=jnp.array([0, 0])):
        self._record_sprite(x, y, sprite_mask, flip_horizontal, flip_vertical, flip_offset)
        return self._base.render_at_clipped(object_raster, x, y, sprite_mask, flip_horizontal, flip_vertical, flip_offset)

    def render_at_batch(self, raster, x, y, masks):
        xs = np.asarray(x)
        ys = np.asarray(y)
        ms = np.asarray(masks)
        for i in range(ms.shape[0]):
            sid = self._atlas.register(ms[i], prefix="s")
            if sid is not None:
                self.draws.append({
                    "s": sid,
                    "x": int(round(float(xs[i]))),
                    "y": int(round(float(ys[i]))),
                    "w": int(ms.shape[2]),
                    "h": int(ms.shape[1]),
                })
        return self._base.render_at_batch(raster, x, y, masks)

    def render_label(self, object_raster, x, y, digits, digit_masks, spacing, max_digits=2):
        digs = np.asarray(digits)
        dmasks = np.asarray(digit_masks)
        x0, y0 = int(np.asarray(x)), int(np.asarray(y))
        for i in range(int(max_digits)):
            d = int(digs[i])
            self._record_sprite(x0 + i * int(spacing), y0, dmasks[d])
        return self._base.render_label(object_raster, x, y, digits, digit_masks, spacing, max_digits)

    def render_label_selective(self, object_raster, x, y, all_digits, digit_id_masks, start_index, num_to_render, spacing=16, max_digits_to_render=2, right_align=False):
        digs = np.asarray(all_digits)
        dmasks = np.asarray(digit_id_masks)
        x0, y0 = int(np.asarray(x)), int(np.asarray(y))
        s_idx = int(np.asarray(start_index))
        n_ren = int(np.asarray(num_to_render))
        for i in range(min(n_ren, int(max_digits_to_render))):
            d = int(digs[s_idx + i])
            off = (i - (n_ren - 1)) if right_align else i
            self._record_sprite(x0 + off * int(spacing), y0, dmasks[d])
        return self._base.render_label_selective(
            object_raster, x, y, all_digits, digit_id_masks,
            start_index, num_to_render, spacing, max_digits_to_render, right_align
        )

    def render_indicator(self, object_raster, x, y, value, shape_mask, spacing=15, max_value=5):
        val = int(np.asarray(value))
        x0, y0 = int(np.asarray(x)), int(np.asarray(y))
        for i in range(min(val, int(max_value))):
            self._record_sprite(x0 + i * int(spacing), y0, shape_mask)
        return self._base.render_indicator(object_raster, x, y, value, shape_mask, spacing, max_value)

    def render_bar(self, object_raster, x, y, value, max_value, width, height, color_id, default_color_id):
        x0, y0 = int(round(float(np.asarray(x)))), int(round(float(np.asarray(y))))
        w0, h0 = max(1, int(round(float(np.asarray(width))))), max(1, int(round(float(np.asarray(height)))))
        ratio = float(np.clip(float(np.asarray(value)) / max(1.0, float(np.asarray(max_value))), 0.0, 1.0))
        fw = int(round(ratio * w0))
        self.draws.append({"k": "rect", "x": x0, "y": y0, "w": w0, "h": h0, "c": int(np.asarray(default_color_id))})
        if fw > 0:
            self.draws.append({"k": "rect", "x": x0, "y": y0, "w": fw, "h": h0, "c": int(np.asarray(color_id))})
        return self._base.render_bar(object_raster, x, y, value, max_value, width, height, color_id, default_color_id)

    def draw_rects(self, raster, positions, sizes, color_id):
        pos = np.asarray(positions)
        sz = np.asarray(sizes)
        cid = int(np.asarray(color_id))
        for i in range(pos.shape[0]):
            if int(pos[i, 0]) == -1:
                continue
            self.draws.append({
                "k": "rect",
                "x": int(round(float(pos[i, 0]))),
                "y": int(round(float(pos[i, 1]))),
                "w": max(1, int(round(float(sz[i, 0])))),
                "h": max(1, int(round(float(sz[i, 1])))),
                "c": cid,
            })
        return self._base.draw_rects(raster, positions, sizes, color_id)

    def draw_ladders(self, raster, positions, sizes, rung_height, space_height, color_id, global_grid=False):
        pos = np.asarray(positions)
        sz = np.asarray(sizes)
        cid = int(np.asarray(color_id))
        rh = max(1, int(round(float(rung_height))))
        sh = max(0, int(round(float(space_height))))
        step = rh + sh
        for i in range(pos.shape[0]):
            if int(pos[i, 0]) == -1:
                continue
            x0, y0 = int(round(float(pos[i, 0]))), int(round(float(pos[i, 1])))
            w0, h0 = int(round(float(sz[i, 0]))), int(round(float(sz[i, 1])))
            if global_grid:
                y = y0
                while y < y0 + h0:
                    if (y % step) < rh:
                        self.draws.append({"k": "rect", "x": x0, "y": y, "w": w0, "h": 1, "c": cid})
                    y += 1
            else:
                ry = 0
                while ry < h0:
                    rung_h = min(rh, h0 - ry)
                    self.draws.append({"k": "rect", "x": x0, "y": y0 + ry, "w": w0, "h": rung_h, "c": cid})
                    ry += step
        return self._base.draw_ladders(raster, positions, sizes, rung_height, space_height, color_id, global_grid)

    def render_from_palette(self, object_raster, base_palette, indices_to_update=None, new_color_ids=None):
        if indices_to_update is not None and new_color_ids is not None:
            idx = np.asarray(indices_to_update).tolist()
            new = np.asarray(new_color_ids).tolist()
            self.palette_updates = [[int(a), int(b)] for a, b in zip(idx, new)]
        return self._base.render_from_palette(object_raster, base_palette, indices_to_update, new_color_ids)


def unwrap_base_env(env):
    """Peel wrappers (LogWrapper, PixelObsWrapper, AtariWrapper, ModController) to reach base JaxEnvironment."""
    cur = env
    while True:
        if hasattr(cur, "renderer") and hasattr(cur.renderer, "jr"):
            return cur
        if hasattr(cur, "_env"):
            cur = cur._env
        elif hasattr(cur, "env"):
            cur = cur.env
        else:
            break
    return cur


def unwrap_base_state(state):
    """Peel wrapper state dataclasses to reach the raw game EnvState."""
    cur = state
    for _ in range(10):
        if hasattr(cur, "atari_state"):
            cur = cur.atari_state
        elif hasattr(cur, "env_state"):
            cur = cur.env_state
        else:
            break
    return cur


class HybridSceneRecorder:
    """Captures layered vector frames + semantic objects from any JAXAtari env."""

    def __init__(self, env, atlas: Optional[SpriteAtlas] = None):
        self.env = env
        self.base_env = unwrap_base_env(env)
        self.renderer = self.base_env.renderer
        self.atlas = atlas or SpriteAtlas(self.renderer.PALETTE, self.renderer.jr.TRANSPARENT_ID)
        dims = self.renderer.config.game_dimensions
        self.height = int(dims[0])
        self.width = int(dims[1])

    @contextmanager
    def _recording_proxy(self):
        orig_jr = self.renderer.jr
        proxy = RecordingRenderingUtils(orig_jr, self.atlas)
        self.renderer.jr = proxy
        try:
            with jax.disable_jit():
                yield proxy
        finally:
            self.renderer.jr = orig_jr

    def capture_frame(
        self,
        raw_state: Any,
        obs: Optional[Any] = None,
        extra: Optional[dict] = None,
    ) -> dict:
        """Capture one frame as a compact layered dict (sprites + semantic objects)."""
        if obs is None:
            with jax.disable_jit():
                obs = self.base_env._get_observation(raw_state)

        objects = extract_semantic_objects(obs)
        scalars = extract_scalar_fields(obs)

        with self._recording_proxy() as proxy:
            proxy.reset_frame()
            # Use env.render if mod overrides render (e.g., triple_pong), else renderer.render
            if hasattr(self.env, "render") and self.env is not self.base_env:
                try:
                    self.env.render(raw_state)
                except Exception:
                    self.renderer.render(raw_state)
            else:
                self.renderer.render(raw_state)
            bg_id = proxy.bg_id
            raw_draws = list(proxy.draws)
            pal_updates = proxy.palette_updates

        tagged_draws = []
        used_tags = set()
        for d in raw_draws:
            item = dict(d)
            if "s" in item:
                tag = _match_object_tag(item["x"], item["y"], item["w"], item["h"], objects)
                if tag is not None and tag not in used_tags:
                    item["t"] = tag
                    used_tags.add(tag)
            # Drop redundant w/h on sprite draws (stored in atlas)
            if "s" in item:
                item.pop("w", None)
                item.pop("h", None)
            tagged_draws.append(item)

        frame: dict = {
            "bg": bg_id,
            "d": tagged_draws,
            "o": {k: [v["x"], v["y"], v["w"], v["h"], v["active"]] for k, v in objects.items()},
        }
        if scalars:
            frame["sc"] = scalars
        if pal_updates:
            frame["pu"] = pal_updates
        if extra:
            frame.update(extra)
        return frame
