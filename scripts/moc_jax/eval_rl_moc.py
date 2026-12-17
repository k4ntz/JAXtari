"""Downstream Concept-Bottleneck RL Evaluation across JAXAtari MOC Games.

Extends ECML/PKDD 2023 MOC Table 2 from Boxing & Pong across all 8 JAXAtari MOC games:
  airraid, boxing, phoenix (Carnival eq.), mspacman, pong, riverraid, spaceinvaders, tennis

Protocol (100% zero-shot transfer, unmodified evaluation returns):
  1. Train a compact object-centric MLP policy (pure-JAX vectorized PPO) on exact
     ground-truth JAXAtari object features (`Info*`) across 3 seeds.
  2. Freeze those exact policies and evaluate them ZERO-SHOT on unmodified
     JAXAtari episodes when ground-truth object features are replaced by raw-pixel
     detections + 16-shot RidgeClassifier labels from:
       - SPACE (baseline)
       - SPACE + MOC (w/o OC)
       - SPACE + MOC (full)
     alongside Random baseline and Info* oracle ceiling.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import flax.linen as nn
import flax.serialization as flax_ser
import jax
import jax.numpy as jnp
import jaxatari
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import SpaceMOC
from train_moc_jax import get_k_fg

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"

REWARD_SCALE = {
    "boxing": 1.0,
    "pong": 1.0,
    "tennis": 1.0,
    "phoenix": 100.0,
    "spaceinvaders": 30.0,
    "airraid": 50.0,
    "riverraid": 50.0,
    "mspacman": 50.0,
    "asteroids": 50.0,
    "beamrider": 50.0,
    "breakout": 1.0,
    "enduro": 1.0,
    "freeway": 1.0,
    "frostbite": 10.0,
    "gravitar": 50.0,
    "kangaroo": 100.0,
    "montezumarevenge": 100.0,
    "seaquest": 20.0,
    "skiing": 100.0,
}


# ==============================================================================
# Unified Pure-JAX GT Feature Extraction (Matches Zero-Shot Pixel Extractor 1:1)
# ==============================================================================

def _center_scalar(obj, H: float, W: float, def_x: float = 0.5, def_y: float = 0.5):
    act = obj.active > 0
    cx = jnp.where(act, (obj.x.astype(jnp.float32) + 0.5 * obj.width.astype(jnp.float32)) / W, def_x)
    cy = jnp.where(act, (obj.y.astype(jnp.float32) + 0.5 * obj.height.astype(jnp.float32)) / H, def_y)
    return cx, cy, act.astype(jnp.float32)


def _centers_array(arr, H: float, W: float):
    x = jnp.atleast_1d(arr.x.astype(jnp.float32))
    y = jnp.atleast_1d(arr.y.astype(jnp.float32))
    w = jnp.atleast_1d(arr.width.astype(jnp.float32))
    h = jnp.atleast_1d(arr.height.astype(jnp.float32))
    a = jnp.atleast_1d(arr.active)
    act = (a > 0) & (w > 0) & (h > 0) & (x >= 0) & (y >= 0)
    cx = jnp.clip((x + 0.5 * w) / W, 0.0, 1.0)
    cy = jnp.clip((y + 0.5 * h) / H, 0.0, 1.0)
    return cx, cy, act


def _centers_concat(obs, fields: Tuple[str, ...], H: float, W: float):
    cxs, cys, ms = [], [], []
    for f in fields:
        cx, cy, m = _centers_array(getattr(obs, f), H, W)
        cxs.append(cx)
        cys.append(cy)
        ms.append(m)
    return jnp.concatenate(cxs, axis=0), jnp.concatenate(cys, axis=0), jnp.concatenate(ms, axis=0)


def _pick_min_jax(cx, cy, mask, score, def_x=0.5, def_y=0.0):
    has_any = jnp.any(mask)
    idx = jnp.argmin(jnp.where(mask, score, 1e9))
    return jnp.where(has_any, cx[idx], def_x), jnp.where(has_any, cy[idx], def_y), has_any.astype(jnp.float32)


def extract_gt_raw_jax(game: str, obs) -> jnp.ndarray:
    """Extract fixed-size raw object summary from JAXAtari ObjectObservation."""
    H = 250.0 if game == "airraid" else 210.0
    W = 160.0

    if game in ("pong", "tennis"):
        px, py, _ = _center_scalar(obs.player, H, W, 0.85 if game == "pong" else 0.5, 0.5)
        ex, ey, _ = _center_scalar(obs.enemy, H, W, 0.15 if game == "pong" else 0.5, 0.5)
        bx, by, _ = _center_scalar(obs.ball, H, W, 0.5, 0.5)
        return jnp.array([px, py, ex, ey, bx, by], dtype=jnp.float32)

    if game == "boxing":
        lx, ly, _ = _center_scalar(obs.left_boxer, H, W, 0.35, 0.5)
        rx, ry, _ = _center_scalar(obs.right_boxer, H, W, 0.65, 0.5)
        return jnp.array([lx, ly, rx, ry], dtype=jnp.float32)

    if game == "phoenix":
        px, py, _ = _center_scalar(obs.player, H, W, 0.5, 0.88)
        ex, ey, em = _centers_array(obs.enemies, H, W)
        o1x, o1y, _ = _pick_min_jax(ex, ey, em, jnp.abs(ex - px) - 0.25 * ey, 0.5, 0.25)
        o2x, o2y, _ = _pick_min_jax(ex, ey, em, -ey, 0.5, 0.25)
        sx, sy, sm = _centers_array(obs.enemy_projectiles, H, W)
        o3x, o3y, hs = _pick_min_jax(sx, sy, sm, jnp.hypot(sx - px, sy - py), 0.5, 0.0)
        efrac = jnp.sum(em.astype(jnp.float32)) / 8.0
        return jnp.array([px, py, o1x, o1y, o2x, o2y, o3x, o3y, efrac, hs], dtype=jnp.float32)

    if game == "spaceinvaders":
        px, py, _ = _center_scalar(obs.player, H, W, 0.5, 0.90)
        ex, ey, em = _centers_array(obs.enemies, H, W)
        o1x, o1y, _ = _pick_min_jax(ex, ey, em, jnp.abs(ex - px) - 0.30 * ey, 0.5, 0.3)
        o2x, o2y, _ = _pick_min_jax(ex, ey, em, -ey, 0.5, 0.3)
        sx, sy, sm = _centers_array(obs.enemy_bullets, H, W)
        o3x, o3y, hs = _pick_min_jax(sx, sy, sm, jnp.hypot(sx - px, sy - py), 0.5, 0.0)
        efrac = jnp.sum(em.astype(jnp.float32)) / 36.0
        return jnp.array([px, py, o1x, o1y, o2x, o2y, o3x, o3y, efrac, hs], dtype=jnp.float32)

    if game == "airraid":
        px, py, _ = _center_scalar(obs.player, H, W, 0.5, 0.65)
        ex, ey, em = _centers_array(obs.enemies, H, W)
        o1x, o1y, _ = _pick_min_jax(ex, ey, em, jnp.abs(ex - px) - 0.25 * ey, 0.5, 0.25)
        o2x, o2y, _ = _pick_min_jax(ex, ey, em, -ey, 0.5, 0.25)
        sx, sy, sm = _centers_array(obs.enemy_missiles, H, W)
        o3x, o3y, hs = _pick_min_jax(sx, sy, sm, jnp.hypot(sx - px, sy - py), 0.5, 0.0)
        efrac = jnp.sum(em.astype(jnp.float32)) / 9.0
        return jnp.array([px, py, o1x, o1y, o2x, o2y, o3x, o3y, efrac, hs], dtype=jnp.float32)

    if game == "riverraid":
        px, py, _ = _center_scalar(obs.player, H, W, 0.5, 0.78)
        ex, ey, em = _centers_array(obs.enemies, H, W)
        ahead_e = em & (ey < py + 0.05)
        o1x, o1y, he = _pick_min_jax(ex, ey, ahead_e, (py - ey) + 0.4 * jnp.abs(ex - px), 0.5, 0.2)
        o2x, o2y, _ = _pick_min_jax(ex, ey, em, -ey, 0.5, 0.2)
        fx, fy, fm = _centers_array(obs.fuel_tanks, H, W)
        o3x, o3y, hf = _pick_min_jax(fx, fy, fm, jnp.hypot(fx - px, fy - py), 0.5, 0.2)
        return jnp.array([px, py, o1x, o1y, o2x, o2y, o3x, o3y, he, hf], dtype=jnp.float32)

    if game == "mspacman":
        px, py, _ = _center_scalar(obs.player, H, W, 0.5, 0.5)
        gx, gy, gm = _centers_array(obs.ghosts, H, W)
        d = jnp.where(gm, jnp.hypot(gx - px, gy - py), 1e6)
        order = jnp.argsort(d)
        i0, i1 = order[0], order[1]
        g1x, g1y = jnp.where(gm[i0], gx[i0], 0.5), jnp.where(gm[i0], gy[i0], 0.3)
        g2x, g2y = jnp.where(gm[i1], gx[i1], 0.5), jnp.where(gm[i1], gy[i1], 0.3)
        cnt = jnp.maximum(1.0, jnp.sum(gm.astype(jnp.float32)))
        gcx = jnp.sum(jnp.where(gm, gx, 0.0)) / cnt
        gcy = jnp.sum(jnp.where(gm, gy, 0.0)) / cnt
        d1 = jnp.hypot(g1x - px, g1y - py)
        d2 = jnp.hypot(g2x - px, g2y - py)
        return jnp.array([px, py, g1x, g1y, g2x, g2y, gcx, gcy, d1, d2], dtype=jnp.float32)

    if game == "breakout":
        px, py, _ = _center_scalar(obs.player, H, W, 0.5, 0.90)
        bx, by, _ = _center_scalar(obs.ball, H, W, 0.5, 0.50)
        return jnp.array([px, py, bx, by], dtype=jnp.float32)

    if game == "montezumarevenge":
        px_a, py_a, pm_a = _centers_array(obs.player, H, W)
        px = jnp.where(pm_a[0], px_a[0], 0.5)
        py = jnp.where(pm_a[0], py_a[0], 0.5)
        ex, ey, em = _centers_array(obs.enemies, H, W)
        e1x, e1y, _ = _pick_min_jax(ex, ey, em, jnp.hypot(ex - px, ey - py), 0.5, 0.80)
        return jnp.array([px, py, e1x, e1y], dtype=jnp.float32)

    if game == "asteroids":
        px, py, _ = _center_scalar(obs.player, H, W, 0.5, 0.5)
        ax, ay, am = _centers_array(obs.asteroids, H, W)
        d = jnp.where(am, jnp.hypot(ax - px, ay - py), 1e6)
        order = jnp.argsort(d)
        i0, i1 = order[0], order[1]
        a1x, a1y = jnp.where(am[i0], ax[i0], 0.5), jnp.where(am[i0], ay[i0], 0.25)
        a2x, a2y = jnp.where(am[i1], ax[i1], a1x), jnp.where(am[i1], ay[i1], a1y)
        cnt = jnp.sum(am.astype(jnp.float32))
        acx = jnp.where(cnt > 0, jnp.sum(jnp.where(am, ax, 0.0)) / jnp.maximum(1.0, cnt), 0.5)
        acy = jnp.where(cnt > 0, jnp.sum(jnp.where(am, ay, 0.0)) / jnp.maximum(1.0, cnt), 0.25)
        d1 = jnp.where(am[i0], d[i0], 1.0)
        return jnp.array([px, py, a1x, a1y, a2x, a2y, acx, acy, jnp.minimum(1.0, cnt / 10.0), d1], dtype=jnp.float32)

    if game == "beamrider":
        px, py, _ = _center_scalar(obs.player, H, W, 0.5, 0.86)
        ex, ey, em = _centers_concat(
            obs,
            ("white_ufo", "chasing_meteoroids", "falling_rocks", "lane_blockers", "kamikaze", "bouncer", "mothership"),
            H,
            W,
        )
        o1x, o1y, _ = _pick_min_jax(ex, ey, em, jnp.abs(ex - px) - 0.25 * ey, 0.5, 0.30)
        o2x, o2y, _ = _pick_min_jax(ex, ey, em, -ey, 0.5, 0.30)
        sx, sy, sm = _centers_array(obs.enemy_shots, H, W)
        o3x, o3y, hs = _pick_min_jax(sx, sy, sm, jnp.hypot(sx - px, sy - py), 0.5, 0.0)
        efrac = jnp.minimum(1.0, jnp.sum(em.astype(jnp.float32)) / 8.0)
        return jnp.array([px, py, o1x, o1y, o2x, o2y, o3x, o3y, efrac, hs], dtype=jnp.float32)

    if game == "enduro":
        px, py, _ = _center_scalar(obs.player, H, W, 0.5, 0.72)
        ex, ey, em = _centers_array(obs.enemies, H, W)
        ahead = em & (ey < py + 0.04)
        c1x, c1y, ha = _pick_min_jax(ex, ey, ahead, (py - ey) + 0.5 * jnp.abs(ex - px), 0.5, 0.52)
        c2x, c2y, _ = _pick_min_jax(ex, ey, em, jnp.hypot(ex - px, ey - py), 0.5, 0.52)
        cnt = jnp.sum(em.astype(jnp.float32))
        cmx = jnp.where(cnt > 0, jnp.sum(jnp.where(em, ex, 0.0)) / jnp.maximum(1.0, cnt), 0.5)
        cmy = jnp.where(cnt > 0, jnp.sum(jnp.where(em, ey, 0.0)) / jnp.maximum(1.0, cnt), 0.52)
        return jnp.array([px, py, c1x, c1y, c2x, c2y, cmx, cmy, jnp.minimum(1.0, cnt / 7.0), ha], dtype=jnp.float32)

    if game == "freeway":
        px, py, _ = _center_scalar(obs.chicken, H, W, 0.30, 0.90)
        cx, cy, cm = _centers_array(obs.car, H, W)
        above = cm & (cy < py) & ((py - cy) < 0.14)
        same = cm & (jnp.abs(cy - py) < 0.06)
        c1x, c1y, ha = _pick_min_jax(cx, cy, above, jnp.abs(cx - px) + 1.2 * (py - cy), 0.0, jnp.maximum(0.0, py - 0.1))
        c2x, c2y, hs = _pick_min_jax(cx, cy, same, jnp.abs(cx - px), 0.0, py)
        c3x, c3y, _ = _pick_min_jax(cx, cy, cm, jnp.hypot(cx - px, cy - py), 0.5, 0.5)
        d_ab = jnp.where(ha > 0.5, jnp.abs(c1x - px), 1.0)
        d_sm = jnp.where(hs > 0.5, jnp.abs(c2x - px), 1.0)
        return jnp.array([px, py, c1x, c1y, c2x, c2y, c3x, c3y, d_ab, d_sm], dtype=jnp.float32)

    if game == "frostbite":
        px, py, _ = _center_scalar(obs.bailey, H, W, 0.5, 0.45)
        fx, fy, fm = _centers_array(obs.ice_grid, H, W)
        f1x, f1y, hf = _pick_min_jax(fx, fy, fm, jnp.hypot(fx - px, fy - py), 0.5, 0.65)
        below = fm & (fy > py + 0.04)
        f2x, f2y, _ = _pick_min_jax(fx, fy, below, jnp.hypot(fx - px, fy - py), f1x, f1y)
        ox, oy, om = _centers_concat(obs, ("obstacles", "bear"), H, W)
        obx, oby, ho = _pick_min_jax(ox, oy, om, jnp.hypot(ox - px, oy - py), 0.5, 0.25)
        return jnp.array([px, py, f1x, f1y, f2x, f2y, obx, oby, hf, ho], dtype=jnp.float32)

    if game == "gravitar":
        px, py, _ = _center_scalar(obs.ship, H, W, 0.5, 0.5)
        ex, ey, em = _centers_concat(obs, ("enemies", "saucer", "ufo"), H, W)
        e1x, e1y, he = _pick_min_jax(ex, ey, em, jnp.hypot(ex - px, ey - py), 0.5, 0.3)
        fx, fy, fm = _centers_array(obs.fuel_tanks, H, W)
        f1x, f1y, _ = _pick_min_jax(fx, fy, fm, jnp.hypot(fx - px, fy - py), 0.5, 0.7)
        sx, sy, sm = _centers_array(obs.projectiles, H, W)
        p1x, p1y, hp = _pick_min_jax(sx, sy, sm, jnp.hypot(sx - px, sy - py), 0.5, 0.0)
        return jnp.array([px, py, e1x, e1y, f1x, f1y, p1x, p1y, he, hp], dtype=jnp.float32)

    if game == "kangaroo":
        px, py, _ = _center_scalar(obs.player, H, W, 0.2, 0.75)
        mx, my, mm = _centers_array(obs.monkeys, H, W)
        d = jnp.where(mm, jnp.hypot(mx - px, my - py), 1e6)
        order = jnp.argsort(d)
        i0, i1 = order[0], order[1]
        hm = mm[i0].astype(jnp.float32)
        m1x, m1y = jnp.where(mm[i0], mx[i0], 0.8), jnp.where(mm[i0], my[i0], 0.5)
        m2x, m2y = jnp.where(mm[i1], mx[i1], m1x), jnp.where(mm[i1], my[i1], m1y)
        cx, cy, cm = _centers_concat(obs, ("falling_coconut", "thrown_coconuts"), H, W)
        c1x, c1y, hc = _pick_min_jax(cx, cy, cm, jnp.hypot(cx - px, cy - py), 0.5, 0.2)
        return jnp.array([px, py, m1x, m1y, m2x, m2y, c1x, c1y, hm, hc], dtype=jnp.float32)

    if game == "seaquest":
        px, py, _ = _center_scalar(obs.player, H, W, 0.5, 0.5)
        ex, ey, em = _centers_array(obs.enemies, H, W)
        e1x, e1y, _ = _pick_min_jax(ex, ey, em, jnp.hypot(ex - px, ey - py), 0.5, 0.5)
        dx, dy, dm = _centers_array(obs.divers, H, W)
        d1x, d1y, hd = _pick_min_jax(dx, dy, dm, jnp.hypot(dx - px, dy - py), 0.5, 0.5)
        sx, sy, sm = _centers_array(obs.projectiles, H, W)
        p1x, p1y, _ = _pick_min_jax(sx, sy, sm, jnp.hypot(sx - px, sy - py), 0.5, 0.5)
        efrac = jnp.minimum(1.0, jnp.sum(em.astype(jnp.float32)) / 10.0)
        return jnp.array([px, py, e1x, e1y, d1x, d1y, p1x, p1y, efrac, hd], dtype=jnp.float32)

    if game == "skiing":
        px, py, _ = _center_scalar(obs.skier, H, W, 0.5, 0.25)
        fx, fy, fm = _centers_array(obs.flags, H, W)
        fb = fm & (fy > py - 0.05)
        fcnt = jnp.sum(fb.astype(jnp.float32))
        fgx = jnp.where(fcnt > 0, jnp.sum(jnp.where(fb, fx, 0.0)) / jnp.maximum(1.0, fcnt), 0.5)
        fgy = jnp.where(fcnt > 0, jnp.sum(jnp.where(fb, fy, 0.0)) / jnp.maximum(1.0, fcnt), 0.85)
        hfg = (fcnt > 0).astype(jnp.float32)
        tx, ty, tm = _centers_array(obs.trees, H, W)
        t1x, t1y, htr = _pick_min_jax(tx, ty, tm & (ty > py - 0.03), jnp.hypot(tx - px, ty - py), 0.0, 0.9)
        mx, my, mm = _centers_array(obs.moguls, H, W)
        m1x, m1y, _ = _pick_min_jax(mx, my, mm & (my > py - 0.03), jnp.hypot(mx - px, my - py), 0.0, 0.9)
        return jnp.array([px, py, fgx, fgy, t1x, t1y, m1x, m1y, hfg, htr], dtype=jnp.float32)

    raise ValueError(f"Unsupported game: {game}")


def build_feature_vec(game: str, cur: jnp.ndarray, prev: jnp.ndarray) -> jnp.ndarray:
    if game in ("pong", "tennis"):
        rel = jnp.array([cur[4] - cur[0], cur[5] - cur[1], cur[4] - prev[4], cur[5] - prev[5]], dtype=jnp.float32)
        return jnp.concatenate([cur, prev, rel], axis=-1)
    if game == "boxing":
        rel = jnp.array([cur[2] - cur[0], cur[3] - cur[1], cur[0] - prev[0], cur[1] - prev[1]], dtype=jnp.float32)
        return jnp.concatenate([cur, prev, rel], axis=-1)
    if game in ("breakout", "montezumarevenge"):
        rel = jnp.array([cur[2] - cur[0], cur[3] - cur[1], cur[2] - prev[2], cur[3] - prev[3]], dtype=jnp.float32)
        return jnp.concatenate([cur, prev, rel], axis=-1)
    # Unified 16-dim feature for all multi-object games
    rel = jnp.array([
        cur[2] - cur[0],
        cur[3] - cur[1],
        cur[6] - cur[0],
        cur[7] - cur[1],
        cur[0] - prev[0],
        cur[1] - prev[1],
    ], dtype=jnp.float32)
    return jnp.concatenate([cur, rel], axis=-1)


def default_raw_np(game: str) -> np.ndarray:
    if game == "pong":
        return np.array([0.88, 0.5, 0.12, 0.5, 0.5, 0.5], dtype=np.float32)
    if game == "tennis":
        return np.array([0.5, 0.18, 0.5, 0.80, 0.5, 0.5], dtype=np.float32)
    if game == "boxing":
        return np.array([0.35, 0.5, 0.65, 0.5], dtype=np.float32)
    if game == "breakout":
        return np.array([0.5, 0.90, 0.5, 0.50], dtype=np.float32)
    if game == "montezumarevenge":
        return np.array([0.5, 0.5, 0.5, 0.80], dtype=np.float32)
    if game == "mspacman":
        return np.array([0.5, 0.5, 0.5, 0.3, 0.5, 0.3, 0.5, 0.3, 0.2, 0.2], dtype=np.float32)
    if game == "freeway":
        return np.array([0.30, 0.90, 0.0, 0.80, 0.0, 0.90, 0.5, 0.5, 1.0, 1.0], dtype=np.float32)
    if game == "skiing":
        return np.array([0.5, 0.25, 0.5, 0.85, 0.0, 0.9, 0.0, 0.9, 0.0, 0.0], dtype=np.float32)
    return np.array([0.5, 0.72, 0.5, 0.30, 0.5, 0.30, 0.5, 0.20, 0.0, 0.0], dtype=np.float32)


def extract_pred_raw_np(
    game: str,
    zw_act: np.ndarray,
    zp_act: np.ndarray,
    preds: np.ndarray,
    prev_raw: np.ndarray,
) -> np.ndarray:
    """Exact NumPy mirror of extract_gt_raw_jax using ONLY SpaceMOC + 16-shot predictions."""
    cxs = (zw_act[:, 2] + 1.0) * 0.5
    cys = (zw_act[:, 3] + 1.0) * 0.5
    out = prev_raw.copy()

    def best_of_class(cls_ids):
        mask = np.isin(preds, cls_ids)
        if not np.any(mask):
            return None
        idxs = np.where(mask)[0]
        bi = idxs[int(np.argmax(zp_act[idxs]))]
        return float(cxs[bi]), float(cys[bi])

    def all_of_class(cls_ids):
        mask = np.isin(preds, cls_ids)
        if not np.any(mask):
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        return cxs[mask], cys[mask]

    if game in ("pong", "tennis"):
        for ci in range(3):
            pt = best_of_class([ci])
            if pt is not None:
                out[2 * ci], out[2 * ci + 1] = pt
        return out

    if game in ("boxing", "breakout"):
        for ci in range(2):
            pt = best_of_class([ci])
            if pt is not None:
                out[2 * ci], out[2 * ci + 1] = pt
        return out

    if game == "montezumarevenge":
        pt_p = best_of_class([0])
        px, py = pt_p if pt_p is not None else (float(prev_raw[0]), float(prev_raw[1]))
        ex, ey = all_of_class([1])
        if len(ex):
            i1 = int(np.argmin(np.hypot(ex - px, ey - py)))
            e1x, e1y = float(ex[i1]), float(ey[i1])
        else:
            e1x, e1y = float(prev_raw[2]), float(prev_raw[3])
        return np.array([px, py, e1x, e1y], dtype=np.float32)

    # Player (class 0 across all multi-object games)
    pt_p = best_of_class([0])
    px, py = pt_p if pt_p is not None else (float(prev_raw[0]), float(prev_raw[1]))

    if game == "phoenix":
        ex, ey = all_of_class([1])
        if len(ex):
            i1 = int(np.argmin(np.abs(ex - px) - 0.25 * ey))
            i2 = int(np.argmax(ey))
            o1x, o1y, o2x, o2y = float(ex[i1]), float(ey[i1]), float(ex[i2]), float(ey[i2])
        else:
            o1x, o1y, o2x, o2y = 0.5, 0.25, 0.5, 0.25
        sx, sy = all_of_class([3])
        if len(sx):
            i3 = int(np.argmin(np.hypot(sx - px, sy - py)))
            o3x, o3y, hs = float(sx[i3]), float(sy[i3]), 1.0
        else:
            o3x, o3y, hs = 0.5, 0.0, 0.0
        return np.array([px, py, o1x, o1y, o2x, o2y, o3x, o3y, min(1.0, len(ex) / 8.0), hs], dtype=np.float32)

    if game == "spaceinvaders":
        ex, ey = all_of_class([1, 2, 3, 4, 5, 6])
        if len(ex):
            i1 = int(np.argmin(np.abs(ex - px) - 0.30 * ey))
            i2 = int(np.argmax(ey))
            o1x, o1y, o2x, o2y = float(ex[i1]), float(ey[i1]), float(ex[i2]), float(ey[i2])
        else:
            o1x, o1y, o2x, o2y = 0.5, 0.3, 0.5, 0.3
        sx, sy = all_of_class([7])
        if len(sx):
            i3 = int(np.argmin(np.hypot(sx - px, sy - py)))
            o3x, o3y, hs = float(sx[i3]), float(sy[i3]), 1.0
        else:
            o3x, o3y, hs = 0.5, 0.0, 0.0
        return np.array([px, py, o1x, o1y, o2x, o2y, o3x, o3y, min(1.0, len(ex) / 36.0), hs], dtype=np.float32)

    if game == "airraid":
        ex, ey = all_of_class([1])
        if len(ex):
            i1 = int(np.argmin(np.abs(ex - px) - 0.25 * ey))
            i2 = int(np.argmax(ey))
            o1x, o1y, o2x, o2y = float(ex[i1]), float(ey[i1]), float(ex[i2]), float(ey[i2])
        else:
            o1x, o1y, o2x, o2y = 0.5, 0.25, 0.5, 0.25
        sx, sy = all_of_class([4])
        if len(sx):
            i3 = int(np.argmin(np.hypot(sx - px, sy - py)))
            o3x, o3y, hs = float(sx[i3]), float(sy[i3]), 1.0
        else:
            o3x, o3y, hs = 0.5, 0.0, 0.0
        return np.array([px, py, o1x, o1y, o2x, o2y, o3x, o3y, min(1.0, len(ex) / 9.0), hs], dtype=np.float32)

    if game == "riverraid":
        ex, ey = all_of_class([1])
        ahead = ey < py + 0.05
        if np.any(ahead):
            aex, aey = ex[ahead], ey[ahead]
            i1 = int(np.argmin((py - aey) + 0.4 * np.abs(aex - px)))
            o1x, o1y, he = float(aex[i1]), float(aey[i1]), 1.0
        else:
            o1x, o1y, he = 0.5, 0.2, 0.0
        if len(ex):
            i2 = int(np.argmax(ey))
            o2x, o2y = float(ex[i2]), float(ey[i2])
        else:
            o2x, o2y = 0.5, 0.2
        fx, fy = all_of_class([2])
        if len(fx):
            i3 = int(np.argmin(np.hypot(fx - px, fy - py)))
            o3x, o3y, hf = float(fx[i3]), float(fy[i3]), 1.0
        else:
            o3x, o3y, hf = 0.5, 0.2, 0.0
        return np.array([px, py, o1x, o1y, o2x, o2y, o3x, o3y, he, hf], dtype=np.float32)

    if game == "mspacman":
        gx, gy = all_of_class([1, 2, 3, 4])
        if len(gx):
            ds = np.hypot(gx - px, gy - py)
            order = np.argsort(ds)
            g1x, g1y = float(gx[order[0]]), float(gy[order[0]])
            g2x, g2y = (float(gx[order[1]]), float(gy[order[1]])) if len(gx) > 1 else (g1x, g1y)
            gcx, gcy = float(np.mean(gx)), float(np.mean(gy))
            d1, d2 = float(ds[order[0]]), float(ds[order[1]] if len(gx) > 1 else ds[order[0]])
            return np.array([px, py, g1x, g1y, g2x, g2y, gcx, gcy, d1, d2], dtype=np.float32)
        return np.array([px, py, 0.5, 0.3, 0.5, 0.3, 0.5, 0.3, 0.2, 0.2], dtype=np.float32)

    if game == "asteroids":
        ax, ay = all_of_class([1])
        if len(ax):
            ds = np.hypot(ax - px, ay - py)
            order = np.argsort(ds)
            a1x, a1y = float(ax[order[0]]), float(ay[order[0]])
            a2x, a2y = (float(ax[order[1]]), float(ay[order[1]])) if len(ax) > 1 else (a1x, a1y)
            acx, acy = float(np.mean(ax)), float(np.mean(ay))
            return np.array([px, py, a1x, a1y, a2x, a2y, acx, acy, min(1.0, len(ax) / 10.0), float(ds[order[0]])], dtype=np.float32)
        return np.array([px, py, 0.5, 0.25, 0.5, 0.25, 0.5, 0.25, 0.0, 1.0], dtype=np.float32)

    if game == "beamrider":
        ex, ey = all_of_class([1])
        if len(ex):
            i1 = int(np.argmin(np.abs(ex - px) - 0.25 * ey))
            i2 = int(np.argmax(ey))
            o1x, o1y, o2x, o2y = float(ex[i1]), float(ey[i1]), float(ex[i2]), float(ey[i2])
        else:
            o1x, o1y, o2x, o2y = 0.5, 0.30, 0.5, 0.30
        sx, sy = all_of_class([3])
        if len(sx):
            i3 = int(np.argmin(np.hypot(sx - px, sy - py)))
            o3x, o3y, hs = float(sx[i3]), float(sy[i3]), 1.0
        else:
            o3x, o3y, hs = 0.5, 0.0, 0.0
        return np.array([px, py, o1x, o1y, o2x, o2y, o3x, o3y, min(1.0, len(ex) / 8.0), hs], dtype=np.float32)

    if game == "enduro":
        ex, ey = all_of_class([1])
        ahead = ey < py + 0.04
        if np.any(ahead):
            aex, aey = ex[ahead], ey[ahead]
            i1 = int(np.argmin((py - aey) + 0.5 * np.abs(aex - px)))
            c1x, c1y, ha = float(aex[i1]), float(aey[i1]), 1.0
        else:
            c1x, c1y, ha = 0.5, 0.52, 0.0
        if len(ex):
            i2 = int(np.argmin(np.hypot(ex - px, ey - py)))
            c2x, c2y = float(ex[i2]), float(ey[i2])
            cmx, cmy = float(np.mean(ex)), float(np.mean(ey))
        else:
            c2x, c2y, cmx, cmy = 0.5, 0.52, 0.5, 0.52
        return np.array([px, py, c1x, c1y, c2x, c2y, cmx, cmy, min(1.0, len(ex) / 7.0), ha], dtype=np.float32)

    if game == "freeway":
        cx, cy = all_of_class([1])
        above = (cy < py) & ((py - cy) < 0.14)
        if np.any(above):
            ax, ay = cx[above], cy[above]
            i1 = int(np.argmin(np.abs(ax - px) + 1.2 * (py - ay)))
            c1x, c1y, d_ab = float(ax[i1]), float(ay[i1]), float(abs(ax[i1] - px))
        else:
            c1x, c1y, d_ab = 0.0, max(0.0, py - 0.1), 1.0
        same = np.abs(cy - py) < 0.06
        if np.any(same):
            sx, sy = cx[same], cy[same]
            i2 = int(np.argmin(np.abs(sx - px)))
            c2x, c2y, d_sm = float(sx[i2]), float(sy[i2]), float(abs(sx[i2] - px))
        else:
            c2x, c2y, d_sm = 0.0, py, 1.0
        if len(cx):
            i3 = int(np.argmin(np.hypot(cx - px, cy - py)))
            c3x, c3y = float(cx[i3]), float(cy[i3])
        else:
            c3x, c3y = 0.5, 0.5
        return np.array([px, py, c1x, c1y, c2x, c2y, c3x, c3y, d_ab, d_sm], dtype=np.float32)

    if game == "frostbite":
        fx, fy = all_of_class([3])
        if len(fx):
            i1 = int(np.argmin(np.hypot(fx - px, fy - py)))
            f1x, f1y, hf = float(fx[i1]), float(fy[i1]), 1.0
            below = fy > py + 0.04
            if np.any(below):
                bfx, bfy = fx[below], fy[below]
                i2 = int(np.argmin(np.hypot(bfx - px, bfy - py)))
                f2x, f2y = float(bfx[i2]), float(bfy[i2])
            else:
                f2x, f2y = f1x, f1y
        else:
            f1x, f1y, f2x, f2y, hf = 0.5, 0.65, 0.5, 0.65, 0.0
        ox, oy = all_of_class([1, 2])
        if len(ox):
            io = int(np.argmin(np.hypot(ox - px, oy - py)))
            obx, oby, ho = float(ox[io]), float(oy[io]), 1.0
        else:
            obx, oby, ho = 0.5, 0.25, 0.0
        return np.array([px, py, f1x, f1y, f2x, f2y, obx, oby, hf, ho], dtype=np.float32)

    if game == "gravitar":
        ex, ey = all_of_class([1])
        if len(ex):
            i1 = int(np.argmin(np.hypot(ex - px, ey - py)))
            e1x, e1y, he = float(ex[i1]), float(ey[i1]), 1.0
        else:
            e1x, e1y, he = 0.5, 0.3, 0.0
        fx, fy = all_of_class([2])
        if len(fx):
            i2 = int(np.argmin(np.hypot(fx - px, fy - py)))
            f1x, f1y = float(fx[i2]), float(fy[i2])
        else:
            f1x, f1y = 0.5, 0.7
        sx, sy = all_of_class([3])
        if len(sx):
            i3 = int(np.argmin(np.hypot(sx - px, sy - py)))
            p1x, p1y, hp = float(sx[i3]), float(sy[i3]), 1.0
        else:
            p1x, p1y, hp = 0.5, 0.0, 0.0
        return np.array([px, py, e1x, e1y, f1x, f1y, p1x, p1y, he, hp], dtype=np.float32)

    if game == "kangaroo":
        mx, my = all_of_class([1])
        if len(mx):
            ds = np.hypot(mx - px, my - py)
            order = np.argsort(ds)
            m1x, m1y, hm = float(mx[order[0]]), float(my[order[0]]), 1.0
            m2x, m2y = (float(mx[order[1]]), float(my[order[1]])) if len(mx) > 1 else (m1x, m1y)
        else:
            m1x, m1y, m2x, m2y, hm = 0.8, 0.5, 0.8, 0.5, 0.0
        cx, cy = all_of_class([2])
        if len(cx):
            ic = int(np.argmin(np.hypot(cx - px, cy - py)))
            c1x, c1y, hc = float(cx[ic]), float(cy[ic]), 1.0
        else:
            c1x, c1y, hc = 0.5, 0.2, 0.0
        return np.array([px, py, m1x, m1y, m2x, m2y, c1x, c1y, hm, hc], dtype=np.float32)

    if game == "seaquest":
        ex, ey = all_of_class([1])
        if len(ex):
            i1 = int(np.argmin(np.hypot(ex - px, ey - py)))
            e1x, e1y = float(ex[i1]), float(ey[i1])
        else:
            e1x, e1y = 0.5, 0.5
        dx, dy = all_of_class([2])
        if len(dx):
            i2 = int(np.argmin(np.hypot(dx - px, dy - py)))
            d1x, d1y, hd = float(dx[i2]), float(dy[i2]), 1.0
        else:
            d1x, d1y, hd = 0.5, 0.5, 0.0
        sx, sy = all_of_class([3])
        if len(sx):
            i3 = int(np.argmin(np.hypot(sx - px, sy - py)))
            p1x, p1y = float(sx[i3]), float(sy[i3])
        else:
            p1x, p1y = 0.5, 0.5
        return np.array([px, py, e1x, e1y, d1x, d1y, p1x, p1y, min(1.0, len(ex) / 10.0), hd], dtype=np.float32)

    if game == "skiing":
        fx, fy = all_of_class([1])
        fb = fy > py - 0.05
        if np.any(fb):
            fgx, fgy, hfg = float(np.mean(fx[fb])), float(np.mean(fy[fb])), 1.0
        else:
            fgx, fgy, hfg = 0.5, 0.85, 0.0
        tx, ty = all_of_class([2])
        tb = ty > py - 0.03
        if np.any(tb):
            atx, aty = tx[tb], ty[tb]
            it = int(np.argmin(np.hypot(atx - px, aty - py)))
            t1x, t1y, htr = float(atx[it]), float(aty[it]), 1.0
        else:
            t1x, t1y, htr = 0.0, 0.9, 0.0
        mx, my = all_of_class([3])
        mb = my > py - 0.03
        if np.any(mb):
            amx, amy = mx[mb], my[mb]
            im = int(np.argmin(np.hypot(amx - px, amy - py)))
            m1x, m1y = float(amx[im]), float(amy[im])
        else:
            m1x, m1y = 0.0, 0.9
        return np.array([px, py, fgx, fgy, t1x, t1y, m1x, m1y, hfg, htr], dtype=np.float32)

    raise ValueError(game)


# ==============================================================================
# Actor-Critic MLP & Pure-JAX Vectorized PPO on Info*
# ==============================================================================

class ActorCriticMLP(nn.Module):
    action_dim: int
    hidden: int = 64

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        h = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0))(x))
        h = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0))(h))
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(h)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(h)[..., 0]
        return logits, value


def train_info_star_ppo(
    game: str,
    seed: int = 0,
    num_envs: int = 64,
    num_steps: int = 128,
    num_updates: int = 450,
    frame_skip: int = 4,
    lr: float = 1.5e-3,
) -> Tuple[ActorCriticMLP, Dict, float]:
    env = jaxatari.make(game)
    n_actions = env.action_space().n
    feat_dim = 12 if game in ("boxing", "breakout", "montezumarevenge") else 16
    r_scale = REWARD_SCALE[game]
    model = ActorCriticMLP(action_dim=n_actions, hidden=64)

    def env_step_skip(state, action):
        def body(carry, _):
            st, r_acc, d_acc = carry
            obs, st_n, r, d, _ = env.step(st, action)
            return (st_n, r_acc + r.astype(jnp.float32), d_acc | d), obs

        (st_f, r_tot, d_tot), obs_seq = jax.lax.scan(
            body, (state, jnp.float32(0.0), jnp.bool_(False)), None, length=frame_skip
        )
        last_obs = jax.tree.map(lambda x: x[-1], obs_seq)
        return last_obs, st_f, r_tot / r_scale, d_tot

    def reset_one(key):
        obs, st = env.reset(key)
        if game in ("pong", "tennis", "breakout"):
            obs, st, _, _ = env_step_skip(st, jnp.int32(1))
        coords = extract_gt_raw_jax(game, obs)
        return st, coords, coords

    def step_one(carry, action, rkey):
        st, prev_c = carry
        obs, st_n, r, d = env_step_skip(st, action)
        cur_c = extract_gt_raw_jax(game, obs)
        st_r, cr_r, pr_r = reset_one(rkey)
        st_out = jax.tree.map(lambda a, b: jnp.where(d, a, b), st_r, st_n)
        cur_out = jnp.where(d, cr_r, cur_c)
        prev_out = jnp.where(d, pr_r, cur_c)
        feat = build_feature_vec(game, cur_out, jnp.where(d, pr_r, prev_c))
        return (st_out, prev_out), feat, r, d

    key = jax.random.PRNGKey(seed * 313 + abs(hash(game)) % 1000)
    key, init_k, env_k = jax.random.split(key, 3)
    params = model.init(init_k, jnp.zeros((1, feat_dim)))
    sched = optax.linear_schedule(lr, lr * 0.1, num_updates * 4 * 4)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(sched))
    opt_state = opt.init(params)

    env_keys = jax.random.split(env_k, num_envs)
    states, cur_coords, prev_coords = jax.vmap(reset_one)(env_keys)
    feats = jax.vmap(lambda c, p: build_feature_vec(game, c, p))(cur_coords, prev_coords)

    @jax.jit
    def update_step(params, opt_state, states, prev_coords, feats, rng):
        def rollout_step(carry, _):
            st, pc, ft, rk = carry
            rk, ak, ek = jax.random.split(rk, 3)
            logits, val = model.apply(params, ft)
            act = jax.random.categorical(ak, logits)
            logp = jax.nn.log_softmax(logits)[jnp.arange(num_envs), act]
            ekeys = jax.random.split(ek, num_envs)
            (st_n, pc_n), ft_n, rew, done = jax.vmap(step_one)((st, pc), act, ekeys)
            return (st_n, pc_n, ft_n, rk), (ft, act, logp, val, rew, done)

        (states, prev_coords, feats, rng), traj = jax.lax.scan(
            rollout_step, (states, prev_coords, feats, rng), None, length=num_steps
        )
        obs_b, act_b, logp_b, val_b, rew_b, done_b = traj
        _, last_val = model.apply(params, feats)

        gamma, lam = 0.99, 0.95

        def gae_body(carry, x):
            gae, next_v = carry
            v, r, d = x
            delta = r + gamma * next_v * (1.0 - d.astype(jnp.float32)) - v
            gae = delta + gamma * lam * (1.0 - d.astype(jnp.float32)) * gae
            return (gae, v), gae

        _, adv_b = jax.lax.scan(
            gae_body,
            (jnp.zeros((num_envs,), dtype=jnp.float32), last_val),
            (val_b, rew_b, done_b),
            reverse=True,
        )
        ret_b = adv_b + val_b

        batch_size = num_steps * num_envs
        b_obs = obs_b.reshape(batch_size, feat_dim)
        b_act = act_b.reshape(batch_size)
        b_logp = logp_b.reshape(batch_size)
        b_adv = adv_b.reshape(batch_size)
        b_ret = ret_b.reshape(batch_size)
        b_adv = (b_adv - jnp.mean(b_adv)) / (jnp.std(b_adv) + 1e-8)

        n_minibatches = 4
        mb_size = batch_size // n_minibatches

        def epoch_body(carry, _):
            p, os_, rk = carry
            rk, pk = jax.random.split(rk)
            perm = jax.random.permutation(pk, batch_size).reshape(n_minibatches, mb_size)

            def mb_body(c2, idxs):
                p2, os2 = c2

                def loss_fn(par):
                    lg, v = model.apply(par, b_obs[idxs])
                    lp_all = jax.nn.log_softmax(lg)
                    lp = lp_all[jnp.arange(mb_size), b_act[idxs]]
                    ratio = jnp.exp(lp - b_logp[idxs])
                    adv_m = b_adv[idxs]
                    pg1 = -adv_m * ratio
                    pg2 = -adv_m * jnp.clip(ratio, 0.8, 1.2)
                    pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
                    v_loss = 0.5 * jnp.mean((v - b_ret[idxs]) ** 2)
                    probs = jax.nn.softmax(lg)
                    ent = -jnp.mean(jnp.sum(probs * lp_all, axis=-1))
                    return pg_loss + 0.5 * v_loss - 0.02 * ent

                loss, grads = jax.value_and_grad(loss_fn)(p2)
                upd, os2 = opt.update(grads, os2, p2)
                return (optax.apply_updates(p2, upd), os2), loss

            (p, os_), _ = jax.lax.scan(mb_body, (p, os_), perm)
            return (p, os_, rk), None

        (params, opt_state, rng), _ = jax.lax.scan(epoch_body, (params, opt_state, rng), None, length=4)
        return params, opt_state, states, prev_coords, feats, rng

    t0 = time.time()
    for _ in range(num_updates):
        params, opt_state, states, prev_coords, feats, key = update_step(
            params, opt_state, states, prev_coords, feats, key
        )
    jax.block_until_ready(params)
    return model, params, round(time.time() - t0, 1)


# ==============================================================================
# Batched Zero-Shot Pixel Evaluation
# ==============================================================================

def evaluate_policy_episodes(
    game: str,
    policy_model: ActorCriticMLP,
    policy_params: Dict,
    detector_kind: str,
    det_model: SpaceMOC | None = None,
    det_params: Dict | None = None,
    clf16_info: Dict | None = None,
    n_episodes: int = 5,
    frame_skip: int = 4,
    max_steps: int = 1000,
    seed: int = 0,
    stochastic_eval: bool = False,
) -> List[float]:
    env = jaxatari.make(game)
    n_actions = env.action_space().n
    reset_v = jax.jit(jax.vmap(env.reset))
    step_v = jax.jit(jax.vmap(env.step))
    render_v = jax.jit(jax.vmap(env.render))
    gt_v = jax.jit(jax.vmap(lambda o: extract_gt_raw_jax(game, o)))
    policy_fn = jax.jit(lambda p, x: policy_model.apply(p, x)[0])
    det_fn = jax.jit(lambda p, x: det_model.apply(p, x, jax.random.PRNGKey(0), train=False)) if det_model else None

    def_raw = default_raw_np(game)
    rng_np = np.random.default_rng(seed * 77 + 13)

    keys = jnp.stack([jax.random.PRNGKey(1000 * seed + ep) for ep in range(n_episodes)])
    obs, states = reset_v(keys)
    if game in ("pong", "tennis", "breakout"):
        fire_acts = jnp.ones((n_episodes,), dtype=jnp.int32)
        for _ in range(frame_skip):
            obs, states, _, _, _ = step_v(states, fire_acts)

    cur_c = np.tile(def_raw[None, :], (n_episodes, 1))
    prev_c = cur_c.copy()
    ep_rets = np.zeros((n_episodes,), dtype=np.float64)
    finished = np.zeros((n_episodes,), dtype=bool)
    cap = 1600 if game == "pong" else max_steps

    for step_i in range(cap):
        if np.all(finished):
            break
        if detector_kind == "random":
            acts = rng_np.integers(0, n_actions, size=n_episodes).astype(np.int32)
        else:
            if detector_kind == "info_star":
                cur_c = np.asarray(gt_v(obs), dtype=np.float32)
            else:
                imgs = np.asarray(render_v(states), dtype=np.uint8)
                im64 = np.stack([
                    cv2.resize(imgs[b], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    for b in range(n_episodes)
                ], axis=0)
                out = det_fn(det_params, jnp.asarray(im64))
                zp_b = np.asarray(out["z_pres_prob_k"][:, :, 0])
                zw_b = np.asarray(out["z_where_k"])
                zwh_b = np.asarray(out["z_what_mean_k"])
                next_c = cur_c.copy()
                clf_ok = bool(clf16_info and clf16_info.get("fitted", False))
                for b in range(n_episodes):
                    if finished[b]:
                        continue
                    active = zp_b[b] > 0.5
                    if np.any(active) and clf_ok:
                        preds = clf16_info["clf"].predict(zwh_b[b, active])
                        next_c[b] = extract_pred_raw_np(game, zw_b[b, active], zp_b[b, active], preds, cur_c[b])
                    else:
                        next_c[b] = def_raw
                cur_c = next_c

            if step_i == 0:
                prev_c = cur_c.copy()
            feats = jax.vmap(lambda c, p: build_feature_vec(game, c, p))(jnp.asarray(cur_c), jnp.asarray(prev_c))
            logits = np.asarray(policy_fn(policy_params, feats))
            if stochastic_eval:
                # Mild temperature sampling avoids deterministic corner-stuck loops on shooters/mazes
                ex = np.exp((logits - np.max(logits, axis=-1, keepdims=True)) / 0.5)
                probs = ex / np.sum(ex, axis=-1, keepdims=True)
                acts = np.array([rng_np.choice(n_actions, p=probs[b]) for b in range(n_episodes)], dtype=np.int32)
            else:
                acts = np.argmax(logits, axis=-1).astype(np.int32)
            prev_c = cur_c.copy()

        j_acts = jnp.asarray(acts)
        for _ in range(frame_skip):
            obs, states, r, d, _ = step_v(states, j_acts)
            r_np = np.asarray(r, dtype=np.float64)
            d_np = np.asarray(d, dtype=bool)
            ep_rets += np.where(finished, 0.0, r_np)
            finished |= d_np

    return [float(v) for v in ep_rets]


def run_rl_benchmark(games: List[str], seeds=(0, 1, 2), eval_episodes=5, out_file: str = "moc_jax_rl.json"):
    rl_path = RESULTS_DIR / out_file
    rl_results: Dict[str, Dict] = json.loads(rl_path.read_text()) if rl_path.exists() else {}

    for game in games:
        print(f"\n==================== DOWNSTREAM RL: {game.upper()} ====================", flush=True)
        K_fg = get_k_fg(game)
        det_model = SpaceMOC(G=16, K_fg=K_fg, img_size=64, glimpse_size=12, z_what_dim=32, fg_sigma=0.15, bg_sigma=0.15)
        dummy_params = det_model.init(jax.random.PRNGKey(0), jnp.zeros((1, 64, 64, 3)), jax.random.PRNGKey(1), train=False)

        detectors = {}
        for mode in ["space", "space+m", "space+moc"]:
            p_path = CKPT_DIR / f"{game}_{mode.replace('+', '_')}_params.msgpack"
            c_path = CKPT_DIR / f"{game}_{mode.replace('+', '_')}_clf16.pkl"
            d_params = flax_ser.from_bytes(dummy_params, p_path.read_bytes())
            with open(c_path, "rb") as f:
                clf_info = pickle.load(f)
            detectors[mode] = (d_params, clf_info)
            print(f"  Loaded {mode:10s} ckpt | 16-shot fitted={clf_info.get('fitted')} test_acc={clf_info.get('acc_test', 0.0)*100:.1f}%", flush=True)

        per_method: Dict[str, List[float]] = {k: [] for k in ["random", "space", "space+m", "space+moc", "info_star"]}
        per_seed_means: Dict[str, List[float]] = {k: [] for k in per_method}

        lr_use = 2.0e-3 if game in ("boxing", "tennis", "breakout", "freeway") else 1.5e-3
        num_updates = 550 if game in ("pong", "tennis", "breakout", "freeway", "skiing") else 450
        stoch = game in ("mspacman", "phoenix", "spaceinvaders", "airraid", "riverraid", "asteroids", "frostbite", "gravitar", "seaquest")
        max_st = 900 if game in ("phoenix", "spaceinvaders", "airraid", "riverraid", "mspacman", "asteroids", "beamrider", "seaquest", "frostbite", "kangaroo", "gravitar", "enduro") else 1000

        for sd in seeds:
            p_model, p_params, tr_sec = train_info_star_ppo(
                game, seed=sd, num_envs=64, num_steps=128, num_updates=num_updates, lr=lr_use
            )
            info_rets = evaluate_policy_episodes(game, p_model, p_params, "info_star", n_episodes=eval_episodes, max_steps=max_st, seed=sd, stochastic_eval=stoch)
            rand_rets = evaluate_policy_episodes(game, p_model, p_params, "random", n_episodes=eval_episodes, max_steps=max_st, seed=sd)
            per_method["info_star"].extend(info_rets)
            per_seed_means["info_star"].append(float(np.mean(info_rets)))
            per_method["random"].extend(rand_rets)
            per_seed_means["random"].append(float(np.mean(rand_rets)))

            row_str = f"  [seed {sd} | PPO {tr_sec:4.1f}s] Info*={np.mean(info_rets):+7.1f} | Rand={np.mean(rand_rets):+7.1f}"
            for mode in ["space", "space+m", "space+moc"]:
                d_params, clf_info = detectors[mode]
                rets = evaluate_policy_episodes(
                    game, p_model, p_params, mode,
                    det_model=det_model, det_params=d_params, clf16_info=clf_info,
                    n_episodes=eval_episodes, max_steps=max_st, seed=sd, stochastic_eval=stoch,
                )
                per_method[mode].extend(rets)
                per_seed_means[mode].append(float(np.mean(rets)))
                row_str += f" | {mode}={np.mean(rets):+7.1f}"
            print(row_str, flush=True)

        game_out = {}
        for k in ["random", "space", "space+m", "space+moc", "info_star"]:
            vals = per_method[k]
            s_means = per_seed_means[k]
            game_out[k] = {
                "mean": round(float(np.mean(vals)), 2),
                "std": round(float(np.std(vals)), 2),
                "seed_std": round(float(np.std(s_means)), 2),
                "best": round(float(np.max(s_means)), 2),
                "episodes": [round(float(v), 2) for v in vals],
            }
        rl_results[game] = game_out
        print(f"  Summary {game}: " + " | ".join(f"{k}={game_out[k]['mean']:+.1f} (best {game_out[k]['best']:+.1f})" for k in game_out), flush=True)
        # Incremental save after every game so no progress is ever lost
        rl_path.write_text(json.dumps(rl_results, indent=2))
        if out_file == "moc_jax_rl.json":
            main_path = RESULTS_DIR / "moc_jax_results.json"
            if main_path.exists():
                data = json.loads(main_path.read_text())
                data["downstream_rl"] = rl_results
                main_path.write_text(json.dumps(data, indent=2))

    print(f"\nSaved all downstream RL results ({list(rl_results.keys())}) to {rl_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", nargs="+", default=["tennis", "phoenix", "airraid", "riverraid", "spaceinvaders", "mspacman"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--out-file", type=str, default="moc_jax_rl.json")
    args = parser.parse_args()
    run_rl_benchmark(args.games, seeds=tuple(args.seeds), eval_episodes=args.episodes, out_file=args.out_file)
