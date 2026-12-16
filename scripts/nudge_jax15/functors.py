"""Universal Differentiable First-Order Logic Functors for JAXAtari ObjectObservations.

Implements the NSFR / NUDGE differentiable forward-chaining primitives
(Delfosse*, Shindo*, Dhami & Kersting, NeurIPS 2023) natively in JAX over
JAXAtari's unified `ObjectObservation(x, y, width, height, active, visual_id,
state, orientation)` representation.

All predicates return fuzzy truth valuations in [0, 1] and are fully
differentiable via `jax.grad` for both LogicPPO training and input-atom
gradient explanations (∂v_A / ∂v^(0)).
"""
from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp


# ============================================================================
# 1. Core NSFR Fuzzy Logic Connectives
# ============================================================================
def softor(xs: jnp.ndarray, axis: int = 0, gamma: float = 0.05) -> jnp.ndarray:
    """Smooth existential quantifier / disjunction: gamma * logsumexp(x / gamma).

    Matches NUDGE Eq. (4)–(6). Note that when all elements are ~0, standard
    logsumexp adds gamma * log(N); we subtract that baseline bias so an empty
    existential over N=252 pellets stays at 0.0 instead of drifting upward!
    """
    n = xs.shape[axis]
    if n == 1:
        return jnp.clip(jnp.squeeze(xs, axis=axis), 0.0, 1.0)
    # Exact smooth max in [0, 1] that equals 0 when all xs == 0 and ~max(xs) otherwise:
    # Using temperature-scaled softmax-weighted sum OR bias-corrected logsumexp.
    # For NUDGE fidelity, use max-anchored smooth logsumexp with zero floor:
    lse = gamma * jax.scipy.special.logsumexp(xs / gamma, axis=axis)
    bias = gamma * jnp.log(jnp.float32(n))
    # Rescale from [bias, 1 + bias] -> [0, 1] softly, or simpler: clamp(lse - bias)
    # Wait: if one element is 1.0 and (n-1) are 0.0, lse ≈ 1.0 (not 1+bias).
    # Instead, probabilistic soft-OR (noisy-OR / smooth max):
    #   soft_max = sum(softmax(xs / gamma) * xs) gives exact 0 when all 0 and exact 1 when any 1,
    #   with non-vanishing smooth gradients to every active grounding!
    weights = jax.nn.softmax(xs / gamma, axis=axis)
    return jnp.clip(jnp.sum(weights * xs, axis=axis), 0.0, 1.0)


def t_and(*xs: jnp.ndarray) -> jnp.ndarray:
    """Product t-norm conjunction."""
    out = xs[0]
    for x in xs[1:]:
        out = out * x
    return out


def t_not(x: jnp.ndarray) -> jnp.ndarray:
    """Fuzzy negation."""
    return 1.0 - x


def smooth_gt(x: jnp.ndarray, thresh: float, scale: float = 2.0) -> jnp.ndarray:
    return jax.nn.sigmoid((x - thresh) / scale)


def smooth_lt(x: jnp.ndarray, thresh: float, scale: float = 2.0) -> jnp.ndarray:
    return jax.nn.sigmoid((thresh - x) / scale)


def smooth_between(x: jnp.ndarray, lo: float, hi: float, scale: float = 1.8) -> jnp.ndarray:
    return smooth_gt(x, lo, scale) * smooth_lt(x, hi, scale)


def smooth_eq(x: jnp.ndarray, target: float, tol: float = 0.5, scale: float = 0.3) -> jnp.ndarray:
    return smooth_lt(jnp.abs(x - target), tol, scale)


# ============================================================================
# 2. Universal ObjectObservation Geometry Extractors
# ============================================================================
def obj_center(obj, idx: int | None = None) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return (cx, cy, active_float) for a scalar or vector ObjectObservation."""
    x = jnp.asarray(obj.x, dtype=jnp.float32)
    y = jnp.asarray(obj.y, dtype=jnp.float32)
    w = jnp.asarray(obj.width, dtype=jnp.float32)
    h = jnp.asarray(obj.height, dtype=jnp.float32)
    act = (jnp.asarray(obj.active) > 0).astype(jnp.float32)
    if idx is not None:
        x, y, w, h, act = x[idx], y[idx], w[idx], h[idx], act[idx]
    return x + 0.5 * w, y + 0.5 * h, act


def squeeze_scalar_obj(obj):
    """Handle scalar OR length-1 array ObjectObservation (e.g. Montezuma player)."""
    x = jnp.asarray(obj.x, dtype=jnp.float32).reshape(())
    y = jnp.asarray(obj.y, dtype=jnp.float32).reshape(())
    w = jnp.asarray(obj.width, dtype=jnp.float32).reshape(())
    h = jnp.asarray(obj.height, dtype=jnp.float32).reshape(())
    act = (jnp.asarray(obj.active).reshape(()) > 0).astype(jnp.float32)
    ori = jnp.asarray(obj.orientation, dtype=jnp.float32).reshape(())
    return x + 0.5 * w, y + 0.5 * h, act, ori


# ============================================================================
# 3. Universal Relational Spatial Functors (First-Order Predicates)
# ============================================================================
def on_left(px: jnp.ndarray, ox: jnp.ndarray, margin: float = 2.0, scale: float = 2.5) -> jnp.ndarray:
    """True iff object O is to the left of player P (ox < px - margin)."""
    return smooth_gt(px - ox, margin, scale)


def on_right(px: jnp.ndarray, ox: jnp.ndarray, margin: float = 2.0, scale: float = 2.5) -> jnp.ndarray:
    """True iff object O is to the right of player P (ox > px + margin)."""
    return smooth_gt(ox - px, margin, scale)


def above(py: jnp.ndarray, oy: jnp.ndarray, margin: float = 2.0, scale: float = 2.5) -> jnp.ndarray:
    """True iff object O is above player P in screen coords (oy < py - margin)."""
    return smooth_gt(py - oy, margin, scale)


def below(py: jnp.ndarray, oy: jnp.ndarray, margin: float = 2.0, scale: float = 2.5) -> jnp.ndarray:
    """True iff object O is below player P in screen coords (oy > py + margin)."""
    return smooth_gt(oy - py, margin, scale)


def same_x(px: jnp.ndarray, ox: jnp.ndarray, tol: float = 6.0, scale: float = 2.0) -> jnp.ndarray:
    """True iff |px - ox| < tol."""
    return smooth_lt(jnp.abs(px - ox), tol, scale)


def same_y(py: jnp.ndarray, oy: jnp.ndarray, tol: float = 6.0, scale: float = 2.0) -> jnp.ndarray:
    """True iff |py - oy| < tol."""
    return smooth_lt(jnp.abs(py - oy), tol, scale)


def closeby(
    px: jnp.ndarray,
    py: jnp.ndarray,
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    rad: float = 28.0,
    scale: float = 5.0,
) -> jnp.ndarray:
    """True iff Euclidean distance between P and O is below `rad`."""
    dist = jnp.sqrt((px - ox) ** 2 + (py - oy) ** 2 + 1e-4)
    return smooth_lt(dist, rad, scale)


def facing_right(ori_deg: jnp.ndarray) -> jnp.ndarray:
    """JAXAtari convention: 90 deg = facing right, 270 deg = facing left."""
    return smooth_lt(jnp.abs(ori_deg - 90.0), 45.0, scale=8.0)


def facing_left(ori_deg: jnp.ndarray) -> jnp.ndarray:
    return smooth_lt(jnp.abs(ori_deg - 270.0), 45.0, scale=8.0)


# ============================================================================
# 4. Existential & Nearest-Entity Selection Functors
# ============================================================================
def exists(truth_vec: jnp.ndarray, gamma: float = 0.06) -> jnp.ndarray:
    """Existential quantifier ∃O. P(O) over a 1D vector of grounded object valuations."""
    return softor(jnp.atleast_1d(truth_vec), axis=0, gamma=gamma)


def nearest_object(
    px: jnp.ndarray,
    py: jnp.ndarray,
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    mask: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Select the closest active object matching `mask ∈ [0, 1]`.

    Returns (nx, ny, dist, any_active_float).
    """
    ox = jnp.atleast_1d(ox)
    oy = jnp.atleast_1d(oy)
    mask = jnp.atleast_1d(mask)
    valid = mask > 0.5
    dist = jnp.sqrt((px - ox) ** 2 + (py - oy) ** 2 + 1e-4)
    masked_dist = jnp.where(valid, dist, jnp.float32(1e5))
    idx = jnp.argmin(masked_dist)
    any_valid = jnp.any(valid).astype(jnp.float32)
    return ox[idx], oy[idx], jnp.where(any_valid > 0.5, dist[idx], jnp.float32(250.0)), any_valid


def nearest_below(
    px: jnp.ndarray,
    py: jnp.ndarray,
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    mask: jnp.ndarray,
    min_dy: float = 2.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Select the closest active object strictly below `py + min_dy` (vertical priority)."""
    ox = jnp.atleast_1d(ox)
    oy = jnp.atleast_1d(oy)
    mask = jnp.atleast_1d(mask)
    dy = oy - py
    valid = (mask > 0.5) & (dy > min_dy)
    score = jnp.where(valid, dy + 0.15 * jnp.abs(ox - px), jnp.float32(1e5))
    idx = jnp.argmin(score)
    any_valid = jnp.any(valid).astype(jnp.float32)
    return ox[idx], oy[idx], jnp.where(any_valid > 0.5, dy[idx], jnp.float32(250.0)), any_valid


# ============================================================================
# 5. Angular Aiming & Rotation Functors (Asteroids, Gravitar)
# ============================================================================
def angular_relations(
    px: jnp.ndarray,
    py: jnp.ndarray,
    ux: jnp.ndarray,
    uy: jnp.ndarray,
    tx: jnp.ndarray,
    ty: jnp.ndarray,
    align_cos: float = 0.90,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Given ship heading unit vector (ux, uy) in screen coords (+x right, +y down)
    and target (tx, ty), return differentiable valuations:
      (aim_aligned, need_turn_cw, need_turn_ccw, facing_away)
    Note: in screen coords (+x right, +y down), clockwise rotation has positive 2D cross
    product: cross = ux * dy - uy * dx > 0 means target is clockwise (press RIGHT).
    """
    dx = tx - px
    dy = ty - py
    norm = jnp.sqrt(dx * dx + dy * dy + 1e-4)
    ndx, ndy = dx / norm, dy / norm
    dot = ux * ndx + uy * ndy
    cross = ux * ndy - uy * ndx  # >0 => target is clockwise (RIGHT), <0 => CCW (LEFT)

    aligned = smooth_gt(dot, align_cos, scale=0.06)
    turn_cw = smooth_gt(cross, 0.08, scale=0.08) * t_not(aligned)
    turn_ccw = smooth_lt(cross, -0.08, scale=0.08) * t_not(aligned)
    away = smooth_lt(dot, -0.2, scale=0.15)
    return aligned, turn_cw, turn_ccw, away


# ============================================================================
# 6. Generic Differentiable Horn-Clause Policy Forward Pass
# ============================================================================
def compile_clause_action_map(clause_specs: list, n_actions: int) -> jnp.ndarray:
    """Build binary mask matrix M of shape (n_actions, n_clauses) mapping clauses to actions."""
    n_clauses = len(clause_specs)
    mat = jnp.zeros((n_actions, n_clauses), dtype=jnp.float32)
    for c_idx, spec in enumerate(clause_specs):
        mat = mat.at[int(spec["act"]), c_idx].set(1.0)
    return mat


def logic_policy_forward(
    W: jnp.ndarray,
    clause_bodies: jnp.ndarray,
    act_clause_mask: jnp.ndarray,
    temp: float = 0.08,
    gamma: float = 0.05,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generic NUDGE differentiable forward chaining & action extraction (Eq. 3–7).

    Args:
        W: learnable clause log-weights of shape (n_clauses,).
        clause_bodies: evaluated body truth values in [0, 1], shape (n_clauses,).
        act_clause_mask: (n_actions, n_clauses) binary mapping from clauses to actions.
        temp: softmax action temperature.
        gamma: softor smoothness.

    Returns:
        (logits, action_valuations, weighted_clauses)
    """
    clause_w = jax.nn.sigmoid(W)  # (C,) in (0, 1)
    wc = clause_w * clause_bodies  # (C,)

    # Aggregate multiple purpose-annotated clauses targeting the same action via softor^gamma.
    # For actions with NO associated clauses, valuation is 0.0 (masked cleanly to -1e4 logit
    # so the logic actor only samples over actions grounded in its Prolog program, exact NUDGE!).
    masked_wc = act_clause_mask * wc[None, :]  # (A, C)
    has_clause = jnp.sum(act_clause_mask, axis=1) > 0.5  # (A,)

    # Compute softor across only the clauses belonging to each action
    neg_inf = jnp.where(act_clause_mask > 0.5, masked_wc / gamma, jnp.float32(-1e4))
    sm_w = jax.nn.softmax(neg_inf, axis=1) * act_clause_mask
    v_act = jnp.clip(jnp.sum(sm_w * masked_wc, axis=1), 0.0, 1.0)
    v_act = jnp.where(has_clause, v_act, jnp.float32(0.0))

    logits = jnp.where(has_clause, v_act / temp, jnp.float32(-1e4))
    return logits, v_act, wc
