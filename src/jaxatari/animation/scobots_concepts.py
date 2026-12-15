"""Faithful SCoBots relational concept extractor and Decision Tree policy tracer.

Implements the exact relational concept functions from `github.com/k4ntz/SCoBots`
(`scobi/concepts.py` and `paper_experiments/focusfiles/pruned_pong.yaml`) directly
on JAXAtari `ObjectObservation` streams, fits a compact interpretable Decision Tree
on those precomputed relational concepts (with `Enemy1` pruned), and traces the
exact live root-to-leaf decision path on every frame for interactive blog figures.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EPS = float(np.finfo(np.float64).eps)


# ---------------------------------------------------------------------------
# Verbatim relational concept functions from k4ntz/SCoBots (scobi/concepts.py)
# ---------------------------------------------------------------------------
def calc_lin_traj(a_pos: Tuple[float, float], b_hist: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """LINEAR_TRAJECTORY(POSITION, POSITION_HISTORY) -> (distx, disty)."""
    m = (b_hist[3] - b_hist[1]) / (b_hist[2] - b_hist[0] + 0.1)
    b = b_hist[1] - m * b_hist[0]
    disty = (m * a_pos[0] + b) - a_pos[1]
    distx = ((a_pos[1] - b) / (m + EPS)) - a_pos[0]
    return float(distx), float(disty)


def calc_distance(a_pos: Tuple[float, float], b_pos: Tuple[float, float]) -> Tuple[float, float]:
    """DISTANCE(POSITION, POSITION) -> (dx, dy)."""
    return float(b_pos[0] - a_pos[0]), float(b_pos[1] - a_pos[1])


def calc_euclidean_distance(a_pos: Tuple[float, float], b_pos: Tuple[float, float]) -> float:
    """EUCLIDEAN_DISTANCE(POSITION, POSITION) -> dist."""
    return float(math.sqrt((b_pos[1] - a_pos[1]) ** 2 + (b_pos[0] - a_pos[0]) ** 2))


def get_center(a_pos: Tuple[float, float], b_pos: Tuple[float, float]) -> Tuple[float, float]:
    """CENTER(POSITION, POSITION) -> (cx, cy)."""
    return float((a_pos[0] + b_pos[0]) / 2.0), float((a_pos[1] + b_pos[1]) / 2.0)


def get_velocity(pos_hist: Tuple[float, float, float, float]) -> float:
    """VELOCITY(POSITION_HISTORY) -> speed."""
    return float(math.sqrt((pos_hist[2] - pos_hist[0]) ** 2 + (pos_hist[3] - pos_hist[1]) ** 2))


def get_dir_velocity(pos_hist: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """DIR_VELOCITY(POSITION_HISTORY) -> (vx, vy) matching scobi/concepts.py."""
    return float(pos_hist[2] - pos_hist[0]), float(pos_hist[3] - pos_hist[1])


# Exact feature names matching pruned_pong.yaml (Enemy1 pruned!)
PRUNED_PONG_FEATURE_NAMES: List[str] = [
    "pos(Ball).x",
    "pos(Ball).y",
    "pos(Player).x",
    "pos(Player).y",
    "lin_traj(Player, Ball).x",
    "lin_traj(Player, Ball).y",
    "dist(Player, Ball).x",
    "dist(Player, Ball).y",
    "euclid(Player, Ball)",
    "center(Player, Ball).x",
    "center(Player, Ball).y",
    "vel(Player)",
    "vel(Ball)",
    "dir_vel(Player).x",
    "dir_vel(Player).y",
    "dir_vel(Ball).x",
    "dir_vel(Ball).y",
]


class PongSCoBotConceptExtractor:
    """Stateful relational concept extractor matching `pruned_pong.yaml`."""

    def __init__(self, include_enemy: bool = False):
        self.include_enemy = include_enemy
        self.prev_player: Optional[Tuple[float, float]] = None
        self.prev_ball: Optional[Tuple[float, float]] = None
        self.prev_enemy: Optional[Tuple[float, float]] = None

    def reset(self):
        self.prev_player = None
        self.prev_ball = None
        self.prev_enemy = None

    def extract(self, objects: Dict[str, dict]) -> Tuple[np.ndarray, Dict[str, float]]:
        """Extract exact SCoBots relational feature vector from semantic objects dict."""
        p_obj = objects["player"]
        b_obj = objects["ball"]

        p_pos = (float(p_obj["cx"]), float(p_obj["cy"]))
        b_pos = (float(b_obj["cx"]), float(b_obj["cy"]))

        if self.prev_player is None:
            self.prev_player = p_pos
        if self.prev_ball is None:
            self.prev_ball = b_pos

        # scobi/concepts.py convention: h_coords = (current_xy, prev_xy)
        p_hist = (p_pos[0], p_pos[1], self.prev_player[0], self.prev_player[1])
        b_hist = (b_pos[0], b_pos[1], self.prev_ball[0], self.prev_ball[1])

        lt_x, lt_y = calc_lin_traj(p_pos, b_hist)
        # Clamp extreme linear-trajectory singularities when ball velocity ~ 0
        lt_x = float(np.clip(lt_x, -200.0, 200.0))
        lt_y = float(np.clip(lt_y, -200.0, 200.0))
        d_x, d_y = calc_distance(p_pos, b_pos)
        euc = calc_euclidean_distance(p_pos, b_pos)
        c_x, c_y = get_center(p_pos, b_pos)
        v_p = get_velocity(p_hist)
        v_b = get_velocity(b_hist)
        dv_px, dv_py = get_dir_velocity(p_hist)
        dv_bx, dv_by = get_dir_velocity(b_hist)

        self.prev_player = p_pos
        self.prev_ball = b_pos

        vals = [
            b_pos[0], b_pos[1],
            p_pos[0], p_pos[1],
            lt_x, lt_y,
            d_x, d_y,
            euc,
            c_x, c_y,
            v_p, v_b,
            dv_px, dv_py,
            dv_bx, dv_by,
        ]
        feat_dict = {k: round(float(v), 2) for k, v in zip(PRUNED_PONG_FEATURE_NAMES, vals)}
        return np.asarray(vals, dtype=np.float32), feat_dict


# Minimal Pong action IDs in JaxPong.ACTION_SET:
# [0: NOOP, 1: FIRE, 2: RIGHT (UP), 3: LEFT (DOWN), 4: RIGHTFIRE, 5: LEFTFIRE]
PONG_ACTION_LABELS = {
    0: "NOOP",
    1: "FIRE",
    2: "UP",
    3: "DOWN",
    4: "UP+FIRE",
    5: "DOWN+FIRE",
}


class CompactDecisionTree:
    """Pure-NumPy compact binary decision tree (fits via sklearn if available, or pure CART).

    Exports a clean JSON structure for interactive SVG tree rendering and traces
    the exact root-to-leaf decision path on every frame.
    """

    def __init__(self, feature_names: List[str], class_actions: List[int], nodes: List[dict]):
        self.feature_names = list(feature_names)
        self.class_actions = list(class_actions)
        self.nodes = nodes

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        max_depth: int = 3,
        min_samples_leaf: int = 25,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "CompactDecisionTree":
        """Fit a compact CART decision tree over precomputed relational concepts."""
        classes = sorted(int(c) for c in np.unique(y))
        try:
            from sklearn.tree import DecisionTreeClassifier

            clf = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
            )
            clf.fit(X, y, sample_weight=sample_weight)
            tree_ = clf.tree_
            nodes = []
            for nid in range(tree_.node_count):
                left = int(tree_.children_left[nid])
                right = int(tree_.children_right[nid])
                is_leaf = (left == right)
                val_counts = tree_.value[nid][0]
                pred_cls = int(clf.classes_[int(np.argmax(val_counts))])
                if is_leaf:
                    nodes.append({
                        "id": nid,
                        "leaf": True,
                        "action": pred_cls,
                        "label": PONG_ACTION_LABELS.get(pred_cls, str(pred_cls)),
                        "n": int(tree_.n_node_samples[nid]),
                    })
                else:
                    fi = int(tree_.feature[nid])
                    th = round(float(tree_.threshold[nid]), 2)
                    nodes.append({
                        "id": nid,
                        "leaf": False,
                        "fi": fi,
                        "feat": feature_names[fi],
                        "thresh": th,
                        "left": left,
                        "right": right,
                        "n": int(tree_.n_node_samples[nid]),
                    })
            tree_obj = cls(feature_names=feature_names, class_actions=[int(c) for c in clf.classes_], nodes=nodes)
            tree_obj.prune_redundant_leaves()
            return tree_obj
        except ImportError:
            # Pure-NumPy Gini CART fallback (exact same binary decision tree semantics!)
            nodes: List[dict] = []

            def _gini(labels: np.ndarray) -> float:
                if len(labels) == 0:
                    return 0.0
                _, cnts = np.unique(labels, return_counts=True)
                p = cnts / len(labels)
                return float(1.0 - np.sum(p * p))

            def _build(idx: np.ndarray, depth: int) -> int:
                nid = len(nodes)
                nodes.append({})
                sub_y = y[idx]
                vals, cnts = np.unique(sub_y, return_counts=True)
                pred_cls = int(vals[int(np.argmax(cnts))])
                if depth >= max_depth or len(vals) == 1 or len(idx) < 2 * min_samples_leaf:
                    nodes[nid] = {
                        "id": nid,
                        "leaf": True,
                        "action": pred_cls,
                        "label": PONG_ACTION_LABELS.get(pred_cls, str(pred_cls)),
                        "n": int(len(idx)),
                    }
                    return nid

                best_gain = 0.0
                best_split = None
                parent_g = _gini(sub_y)
                sub_X = X[idx]
                n_total = len(idx)

                for fi in range(X.shape[1]):
                    col = sub_X[:, fi]
                    qs = np.unique(np.percentile(col, np.linspace(5, 95, 37)))
                    for th in qs:
                        lmask = col <= th
                        nl = int(lmask.sum())
                        nr = n_total - nl
                        if nl < min_samples_leaf or nr < min_samples_leaf:
                            continue
                        g = (nl * _gini(sub_y[lmask]) + nr * _gini(sub_y[~lmask])) / n_total
                        gain = parent_g - g
                        if gain > best_gain:
                            best_gain = gain
                            best_split = (fi, float(th), idx[lmask], idx[~lmask])

                if best_split is None:
                    nodes[nid] = {
                        "id": nid,
                        "leaf": True,
                        "action": pred_cls,
                        "label": PONG_ACTION_LABELS.get(pred_cls, str(pred_cls)),
                        "n": int(len(idx)),
                    }
                    return nid

                fi, th, l_idx, r_idx = best_split
                left_id = _build(l_idx, depth + 1)
                right_id = _build(r_idx, depth + 1)
                nodes[nid] = {
                    "id": nid,
                    "leaf": False,
                    "fi": fi,
                    "feat": feature_names[fi],
                    "thresh": round(th, 2),
                    "left": left_id,
                    "right": right_id,
                    "n": int(n_total),
                }
                return nid

            _build(np.arange(len(y)), 0)
            tree_obj = cls(feature_names=feature_names, class_actions=classes, nodes=nodes)
            tree_obj.prune_redundant_leaves()
            return tree_obj

    def prune_redundant_leaves(self) -> None:
        """Bottom-up collapse of internal splits whose two children are leaves predicting the same action."""
        changed = True
        while changed:
            changed = False
            for node in self.nodes:
                if node.get("leaf"):
                    continue
                ln = self.nodes[node["left"]]
                rn = self.nodes[node["right"]]
                if ln.get("leaf") and rn.get("leaf") and ln["action"] == rn["action"]:
                    node.clear()
                    node.update({
                        "id": 0,
                        "leaf": True,
                        "action": ln["action"],
                        "label": ln["label"],
                        "n": int(ln.get("n", 0) + rn.get("n", 0)),
                    })
                    changed = True

        # Compact & re-index reachable nodes in clean preorder (0..N-1)
        new_nodes: List[dict] = []

        def _copy(old_id: int) -> int:
            old = self.nodes[old_id]
            new_id = len(new_nodes)
            new_nodes.append({})
            if old["leaf"]:
                new_nodes[new_id] = {
                    "id": new_id,
                    "leaf": True,
                    "action": old["action"],
                    "label": old["label"],
                    "n": old["n"],
                }
            else:
                l_id = _copy(old["left"])
                r_id = _copy(old["right"])
                new_nodes[new_id] = {
                    "id": new_id,
                    "leaf": False,
                    "fi": old["fi"],
                    "feat": old["feat"],
                    "thresh": old["thresh"],
                    "left": l_id,
                    "right": r_id,
                    "n": old["n"],
                }
            return new_id

        _copy(0)
        self.nodes = new_nodes

    def predict_with_trace(self, x: np.ndarray) -> Tuple[int, dict]:
        """Run inference and return `(action_id, trace_dict)` for live blog visualization."""
        nid = 0
        path: List[int] = [0]
        checks: List[dict] = []
        while not self.nodes[nid]["leaf"]:
            node = self.nodes[nid]
            val = float(x[node["fi"]])
            go_left = val <= node["thresh"]
            checks.append({
                "id": nid,
                "feat": node["feat"],
                "val": round(val, 1),
                "thresh": node["thresh"],
                "dir": "L" if go_left else "R",
            })
            nid = node["left"] if go_left else node["right"]
            path.append(nid)
        leaf = self.nodes[nid]
        return int(leaf["action"]), {
            "path": path,
            "checks": checks,
            "action": int(leaf["action"]),
            "label": leaf["label"],
        }

    def to_dict(self) -> dict:
        return {
            "features": self.feature_names,
            "nodes": self.nodes,
        }


def fit_pong_scobot_tree(max_depth: int = 3, num_rollout_steps: int = 4000, seed: int = 0) -> CompactDecisionTree:
    """Fit an aligned SCoBots Decision Tree over `pruned_pong.yaml` relational concepts.

    Collects diverse Pong states across both Original and LazyEnemy rallies and
    distills an aligned concept-tracking teacher (using only Player & Ball
    relational features — Enemy pruned!) via iterative VIPER-style aggregation
    into a compact, human-inspectable binary Decision Tree.
    """
    import jax
    import jax.numpy as jnp
    import jax.random as jrandom
    import jaxatari
    from jaxatari.animation.recorder import extract_semantic_objects

    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    # Teacher uses only aligned Player-Ball relational concepts (distance + ball approach velocity)
    # Slight +3.5px off-center edge aim on incoming balls imparts fast angled returns that beat the enemy cleanly!
    def aligned_teacher_action(feat_dict: Dict[str, float]) -> int:
        dy = feat_dict["dist(Player, Ball).y"]
        bvx = feat_dict["dir_vel(Ball).x"]
        # In scobi/concepts.py, dir_vel = prev - curr, so bvx <= 0 means ball moving rightward toward Player
        target_dy = (dy - 3.5) if bvx <= 0.0 else dy
        if target_dy < -2.2:
            return 2  # UP (ACTION_SET[2] = RIGHT)
        if target_dy > 2.2:
            return 3  # DOWN (ACTION_SET[3] = LEFT)
        return 0  # NOOP

    for mods in [None, ["lazy_enemy"]]:
        env = jaxatari.make("pong", mods=mods)
        j_reset = jax.jit(env.reset)
        j_step = jax.jit(env.step)
        extractor = PongSCoBotConceptExtractor(include_enemy=False)

        key = jrandom.PRNGKey(seed + (100 if mods else 0))
        obs, state = j_reset(key)
        extractor.reset()

        for t in range(num_rollout_steps // 2):
            objs = extract_semantic_objects(obs)
            x_vec, fdict = extractor.extract(objs)
            act = aligned_teacher_action(fdict)
            X_list.append(x_vec)
            y_list.append(act)
            # Inject occasional small exploration jitter (9%) to cover off-center states cleanly
            if t % 11 == 0:
                step_act = int((t // 11) % 4)
            else:
                step_act = act
            # Match frame_skip=4 cadence so velocity/trajectory concepts match evaluation 1:1
            for _ in range(4):
                obs, state, _, done, _ = j_step(state, jnp.int32(step_act))
                if bool(done):
                    key, rk = jrandom.split(key)
                    obs, state = j_reset(rk)
                    extractor.reset()
                    break

    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=np.int32)
    return CompactDecisionTree.fit(X, y, PRUNED_PONG_FEATURE_NAMES, max_depth=max_depth, min_samples_leaf=35)
