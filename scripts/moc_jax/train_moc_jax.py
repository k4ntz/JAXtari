"""Full 8-Game Multi-Seed Pure-JAX MOC Reproduction Runner on JAXAtari.

Trains and evaluates:
  - SPACE (baseline)
  - SPACE + MOC (w/o OC)  [motion supervision only]
  - SPACE + MOC           [full: motion supervision + contrastive object continuity]
  - SLAT (Slot Attention baseline)
  - SLAT + MOC            [Slot Attention + motion Soft-Dice/BCE + object continuity]

across all 8 JAXAtari MOC benchmarks (7 exact ECML/PKDD 2023 Atari games +
Phoenix as the fixed-screen vertical gallery-shooter equivalent for Carnival):
    airraid, boxing, phoenix, mspacman, pong, riverraid, spaceinvaders, tennis

Outputs per-game JSON metrics, convergence curves (steps to F1 > 50%),
real JAXAtari sample frames + bounding boxes + 2D PCA z_what embeddings for
interactive visualization, and Boxing/Pong detector checkpoints for downstream RL.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import flax.serialization as flax_ser
import jax
import jax.numpy as jnp
import numpy as np
import optax
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import ALL_GAMES, GAME_CLASSES, GAME_DISPLAY_NAMES, JAX15_GAMES, MOC_GAMES, generate_game_dataset
from metrics import (
    compute_misalignment,
    evaluate_detection,
    evaluate_representations,
    evaluate_slot_fg_ari,
    match_embeddings_to_gt,
    z_where_to_boxes,
)
from models import (
    SlotAttentionMOC,
    SpaceMOC,
    compute_moc_motion_loss,
    compute_object_continuity_loss,
    compute_slat_moc_loss,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
FRAMES_DIR = RESULTS_DIR / "frames"
CKPT_DIR = RESULTS_DIR / "checkpoints"


def get_k_fg(game: str) -> int:
    if game == "spaceinvaders":
        return 44
    if game == "frostbite":
        return 24
    if game == "phoenix":
        return 20
    return 16


# ==============================================================================
# SpaceMOC Training & Evaluation
# ==============================================================================

def train_and_eval_space(
    ds: Dict,
    mode: str,
    seed: int,
    steps: int = 450,
    B: int = 4,
    lr: float = 1.5e-3,
    w_m: float = 15.0,
    w_oc: float = 25.0,
) -> Dict:
    game = ds["game"]
    T = ds["train_rgb"].shape[1]
    K_fg = get_k_fg(game)
    model = SpaceMOC(G=16, K_fg=K_fg, img_size=64, glimpse_size=12, z_what_dim=32, fg_sigma=0.15, bg_sigma=0.15)

    key = jax.random.PRNGKey(seed * 97 + ALL_GAMES.index(game) * 13)
    key, ik, rk = jax.random.split(key, 3)
    params = model.init(ik, jnp.zeros((B * T, 64, 64, 3)), rk, train=True)
    sched = optax.cosine_decay_schedule(lr, steps, alpha=0.1)
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(sched))
    opt_state = opt.init(params)

    use_motion = mode != "space"
    use_oc = mode == "space+moc"

    @jax.jit
    def train_step(params, opt_state, x, mot, mzp, mzw, rng, cooling, w_oc_s, tau):
        def loss_fn(p):
            out = model.apply(
                p,
                x,
                rng,
                motion=mot if use_motion else None,
                motion_z_pres=mzp if use_motion else None,
                motion_z_where=mzw if use_motion else None,
                motion_cooling=cooling if use_motion else 0.0,
                tau=tau,
                train=True,
            )
            loss = out["elbo_loss"]
            if use_motion:
                loss = loss + w_m * compute_moc_motion_loss(out, mot, mzp, mzw)
            if use_oc:
                loss = loss + w_oc_s * compute_object_continuity_loss(
                    out["z_what_mean_k"], out["z_where_k_eff"], out["z_pres_prob_k_eff"], B=B, T=T
                )
            return loss

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    @jax.jit
    def eval_batch(params, x):
        return model.apply(params, x, jax.random.PRNGKey(0), train=False)

    def infer(params, arr: np.ndarray):
        zw_full, zp_full, zw_k, zp_k, zwh_k = [], [], [], [], []
        for i in range(0, len(arr), 64):
            o = eval_batch(params, jnp.asarray(arr[i : i + 64]))
            zw_full.append(np.asarray(o["z_where_pure"]))
            zp_full.append(np.asarray(o["z_pres_prob_pure"]))
            zw_k.append(np.asarray(o["z_where_k"]))
            zp_k.append(np.asarray(o["z_pres_prob_k"]))
            zwh_k.append(np.asarray(o["z_what_mean_k"]))
        return (
            np.concatenate(zw_full, 0),
            np.concatenate(zp_full, 0),
            np.concatenate(zw_k, 0),
            np.concatenate(zp_k, 0),
            np.concatenate(zwh_k, 0),
        )

    def eval_det_only(params):
        te_x = ds["test_rgb"].reshape(-1, 64, 64, 3)
        zw_f, zp_f, _, _, _ = infer(params, te_x)
        pb = z_where_to_boxes(zw_f, zp_f, threshold=0.5)
        return evaluate_detection(pb, ds["gt_boxes_test"])

    rng_np = np.random.default_rng(seed * 1009 + ALL_GAMES.index(game))
    n_tr = ds["train_rgb"].shape[0]
    eval_points = [25, 50, 75, 100, 150, 200, 300, steps]
    curve: List[Dict] = []
    steps_to_50 = None

    t0 = time.time()
    for s in range(1, steps + 1):
        idx = rng_np.integers(0, n_tr, size=B)
        x = jnp.asarray(ds["train_rgb"][idx].reshape(B * T, 64, 64, 3))
        mot = jnp.asarray(ds["train_motion"][idx].reshape(B * T, 64, 64, 1))
        mzp = jnp.asarray(ds["train_mzp"][idx].reshape(B * T, 256, 1))
        mzw = jnp.asarray(ds["train_mzw"][idx].reshape(B * T, 256, 4))
        key, sk = jax.random.split(key)
        frac = s / steps
        cooling = float(max(0.0, 0.7 * (1.0 - frac / 0.40)))
        w_oc_s = float(w_oc * min(1.0, max(0.0, (frac - 0.20) / 0.25)))
        tau = float(max(0.5, 2.5 - 2.0 * frac))
        params, opt_state, loss = train_step(params, opt_state, x, mot, mzp, mzw, sk, cooling, w_oc_s, tau)
        if s in eval_points:
            loss.block_until_ready()
            d_chk = eval_det_only(params)
            curve.append({"step": s, "f1": d_chk["f1"], "count_acc": d_chk["count_acc"]})
            if steps_to_50 is None and d_chk["f1"] >= 50.0:
                steps_to_50 = s

    loss.block_until_ready()
    elapsed = round(time.time() - t0, 1)

    # Full final evaluation (detection on full 256 grid + representation metrics on top-K matched z_what)
    te_x = ds["test_rgb"].reshape(-1, 64, 64, 3)
    tr_x = ds["train_rgb"].reshape(-1, 64, 64, 3)[:640]
    zw_f_te, zp_f_te, zw_k_te, zp_k_te, zwh_k_te = infer(params, te_x)
    zw_f_tr, zp_f_tr, zw_k_tr, zp_k_tr, zwh_k_tr = infer(params, tr_x)

    pb_full_te = z_where_to_boxes(zw_f_te, zp_f_te, threshold=0.5)
    det = evaluate_detection(pb_full_te, ds["gt_boxes_test"])

    pb_k_te = z_where_to_boxes(zw_k_te, zp_k_te, threshold=0.5)
    pb_k_tr = z_where_to_boxes(zw_k_tr, zp_k_tr, threshold=0.5)
    X_tr, Y_tr = match_embeddings_to_gt(pb_k_tr, zwh_k_tr, zp_k_tr, ds["gt_boxes_train"][:640], ds["gt_labels_train"][:640])
    X_te, Y_te = match_embeddings_to_gt(pb_k_te, zwh_k_te, zp_k_te, ds["gt_boxes_test"], ds["gt_labels_test"])
    rep = evaluate_representations(X_tr, Y_tr, X_te, Y_te, seed=seed)

    # Extra artifacts for seed 0 (sample frames, 2D PCA embeddings, Boxing/Pong RL checkpoints)
    extras = {}
    if seed == 0:
        sample_boxes = []
        for si in range(min(4, ds["test_rgb"].shape[0])):
            b = pb_full_te[si * T]
            sample_boxes.append([[round(float(v), 4) for v in row] for row in b[:40]])
        extras["sample_boxes"] = sample_boxes

        if len(X_te) >= 12 and len(np.unique(Y_te)) >= 2:
            pca = PCA(n_components=2, random_state=0)
            pts = pca.fit_transform(X_te)
            rng_sub = np.random.default_rng(0)
            take = min(220, len(pts))
            idx_sub = rng_sub.choice(len(pts), size=take, replace=False)
            extras["pca_points"] = [
                {"x": round(float(pts[i, 0]), 3), "y": round(float(pts[i, 1]), 3), "cls": int(Y_te[i])}
                for i in idx_sub
            ]

        if True:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            ckpt_path = CKPT_DIR / f"{game}_{mode.replace('+', '_')}_params.msgpack"
            ckpt_path.write_bytes(flax_ser.to_bytes(params))
            # Also fit & save 16-shot RidgeClassifier on matched training z_what (matching MOC Table 2!)
            clf_info = {"fitted": False, "classes": GAME_CLASSES[game]}
            if len(X_tr) >= 10:
                uniq = sorted(np.unique(Y_tr).tolist())
                if len(uniq) >= 2:
                    rng_c = np.random.default_rng(42)
                    sel_idx = []
                    for c in uniq:
                        pool = np.where(Y_tr == c)[0]
                        sel_idx.append(rng_c.choice(pool, size=min(16, len(pool)), replace=False))
                    sel = np.concatenate(sel_idx)
                    clf = RidgeClassifier(alpha=1.0).fit(X_tr[sel], Y_tr[sel])
                    clf_info = {
                        "fitted": True,
                        "clf": clf,
                        "classes": GAME_CLASSES[game],
                        "acc_test": float(clf.score(X_te, Y_te)) if len(X_te) else 0.0,
                    }
            with open(CKPT_DIR / f"{game}_{mode.replace('+', '_')}_clf16.pkl", "wb") as f:
                pickle.dump(clf_info, f)

    return {
        "mode": mode,
        "seed": seed,
        "elapsed_sec": elapsed,
        "steps_to_50": steps_to_50,
        "curve": curve,
        "det": det,
        "rep": rep,
        "extras": extras,
    }


# ==============================================================================
# SlotAttentionMOC Training & Evaluation
# ==============================================================================

def train_and_eval_slat(
    ds: Dict,
    mode: str,
    seed: int,
    steps: int = 350,
    B: int = 4,
    lr: float = 1.5e-3,
) -> Dict:
    game = ds["game"]
    T = ds["train_rgb"].shape[1]
    model = SlotAttentionMOC(num_slots=8, slot_dim=32, iters=3, img_size=64)

    key = jax.random.PRNGKey(seed * 131 + ALL_GAMES.index(game) * 19 + 7)
    key, ik, rk = jax.random.split(key, 3)
    params = model.init(ik, jnp.zeros((B * T, 64, 64, 3)), rk, train=True)
    sched = optax.cosine_decay_schedule(lr, steps, alpha=0.1)
    opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(sched))
    opt_state = opt.init(params)
    use_moc = mode == "slat+moc"

    @jax.jit
    def train_step(params, opt_state, x, mot, smasks, rng, w_oc):
        def loss_fn(p):
            out = model.apply(p, x, rng, train=True)
            loss = out["recon_loss"]
            if use_moc:
                l_m, l_oc = compute_slat_moc_loss(out, mot, smasks, B=B, T=T, use_oc=True)
                loss = loss + l_m + w_oc * l_oc
            return loss

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def eval_batch(params, x):
        return model.apply(params, x, jax.random.PRNGKey(0), train=False)

    rng_np = np.random.default_rng(seed * 2003 + ALL_GAMES.index(game))
    n_tr = ds["train_rgb"].shape[0]
    t0 = time.time()
    for s in range(1, steps + 1):
        idx = rng_np.integers(0, n_tr, size=B)
        x = jnp.asarray(ds["train_rgb"][idx].reshape(B * T, 64, 64, 3))
        mot = jnp.asarray(ds["train_motion"][idx].reshape(B * T, 64, 64, 1))
        sm = jnp.asarray(ds["train_slot_masks"][idx].reshape(B * T, 7, 64, 64))
        key, sk = jax.random.split(key)
        frac = s / steps
        w_oc = float(6.0 * min(1.0, max(0.0, (frac - 0.30) / 0.25)))
        params, opt_state, loss = train_step(params, opt_state, x, mot, sm, sk, w_oc)
    loss.block_until_ready()
    elapsed = round(time.time() - t0, 1)

    def infer(arr: np.ndarray):
        ms, sl, ct, pk = [], [], [], []
        for i in range(0, len(arr), 64):
            o = eval_batch(params, jnp.asarray(arr[i : i + 64]))
            ms.append(np.asarray(o["slot_masks"]))
            sl.append(np.asarray(o["slots"]))
            ct.append(np.asarray(o["slot_centroids"]))
            pk.append(np.asarray(o["slot_peak"]))
        return np.concatenate(ms, 0), np.concatenate(sl, 0), np.concatenate(ct, 0), np.concatenate(pk, 0)

    def match_slots(sl, ct, pk, gbs, gls):
        X, Y = [], []
        for b in range(len(gbs)):
            gb, gl = gbs[b], gls[b]
            if len(gb) == 0:
                continue
            fg_m = pk[b, 1:] > 0.20
            if not np.any(fg_m):
                continue
            c = (ct[b, 1:][fg_m] + 1.0) * 0.5
            s_vec = sl[b, 1:][fg_m]
            pb = np.stack([c[:, 1] - 0.04, c[:, 1] + 0.04, c[:, 0] - 0.04, c[:, 0] + 0.04], axis=-1)
            al = compute_misalignment(pb, gb)
            bi = np.argmax(al, axis=1)
            bv = al[np.arange(len(pb)), bi]
            for i in range(len(pb)):
                if bv[i] > 0.35:
                    X.append(s_vec[i])
                    Y.append(int(gl[bi[i]]))
        if not X:
            return np.zeros((0, sl.shape[-1]), dtype=np.float32), np.zeros((0,), dtype=np.int32)
        return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.int32)

    te_x = ds["test_rgb"].reshape(-1, 64, 64, 3)
    tr_x = ds["train_rgb"].reshape(-1, 64, 64, 3)[:640]
    ms_te, sl_te, ct_te, pk_te = infer(te_x)
    ms_tr, sl_tr, ct_tr, pk_tr = infer(tr_x)
    fg_ari = evaluate_slot_fg_ari(ms_te, ds["gt_boxes_test"])
    X_tr, Y_tr = match_slots(sl_tr, ct_tr, pk_tr, ds["gt_boxes_train"][:640], ds["gt_labels_train"][:640])
    X_te, Y_te = match_slots(sl_te, ct_te, pk_te, ds["gt_boxes_test"], ds["gt_labels_test"])
    rep = evaluate_representations(X_tr, Y_tr, X_te, Y_te, seed=seed)

    return {
        "mode": mode,
        "seed": seed,
        "elapsed_sec": elapsed,
        "fg_ari": fg_ari,
        "rep": rep,
    }


def agg_space_runs(runs: List[Dict]) -> Dict:
    det_keys = ["f1", "precision", "recall", "count_acc", "avg_ap"]
    rep_keys = ["ami", "ari", "fsa_1", "fsa_4", "fsa_16", "fsa_64", "cluster_acc"]
    out = {"n_seeds": len(runs), "det": {}, "rep": {}, "seeds": []}
    for k in det_keys:
        vals = [r["det"][k] for r in runs]
        out["det"][k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}
    for k in rep_keys:
        vals = [r["rep"][k] for r in runs]
        out["rep"][k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}
    s50_valid = [r["steps_to_50"] for r in runs if r["steps_to_50"] is not None]
    out["steps_to_50"] = round(float(np.mean(s50_valid)), 1) if s50_valid else None
    out["s50_reached"] = f"{len(s50_valid)}/{len(runs)}"
    # Average convergence curve across seeds
    if runs and runs[0]["curve"]:
        avg_curve = []
        for idx, pt in enumerate(runs[0]["curve"]):
            f1s = [r["curve"][idx]["f1"] for r in runs]
            avg_curve.append({"step": pt["step"], "f1": round(float(np.mean(f1s)), 2), "std": round(float(np.std(f1s)), 2)})
        out["curve"] = avg_curve
    out["seeds"] = [
        {"seed": r["seed"], "f1": r["det"]["f1"], "ami": r["rep"]["ami"], "fsa_1": r["rep"]["fsa_1"], "fsa_16": r["rep"]["fsa_16"], "steps_to_50": r["steps_to_50"]}
        for r in runs
    ]
    return out


def agg_slat_runs(runs: List[Dict]) -> Dict:
    rep_keys = ["ami", "fsa_1", "fsa_4", "fsa_16", "fsa_64", "cluster_acc"]
    fgs = [r["fg_ari"] for r in runs]
    out = {
        "n_seeds": len(runs),
        "fg_ari": {"mean": round(float(np.mean(fgs)), 2), "std": round(float(np.std(fgs)), 2)},
        "rep": {},
    }
    for k in rep_keys:
        vals = [r["rep"][k] for r in runs]
        out["rep"][k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}
    return out


def run_game(game: str, space_seeds: List[int], slat_seeds: List[int], space_steps: int, slat_steps: int, patch_mode: str | None = None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n==================== {game.upper()} ({GAME_DISPLAY_NAMES[game]}) ====================", flush=True)
    ds = generate_game_dataset(game, n_train_stacks=256, n_test_stacks=64, T=4, img_size=64, G=16, seed=0)
    of_det = evaluate_detection(ds["of_boxes_test"], ds["gt_boxes_test"])
    print(f"  [Dataset] gen={ds['gen_sec']}s | OF Teacher: F1={of_det['f1']:.1f} P={of_det['precision']:.1f} R={of_det['recall']:.1f} Cnt={of_det['count_acc']:.1f}", flush=True)

    if patch_mode and (RESULTS_DIR / f"{game}.json").exists():
        game_res = json.loads((RESULTS_DIR / f"{game}.json").read_text())
        visuals = json.loads((RESULTS_DIR / f"{game}_visuals.json").read_text())
        req_modes = [m.strip() for m in patch_mode.split(",") if m.strip()]
        space_modes = [m for m in req_modes if m in ("space", "space+m", "space+moc")]
        slat_modes = [m for m in req_modes if m in ("slat", "slat+moc")]
    else:
        # Save crisp sample RGB frames for visual web inspection
        sample_meta = []
        for si, raw_im in enumerate(ds["raw_sample_frames"]):
            fname = f"{game}_f{si}.png"
            Image.fromarray(raw_im).save(FRAMES_DIR / fname)
            sample_meta.append({
                "frame": fname,
                "h": int(raw_im.shape[0]),
                "w": int(raw_im.shape[1]),
                "gt_boxes": [[round(float(v), 4) for v in row] for row in ds["raw_sample_gt"][si]],
                "gt_labels": [int(v) for v in ds["raw_sample_labels"][si]],
            })

        game_res = {
            "game": game,
            "display_name": GAME_DISPLAY_NAMES[game],
            "classes": GAME_CLASSES[game],
            "is_equivalent": game == "phoenix",
            "equivalent_for": "Carnival" if game == "phoenix" else None,
            "of_teacher": of_det,
            "space_models": {},
            "slat_models": {},
        }
        visuals = {
            "game": game,
            "display_name": GAME_DISPLAY_NAMES[game],
            "classes": GAME_CLASSES[game],
            "samples": sample_meta,
            "pred_boxes": {},
            "pca": {},
        }
        space_modes = ["space", "space+m", "space+moc"]
        slat_modes = ["slat", "slat+moc"]

    for mode in space_modes:
        runs = []
        for sd in space_seeds:
            r = train_and_eval_space(ds, mode=mode, seed=sd, steps=space_steps)
            runs.append(r)
            d, rp = r["det"], r["rep"]
            print(
                f"  [{mode:9s} s{sd}] {r['elapsed_sec']:5.1f}s | F1={d['f1']:5.1f} Cnt={d['count_acc']:5.1f} AP={d['avg_ap']:4.1f} s50={str(r['steps_to_50']):>4s} | "
                f"AMI={rp['ami']:5.1f} 1s={rp['fsa_1']:5.1f} 4s={rp['fsa_4']:5.1f} 16s={rp['fsa_16']:5.1f} 64s={rp['fsa_64']:5.1f} Cl={rp['cluster_acc']:5.1f}",
                flush=True,
            )
            if sd == 0 and r["extras"]:
                visuals["pred_boxes"][mode] = r["extras"].get("sample_boxes", [])
                if "pca_points" in r["extras"]:
                    visuals["pca"][mode] = r["extras"]["pca_points"]
        game_res["space_models"][mode] = agg_space_runs(runs)

    for mode in slat_modes:
        runs = []
        for sd in slat_seeds:
            r = train_and_eval_slat(ds, mode=mode, seed=sd, steps=slat_steps)
            runs.append(r)
            rp = r["rep"]
            print(
                f"  [{mode:9s} s{sd}] {r['elapsed_sec']:5.1f}s | FG-ARI={r['fg_ari']:5.1f} | "
                f"AMI={rp['ami']:5.1f} 1s={rp['fsa_1']:5.1f} 16s={rp['fsa_16']:5.1f} Cl={rp['cluster_acc']:5.1f}",
                flush=True,
            )
        game_res["slat_models"][mode] = agg_slat_runs(runs)

    (RESULTS_DIR / f"{game}.json").write_text(json.dumps(game_res, indent=2))
    (RESULTS_DIR / f"{game}_visuals.json").write_text(json.dumps(visuals))
    print(f"  -> Saved results/{game}.json & results/{game}_visuals.json", flush=True)


def _compute_scope_summary(gs: List[Dict]) -> Dict:
    if not gs:
        return {}
    out: Dict = {"n_games": len(gs), "of_f1": round(float(np.mean([x["of_teacher"]["f1"] for x in gs])), 2)}
    for m in ["space", "space+m", "space+moc"]:
        out[m] = {
            "f1": round(float(np.mean([x["space_models"][m]["det"]["f1"]["mean"] for x in gs])), 2),
            "count_acc": round(float(np.mean([x["space_models"][m]["det"]["count_acc"]["mean"] for x in gs])), 2),
            "avg_ap": round(float(np.mean([x["space_models"][m]["det"]["avg_ap"]["mean"] for x in gs])), 2),
            "ami": round(float(np.mean([x["space_models"][m]["rep"]["ami"]["mean"] for x in gs])), 2),
            "fsa_1": round(float(np.mean([x["space_models"][m]["rep"]["fsa_1"]["mean"] for x in gs])), 2),
            "fsa_4": round(float(np.mean([x["space_models"][m]["rep"]["fsa_4"]["mean"] for x in gs])), 2),
            "fsa_16": round(float(np.mean([x["space_models"][m]["rep"]["fsa_16"]["mean"] for x in gs])), 2),
            "fsa_64": round(float(np.mean([x["space_models"][m]["rep"]["fsa_64"]["mean"] for x in gs])), 2),
            "cluster_acc": round(float(np.mean([x["space_models"][m]["rep"]["cluster_acc"]["mean"] for x in gs])), 2),
        }
    for m in ["slat", "slat+moc"]:
        out[m] = {
            "fg_ari": round(float(np.mean([x["slat_models"][m]["fg_ari"]["mean"] for x in gs])), 2),
            "ami": round(float(np.mean([x["slat_models"][m]["rep"]["ami"]["mean"] for x in gs])), 2),
            "fsa_1": round(float(np.mean([x["slat_models"][m]["rep"]["fsa_1"]["mean"] for x in gs])), 2),
            "fsa_16": round(float(np.mean([x["slat_models"][m]["rep"]["fsa_16"]["mean"] for x in gs])), 2),
        }
    return out


def merge_results():
    merged = {"games": {}, "summary": {}, "summary_jax15": {}, "summary_moc8": {}}
    visuals = {"games": {}}
    # Preserve existing downstream_rl if already present
    existing_rl = None
    main_p = RESULTS_DIR / "moc_jax_results.json"
    if main_p.exists():
        existing_rl = json.loads(main_p.read_text()).get("downstream_rl")

    for g in ALL_GAMES:
        p = RESULTS_DIR / f"{g}.json"
        if p.exists():
            d = json.loads(p.read_text())
            d["in_jax15"] = g in JAX15_GAMES
            d["in_moc8"] = g in MOC_GAMES
            merged["games"][g] = d
        vp = RESULTS_DIR / f"{g}_visuals.json"
        if vp.exists():
            visuals["games"][g] = json.loads(vp.read_text())

    merged["summary"] = _compute_scope_summary(list(merged["games"].values()))
    merged["summary_jax15"] = _compute_scope_summary([merged["games"][g] for g in JAX15_GAMES if g in merged["games"]])
    merged["summary_moc8"] = _compute_scope_summary([merged["games"][g] for g in MOC_GAMES if g in merged["games"]])
    if existing_rl:
        merged["downstream_rl"] = existing_rl

    main_p.write_text(json.dumps(merged, indent=2))
    (RESULTS_DIR / "moc_jax_visuals.json").write_text(json.dumps(visuals))
    print(f"\nMerged {len(merged['games'])} games into {main_p}")
    print("JAXAtari-15 summary:", json.dumps(merged["summary_jax15"], indent=2))
    print("All-19 summary:", json.dumps(merged["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", nargs="+", default=MOC_GAMES)
    parser.add_argument("--space-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--slat-seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--space-steps", type=int, default=450)
    parser.add_argument("--slat-steps", type=int, default=350)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--patch-mode", type=str, default=None)
    parser.add_argument("--save-ckpt-only", action="store_true")
    args = parser.parse_args()

    if args.merge:
        merge_results()
        return

    if args.save_ckpt_only:
        for g in args.games:
            ds = generate_game_dataset(g, n_train_stacks=256, n_test_stacks=64, T=4, img_size=64, G=16, seed=0)
            for mode in ["space", "space+m", "space+moc"]:
                r = train_and_eval_space(ds, mode=mode, seed=0, steps=args.space_steps)
                d, rp = r["det"], r["rep"]
                print(f"[ckpt {g:13s} {mode:9s}] F1={d['f1']:5.1f} AMI={rp['ami']:5.1f} 16s={rp['fsa_16']:5.1f} ({r['elapsed_sec']}s)", flush=True)
        return

    for g in args.games:
        run_game(g, args.space_seeds, args.slat_seeds, args.space_steps, args.slat_steps, patch_mode=args.patch_mode)


if __name__ == "__main__":
    main()
