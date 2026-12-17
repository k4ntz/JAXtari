"""Exact ECML/PKDD 2023 MOC Evaluation Metrics.

Direct NumPy / scikit-learn port of k4ntz/MOC:
  - src/eval/ap.py              (Center Divergence Precision/Recall/F1, Count Acc, 11-pt Average AP)
  - src/eval/classify_z_what.py (K-Means AMI, 1/4/16/64-shot RidgeClassifier, Cluster-NN Acc)
  - Slot Attention Foreground ARI
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from sklearn import metrics as sk_metrics
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors


def compute_diagonal(bbs: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(1e-8, (bbs[:, 1] - bbs[:, 0]) ** 2 + (bbs[:, 3] - bbs[:, 2]) ** 2))


def compute_misalignment(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Exact Center Divergence alignment score from k4ntz/MOC src/eval/ap.py.

    Returns (M, N) array of max(0, 1 - center_dist / diag_gt).
    Threshold > 0.5 <=> center distance < 0.5 * GT diagonal.
    """
    diag_gt = compute_diagonal(gt)[None, :]  # (1, N)
    c_pred = np.stack([(pred[:, 0] + pred[:, 1]) * 0.5, (pred[:, 2] + pred[:, 3]) * 0.5], axis=1)[:, None, :]  # (M, 1, 2)
    c_gt = np.stack([(gt[:, 0] + gt[:, 1]) * 0.5, (gt[:, 2] + gt[:, 3]) * 0.5], axis=1)[None, :, :]  # (1, N, 2)
    dist = np.sqrt(np.sum((c_pred - c_gt) ** 2, axis=-1))  # (M, N)
    return np.maximum(0.0, 1.0 - dist / np.maximum(diag_gt, 1e-6))


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Standard IoU between pred (M, 4) and gt (N, 4) in [y0, y1, x0, x1]."""
    area_p = np.maximum(0.0, pred[:, 1] - pred[:, 0]) * np.maximum(0.0, pred[:, 3] - pred[:, 2])
    area_g = np.maximum(0.0, gt[:, 1] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 2])
    top = np.maximum(pred[:, None, 0], gt[None, :, 0])
    bot = np.minimum(pred[:, None, 1], gt[None, :, 1])
    left = np.maximum(pred[:, None, 2], gt[None, :, 2])
    right = np.minimum(pred[:, None, 3], gt[None, :, 3])
    inter = np.maximum(0.0, bot - top) * np.maximum(0.0, right - left)
    union = area_p[:, None] + area_g[None, :] - inter
    return inter / np.maximum(union, 1e-8)


def compute_iou_star(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """GT-coverage IoU* from k4ntz/MOC src/dataset/labels.py (inter / area_gt)."""
    area_g = np.maximum(1e-8, (gt[:, 1] - gt[:, 0]) * (gt[:, 3] - gt[:, 2]))
    top = np.maximum(pred[:, None, 0], gt[None, :, 0])
    bot = np.minimum(pred[:, None, 1], gt[None, :, 1])
    left = np.maximum(pred[:, None, 2], gt[None, :, 2])
    right = np.minimum(pred[:, None, 3], gt[None, :, 3])
    inter = np.maximum(0.0, bot - top) * np.maximum(0.0, right - left)
    return inter / area_g[None, :]


def z_where_to_boxes(
    z_where: np.ndarray,
    z_pres_prob: np.ndarray,
    threshold: float = 0.5,
) -> List[np.ndarray]:
    """Convert SPACE latents (B, N, 4) [w, h, tx, ty] & z_pres_prob (B, N, 1) -> list of (M, 5) [y0, y1, x0, x1, conf]."""
    B = z_where.shape[0]
    zp = z_pres_prob.reshape(B, -1)
    boxes_list = []
    for b in range(B):
        mask = zp[b] > threshold
        if not np.any(mask):
            boxes_list.append(np.zeros((0, 5), dtype=np.float32))
            continue
        zw = z_where[b, mask]
        conf = zp[b, mask]
        w = zw[:, 0]
        h = zw[:, 1]
        cx = (zw[:, 2] + 1.0) * 0.5
        cy = (zw[:, 3] + 1.0) * 0.5
        y0 = np.clip(cy - h * 0.5, 0.0, 1.0)
        y1 = np.clip(cy + h * 0.5, 0.0, 1.0)
        x0 = np.clip(cx - w * 0.5, 0.0, 1.0)
        x1 = np.clip(cx + w * 0.5, 0.0, 1.0)
        boxes_list.append(np.stack([y0, y1, x0, x1, conf], axis=-1).astype(np.float32))
    return boxes_list


def evaluate_detection(
    pred_boxes: List[np.ndarray],
    gt_boxes: List[np.ndarray],
    cd_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute exact Center-Divergence Precision, Recall, F1, Count Accuracy, and Average AP."""
    count_gt = 0
    hits = []
    perfect_counts = 0

    for pred, gt in zip(pred_boxes, gt_boxes):
        count_gt += len(gt)
        if len(pred) == len(gt):
            perfect_counts += 1
        if len(pred) == 0:
            continue
        # Sort by descending confidence
        order = np.argsort(-pred[:, 4])
        pred_s = pred[order]
        if len(gt) == 0:
            hits.extend([(False, float(c)) for c in pred_s[:, 4]])
            continue
        align = compute_misalignment(pred_s[:, :4], gt)
        best_idx = np.argmax(align, axis=1)
        best_val = align[np.arange(len(pred_s)), best_idx]
        used = np.zeros(len(gt), dtype=bool)
        for i in range(len(pred_s)):
            gi = int(best_idx[i])
            if best_val[i] > cd_threshold and not used[gi]:
                hits.append((True, float(pred_s[i, 4])))
                used[gi] = True
            else:
                hits.append((False, float(pred_s[i, 4])))

    if not hits or count_gt == 0:
        prec, rec, f1 = 0.0, 0.0, 0.0
    else:
        hits.sort(key=lambda t: -t[1])
        tp = float(sum(1 for h, _ in hits if h))
        prec = tp / len(hits)
        rec = tp / count_gt
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Average AP across IoU thresholds 0.1..0.9 (matching ap.py)
    iou_thresholds = np.linspace(0.1, 0.9, 9)
    recall_levels = np.linspace(0.0, 1.0, 11)
    aps = []
    for thr in iou_thresholds:
        ap_hits = []
        for pred, gt in zip(pred_boxes, gt_boxes):
            if len(pred) == 0:
                continue
            order = np.argsort(-pred[:, 4])
            pred_s = pred[order]
            if len(gt) == 0:
                ap_hits.extend([(False, float(c)) for c in pred_s[:, 4]])
                continue
            iou_m = compute_iou(pred_s[:, :4], gt)
            best_idx = np.argmax(iou_m, axis=1)
            best_val = iou_m[np.arange(len(pred_s)), best_idx]
            used = np.zeros(len(gt), dtype=bool)
            for i in range(len(pred_s)):
                gi = int(best_idx[i])
                if best_val[i] > thr and not used[gi]:
                    ap_hits.append((True, float(pred_s[i, 4])))
                    used[gi] = True
                else:
                    ap_hits.append((False, float(pred_s[i, 4])))
        if not ap_hits or count_gt == 0:
            aps.append(0.0)
            continue
        ap_hits.sort(key=lambda t: -t[1])
        tp_cum = np.cumsum([1.0 if h else 0.0 for h, _ in ap_hits])
        p_arr = tp_cum / (np.arange(len(ap_hits)) + 1.0)
        r_arr = tp_cum / count_gt
        precs = [float(p_arr[r_arr >= rv].max()) if np.any(r_arr >= rv) else 0.0 for rv in recall_levels]
        aps.append(float(np.mean(precs)))

    return {
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
        "count_acc": round(100.0 * perfect_counts / max(1, len(gt_boxes)), 2),
        "avg_ap": round(float(np.mean(aps)) * 100.0, 2),
    }


def match_embeddings_to_gt(
    pred_boxes: List[np.ndarray],
    z_whats: np.ndarray,
    z_pres_prob: np.ndarray,
    gt_boxes: List[np.ndarray],
    gt_labels: List[np.ndarray],
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Match each active detected object's z_what to its GT object class label.

    Uses Center Divergence > 0.5 (or IoU* > 0.5, matching labels.py) so every
    detected relevant object gets its exact ground-truth semantic class.
    """
    B = z_whats.shape[0]
    zp = z_pres_prob.reshape(B, -1)
    matched_z = []
    matched_y = []

    for b in range(B):
        mask = zp[b] > threshold
        if not np.any(mask) or len(gt_boxes[b]) == 0:
            continue
        pb = pred_boxes[b][:, :4]
        zw = z_whats[b, mask]
        gb = gt_boxes[b]
        gl = gt_labels[b]
        align = compute_misalignment(pb, gb)
        iou_s = compute_iou_star(pb, gb)
        score = np.maximum(align, iou_s)
        best_idx = np.argmax(score, axis=1)
        best_val = score[np.arange(len(pb)), best_idx]
        for i in range(len(pb)):
            if best_val[i] > 0.5:
                matched_z.append(zw[i])
                matched_y.append(int(gl[best_idx[i]]))

    if not matched_z:
        return np.zeros((0, z_whats.shape[-1]), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.asarray(matched_z, dtype=np.float32), np.asarray(matched_y, dtype=np.int32)


def evaluate_representations(
    z_what_train: np.ndarray,
    y_train: np.ndarray,
    z_what_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute K-Means AMI + 1/4/16/64-shot RidgeClassifier + Cluster-NN accuracy.

    Matches k4ntz/MOC src/eval/classify_z_what.py.
    """
    out = {
        "ami": 0.0,
        "ari": 0.0,
        "fsa_1": 0.0,
        "fsa_4": 0.0,
        "fsa_16": 0.0,
        "fsa_64": 0.0,
        "cluster_acc": 0.0,
        "n_matched_test": int(len(y_test)),
    }
    if len(y_test) < 10 or len(y_train) < 10:
        return out

    # Only evaluate classes present in both train and test with >= 2 samples
    c_tr = Counter(y_train.tolist())
    c_te = Counter(y_test.tolist())
    valid_cls = sorted([c for c in c_tr if c_tr[c] >= 2 and c_te.get(c, 0) >= 2])
    if len(valid_cls) < 2:
        return out

    tr_mask = np.isin(y_train, valid_cls)
    te_mask = np.isin(y_test, valid_cls)
    X_tr, Y_tr = z_what_train[tr_mask], y_train[tr_mask]
    X_te, Y_te = z_what_test[te_mask], y_test[te_mask]

    # 1. K-Means AMI & ARI on test embeddings
    km = KMeans(n_clusters=len(valid_cls), n_init=10, random_state=seed)
    pred_clusters = km.fit_predict(X_te)
    out["ami"] = round(float(sk_metrics.adjusted_mutual_info_score(Y_te, pred_clusters)) * 100.0, 2)
    out["ari"] = round(float(sk_metrics.adjusted_rand_score(Y_te, pred_clusters)) * 100.0, 2)

    # 2. Few-shot RidgeClassifier (averaged over 5 random subsamples for low variance!)
    rng = np.random.default_rng(seed)
    by_cls = {c: np.where(Y_tr == c)[0] for c in valid_cls}
    for n_shot in [1, 4, 16, 64]:
        accs = []
        for _rep in range(5):
            sel_idx = []
            for c in valid_cls:
                pool = by_cls[c]
                k = min(n_shot, len(pool))
                sel_idx.append(rng.choice(pool, size=k, replace=False))
            sel = np.concatenate(sel_idx)
            clf = RidgeClassifier(alpha=1.0)
            clf.fit(X_tr[sel], Y_tr[sel])
            accs.append(float(clf.score(X_te, Y_te)))
        out[f"fsa_{n_shot}"] = round(float(np.mean(accs)) * 100.0, 2)

    # 3. Nearest-Cluster Centroid Classifier (matching classify_z_what.py)
    km_tr = KMeans(n_clusters=len(valid_cls), n_init=10, random_state=seed).fit(X_tr)
    cents = km_tr.cluster_centers_
    nn = NearestNeighbors(n_neighbors=min(24, len(X_tr))).fit(X_tr)
    _, nei_idx = nn.kneighbors(cents)
    cent_labels = []
    for nei in nei_idx:
        maj = Counter(Y_tr[nei].tolist()).most_common(1)[0][0]
        cent_labels.append(maj)
    c_clf = KNeighborsClassifier(n_neighbors=1).fit(cents, cent_labels)
    out["cluster_acc"] = round(float(c_clf.score(X_te, Y_te)) * 100.0, 2)

    return out


def evaluate_slot_fg_ari(
    slot_masks: np.ndarray,
    gt_boxes: List[np.ndarray],
    img_size: int = 64,
) -> float:
    """Compute foreground Adjusted Rand Index (FG-ARI) for Slot Attention masks.

    slot_masks: (B, L, H, W) softmax attention masks over L slots.
    gt_boxes:   list of (N_b, 4) normalized [y0, y1, x0, x1] foreground boxes.
    """
    B = slot_masks.shape[0]
    pred_seg = np.argmax(slot_masks, axis=1)  # (B, H, W)
    aris = []
    for b in range(B):
        gb = gt_boxes[b]
        if len(gb) < 2:
            continue
        gt_seg = np.zeros((img_size, img_size), dtype=np.int32)
        for obj_i, (y0, y1, x0, x1) in enumerate(gb, start=1):
            r0 = int(np.clip(np.floor(y0 * img_size), 0, img_size - 1))
            r1 = int(np.clip(np.ceil(y1 * img_size), r0 + 1, img_size))
            c0 = int(np.clip(np.floor(x0 * img_size), 0, img_size - 1))
            c1 = int(np.clip(np.ceil(x1 * img_size), c0 + 1, img_size))
            gt_seg[r0:r1, c0:c1] = obj_i
        fg = gt_seg > 0
        if np.sum(fg) < 4 or len(np.unique(gt_seg[fg])) < 2:
            continue
        aris.append(float(sk_metrics.adjusted_rand_score(gt_seg[fg], pred_seg[b][fg])))
    return round(float(np.mean(aris)) * 100.0, 2) if aris else 0.0
