"""Export pure-JAX MOC results & frames into k4ntz.github.io/components/charts/mocJaxData.js."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np

from dataset import ALL_GAMES, JAX15_GAMES, MOC_GAMES

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SITE_DIR = Path("/Users/kantoz/Documents/k4ntz.github.io")
OUT_JS = SITE_DIR / "components" / "charts" / "mocJaxData.js"
OUT_FRAMES = SITE_DIR / "public" / "images" / "moc_jax"
HUMAN_SCORES_PATH = SITE_DIR / "content" / "data" / "atari_human_scores.json"

SHORT_NAMES = {
    "airraid": "Air Raid",
    "asteroids": "Asteroids",
    "beamrider": "Beamrider",
    "boxing": "Boxing",
    "breakout": "Breakout",
    "enduro": "Enduro",
    "freeway": "Freeway",
    "frostbite": "Frostbite",
    "gravitar": "Gravitar",
    "kangaroo": "Kangaroo",
    "montezumarevenge": "Montezuma",
    "mspacman": "Ms. Pac.",
    "phoenix": "Phoenix*",
    "pong": "Pong",
    "riverraid": "Riverraid",
    "seaquest": "Seaquest",
    "skiing": "Skiing",
    "spaceinvaders": "Sp. Inv.",
    "tennis": "Tennis",
}

HUMAN_KEY_MAP = {
    "airraid": None,
    "asteroids": "asteroids",
    "beamrider": "beam_rider",
    "boxing": "boxing",
    "breakout": "breakout",
    "enduro": "enduro",
    "freeway": "freeway",
    "frostbite": "frostbite",
    "gravitar": "gravitar",
    "kangaroo": "kangaroo",
    "montezumarevenge": "montezuma_revenge",
    "mspacman": "ms_pacman",
    "phoenix": "phoenix",
    "pong": "pong",
    "riverraid": "riverraid",
    "seaquest": "seaquest",
    "skiing": "skiing",
    "spaceinvaders": "space_invaders",
    "tennis": "tennis",
}


def compute_fsa_avg(games_list: List[Dict]) -> Dict[str, List[float]]:
    if not games_list:
        return {}
    out = {}
    for key, idx in [("space", 0), ("spaceWoOc", 1), ("spaceMoc", 2)]:
        out[key] = [
            round(float(np.mean([g["fsa1"][idx] for g in games_list])), 2),
            round(float(np.mean([g["fsa4"][idx] for g in games_list])), 2),
            round(float(np.mean([g["fsa16"][idx] for g in games_list])), 2),
            round(float(np.mean([g["fsa64"][idx] for g in games_list])), 2),
        ]
    out["slat"] = [
        round(float(np.mean([g["slatFsa"][i] for g in games_list])), 2) for i in range(4)
    ]
    out["slatMoc"] = [
        round(float(np.mean([g["slatMocFsa"][i] for g in games_list])), 2) for i in range(4)
    ]
    return out


def fmt_seed_val(mean_v: float, std_v: float) -> str:
    if abs(mean_v) >= 100 or abs(std_v) >= 100:
        return f"{round(mean_v):,} ± {round(std_v):,}"
    sign = "+" if mean_v > 0 else ""
    return f"{sign}{mean_v:.1f} ± {std_v:.1f}"


def build_rl_entry(gid: str, raw_rl: Dict, display_name: str, human_val: float | None) -> Dict:
    # Episodes are stored flat across 3 seeds × 5 episodes = 15 values
    n_eps_total = len(raw_rl["info_star"]["episodes"])
    n_seeds = 3 if n_eps_total >= 15 else max(1, n_eps_total // 5)
    ep_per_seed = n_eps_total // n_seeds

    key_map = [
        ("random", "random"),
        ("space", "space"),
        ("woOc", "space+m"),
        ("moc", "space+moc"),
        ("info", "info_star"),
    ]

    avg_row: Dict[str, float] = {}
    best_row: Dict[str, float] = {}
    seed_rows: List[Dict] = [{"seed": s} for s in range(n_seeds)]

    for js_k, src_k in key_map:
        d = raw_rl[src_k]
        eps = d["episodes"]
        avg_row[js_k] = round(float(d["mean"]), 2)
        avg_row[js_k + "S"] = round(float(d["std"]), 2)

        seed_means = []
        seed_stds = []
        for s in range(n_seeds):
            chunk = eps[s * ep_per_seed : (s + 1) * ep_per_seed]
            sm = float(np.mean(chunk))
            ss = float(np.std(chunk))
            seed_means.append(sm)
            seed_stds.append(ss)
            seed_rows[s][js_k] = fmt_seed_val(sm, ss)

        best_idx = int(np.argmax(seed_means))
        best_row[js_k] = round(seed_means[best_idx], 2)
        best_row[js_k + "S"] = round(seed_stds[best_idx], 2)

    return {
        "name": display_name,
        "inJax15": gid in JAX15_GAMES,
        "inMoc8": gid in MOC_GAMES,
        "human": human_val,
        "avg": avg_row,
        "best": best_row,
        "seeds": seed_rows,
    }


def main():
    res = json.loads((RESULTS_DIR / "moc_jax_results.json").read_text())
    vis_all = json.loads((RESULTS_DIR / "moc_jax_visuals.json").read_text())
    rl_path = RESULTS_DIR / "moc_jax_rl.json"
    rl_raw = json.loads(rl_path.read_text()) if rl_path.exists() else res.get("downstream_rl", {})
    human_db = json.loads(HUMAN_SCORES_PATH.read_text())["games"]

    # Copy all frames cleanly
    OUT_FRAMES.mkdir(parents=True, exist_ok=True)
    for png in (RESULTS_DIR / "frames").glob("*.png"):
        shutil.copy2(png, OUT_FRAMES / png.name)

    games_out: List[Dict] = []
    for gid in ALL_GAMES:
        if gid not in res["games"]:
            continue
        g = res["games"][gid]
        sp = g["space_models"]["space"]
        wo = g["space_models"]["space+m"]
        mc = g["space_models"]["space+moc"]
        sl = g["slat_models"]["slat"]
        sm = g["slat_models"]["slat+moc"]

        games_out.append({
            "id": gid,
            "name": g["display_name"],
            "short": SHORT_NAMES[gid],
            "inJax15": gid in JAX15_GAMES,
            "inMoc8": gid in MOC_GAMES,
            "isEquivalent": bool(g.get("is_equivalent", False)),
            "equivalentFor": g.get("equivalent_for"),
            "classes": g["classes"],
            "ofF1": g["of_teacher"]["f1"],
            "spF1": sp["det"]["f1"]["mean"],
            "spF1s": sp["det"]["f1"]["std"],
            "woF1": wo["det"]["f1"]["mean"],
            "woF1s": wo["det"]["f1"]["std"],
            "mocF1": mc["det"]["f1"]["mean"],
            "mocF1s": mc["det"]["f1"]["std"],
            "spAcc": sp["det"]["count_acc"]["mean"],
            "woAcc": wo["det"]["count_acc"]["mean"],
            "mocAcc": mc["det"]["count_acc"]["mean"],
            "spAp": sp["det"]["avg_ap"]["mean"],
            "woAp": wo["det"]["avg_ap"]["mean"],
            "mocAp": mc["det"]["avg_ap"]["mean"],
            "slatAri": sl["fg_ari"]["mean"],
            "slatMocAri": sm["fg_ari"]["mean"],
            "spSteps": sp["steps_to_50"],
            "woSteps": wo["steps_to_50"],
            "mocSteps": mc["steps_to_50"],
            "spCurve": sp.get("curve", []),
            "woCurve": wo.get("curve", []),
            "mocCurve": mc.get("curve", []),
            "spAmi": sp["rep"]["ami"]["mean"],
            "woAmi": wo["rep"]["ami"]["mean"],
            "mocAmi": mc["rep"]["ami"]["mean"],
            "slatAmi": sl["rep"]["ami"]["mean"],
            "slatMocAmi": sm["rep"]["ami"]["mean"],
            "fsa1": [sp["rep"]["fsa_1"]["mean"], wo["rep"]["fsa_1"]["mean"], mc["rep"]["fsa_1"]["mean"]],
            "fsa4": [sp["rep"]["fsa_4"]["mean"], wo["rep"]["fsa_4"]["mean"], mc["rep"]["fsa_4"]["mean"]],
            "fsa16": [sp["rep"]["fsa_16"]["mean"], wo["rep"]["fsa_16"]["mean"], mc["rep"]["fsa_16"]["mean"]],
            "fsa64": [sp["rep"]["fsa_64"]["mean"], wo["rep"]["fsa_64"]["mean"], mc["rep"]["fsa_64"]["mean"]],
            "cluster": [sp["rep"]["cluster_acc"]["mean"], wo["rep"]["cluster_acc"]["mean"], mc["rep"]["cluster_acc"]["mean"]],
            "slatFsa": [sl["rep"]["fsa_1"]["mean"], sl["rep"]["fsa_4"]["mean"], sl["rep"]["fsa_16"]["mean"], sl["rep"]["fsa_64"]["mean"]],
            "slatMocFsa": [sm["rep"]["fsa_1"]["mean"], sm["rep"]["fsa_4"]["mean"], sm["rep"]["fsa_16"]["mean"], sm["rep"]["fsa_64"]["mean"]],
        })

    games_jax15 = [g for g in games_out if g["inJax15"]]
    games_moc8 = [g for g in games_out if g["inMoc8"]]

    fsa_all = compute_fsa_avg(games_out)
    fsa_jax15 = compute_fsa_avg(games_jax15)
    fsa_moc8 = compute_fsa_avg(games_moc8)

    # Compact visuals: 2 sample frames + up to 110 PCA points per mode
    visuals_out: Dict[str, Dict] = {}
    for gid in ALL_GAMES:
        if gid not in vis_all["games"]:
            continue
        v = vis_all["games"][gid]
        pca_compact = {}
        for mk, pts in v.get("pca", {}).items():
            pca_compact[mk] = pts[:110]
        pred_compact = {}
        for mk, box_list in v.get("pred_boxes", {}).items():
            pred_compact[mk] = box_list[:2]
        visuals_out[gid] = {
            "name": v["display_name"],
            "classes": v["classes"],
            "samples": v["samples"][:2],
            "predBoxes": pred_compact,
            "pca": pca_compact,
        }

    # Downstream RL summary (sorted alphabetically by game id)
    rl_order = sorted([gid for gid in rl_raw.keys() if gid in ALL_GAMES])
    rl_summary: Dict[str, Dict] = {}
    for gid in rl_order:
        hkey = HUMAN_KEY_MAP.get(gid)
        human_val = human_db[hkey]["human"] if (hkey and hkey in human_db) else None
        disp = SHORT_NAMES[gid] if gid == "phoenix" else res["games"][gid]["display_name"]
        if gid == "montezumarevenge":
            disp = "Montezuma’s Revenge"
        rl_summary[gid] = build_rl_entry(gid, rl_raw[gid], disp, human_val)

    header = (
        "/* Auto-generated from /Users/kantoz/Research/JAXAtari/scripts/moc_jax/results/\n"
        f" * Pure-JAX / Flax MOC reproduction across {len(games_out)} JAXAtari environments\n"
        f" * ({len(games_jax15)}/15 JAXAtari-15 + {len(games_moc8)}/8 Original MOC; {len(rl_order)}-game downstream RL).\n"
        " */\n\n"
    )
    js = (
        header
        + f"export const JAX_MOC_SUMMARY_ALL = {json.dumps(res['summary'], indent=2)};\n\n"
        + f"export const JAX_MOC_SUMMARY_JAX15 = {json.dumps(res['summary_jax15'], indent=2)};\n\n"
        + f"export const JAX_MOC_SUMMARY_MOC8 = {json.dumps(res['summary_moc8'], indent=2)};\n\n"
        + "export const JAX_MOC_SUMMARY = JAX_MOC_SUMMARY_JAX15;\n\n"
        + f"export const JAX_MOC_GAMES = {json.dumps(games_out, indent=2)};\n\n"
        + f"export const JAX_FSA_AVG_ALL = {json.dumps(fsa_all, indent=2)};\n\n"
        + f"export const JAX_FSA_AVG_JAX15 = {json.dumps(fsa_jax15, indent=2)};\n\n"
        + f"export const JAX_FSA_AVG_MOC8 = {json.dumps(fsa_moc8, indent=2)};\n\n"
        + "export const JAX_FSA_AVG = JAX_FSA_AVG_JAX15;\n\n"
        + f"export const JAX_RL_ORDER = {json.dumps(rl_order)};\n\n"
        + f"export const JAX_RL_SUMMARY = {json.dumps(rl_summary, indent=2)};\n\n"
        + f"export const JAX_MOC_VISUALS = {json.dumps(visuals_out)};\n"
    )
    OUT_JS.write_text(js)
    print(f"Exported {len(games_out)} games ({len(games_jax15)} JAXAtari-15, {len(games_moc8)} MOC-8), {len(rl_order)} RL games -> {OUT_JS} ({len(js)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
