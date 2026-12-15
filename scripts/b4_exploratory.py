"""Benchmark step 4 -- EXPLORATORY (not pre-registered; added after the pre-registered results were seen).

Question: per held-out scenario, does the sign of the band-share difference between C-milp and D predict the sign of
their P_1024 difference?

    band share  = overlap0 / m_e05 (the ground state's share of the initial 5% band; plain ratio, k = 1),
                  of the initial state at eps = 0.1 (deterministic for C-milp and D, so one value per scenario)
    dBS         = log10 band share(C-milp) - log10 band share(D)
    dP          = mean over seeds of P_1024(C-milp) - that of D, p = 1, eps = 0.1

Reported per data set: agreement count (sign dBS == sign dP; scenarios with dP == 0 or dBS == 0 counted as
ties, not agreements), the same restricted to scenarios with |dP| >= 0.01 (many differences are numerically
tiny because both arms are near P = 1 or P = 0), and Spearman rank correlation of dBS and dP.

    Benchmark: results/benchmark10/{runs.jsonl, features.json}, the 22 held-out scenarios
    Haryana L2: results/{s8_runs.jsonl, s8_mass_features.json}, the 30 held-out scenarios of the main table

Writes results/benchmark10/exploratory.json and exploratory.txt. Changes no pre-registered test or verdict.

    python scripts/b4_exploratory.py
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "benchmark10"
EPS, P = 0.1, 1
ARMS = ("C-milp", "D")
MATERIAL = 0.01


def load(runs_path, feat_path):
    recs = [json.loads(l) for l in Path(runs_path).read_text().splitlines() if l.strip()]
    feats = {tuple(json.loads(k)): v for k, v in json.loads(Path(feat_path).read_text()).items()}
    return recs, feats


def compare(recs, feats):
    sel = [r for r in recs if r["arm"] in ARMS and r["eps"] == EPS and r["p"] == P]
    scen = sorted({r["scenario"] for r in sel})
    rows = []
    for s in scen:
        pm, bs = {}, {}
        for a in ARMS:
            pm[a] = float(np.mean([r["p_ground_K1024"] for r in sel if r["arm"] == a and r["scenario"] == s]))
            f = feats[(a, EPS, s, -1)]
            bs[a] = np.log10(f["overlap0"] / f["m_e05"]) if f["overlap0"] > 0 else -np.inf
        rows.append({"scenario": s, "dBS": float(bs["C-milp"] - bs["D"]), "dP": pm["C-milp"] - pm["D"]})
    d_bs = np.array([r["dBS"] for r in rows])
    d_p = np.array([r["dP"] for r in rows])
    tol = 1e-9
    ties = int(np.sum((np.abs(d_p) < tol) | (np.abs(d_bs) < tol)))
    agree = int(np.sum((np.abs(d_p) >= tol) & (np.abs(d_bs) >= tol) & (np.sign(d_p) == np.sign(d_bs))))
    big = np.abs(d_p) >= MATERIAL
    agree_big = int(np.sum(big & (np.sign(d_p) == np.sign(d_bs))))
    finite = np.isfinite(d_bs)
    rho, pv = stats.spearmanr(d_bs[finite], d_p[finite])
    return {"n": len(rows), "agree": agree, "ties": ties, "disagree": len(rows) - agree - ties,
            "n_material": int(big.sum()), "agree_material": agree_big,
            "spearman": float(rho), "spearman_p": float(pv), "n_finite": int(finite.sum()), "rows": rows}


def main():
    bench = compare(*load(OUT / "runs.jsonl", OUT / "features.json"))
    har = compare(*load(RES / "s8_runs.jsonl", RES / "s8_mass_features.json"))
    res = {"label": "EXPLORATORY (not pre-registered)", "material": MATERIAL, "definition": __doc__.split("Reported")[0].strip(),
           "benchmark": bench, "haryana_L2": har}
    (OUT / "exploratory.json").write_text(json.dumps(res, indent=1))
    lines = ["EXPLORATORY (not pre-registered): does sign(band share C-milp - D) predict sign(P_1024 C-milp - D)?",
             f"(p = {P}, eps = {EPS}, band share = overlap0 / m_e05)"]
    for name, r in (("benchmark (Kazarlis 10-unit)", bench), ("Haryana L2", har)):
        lines.append(f"  {name}: {r['n']} held-out scenarios; sign agrees {r['agree']}, disagrees {r['disagree']}, "
                     f"ties {r['ties']}; with |dP| >= {MATERIAL}: {r['agree_material']} of {r['n_material']}; Spearman(dBS, dP) = {r['spearman']:+.3f} (p = {r['spearman_p']:.3g}, "
                     f"n = {r['n_finite']})")
    (OUT / "exploratory.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
