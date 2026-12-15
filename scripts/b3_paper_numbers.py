"""Benchmark step 3: every number of the paper_long subsection "Standard benchmark", from result files.

Reads (never writes) results/benchmark10/{analysis.json, exploratory.json, operating_point.json, gnn.json, preregistration.json,
runs.jsonl} and writes

    paper_long/numbers_bench.tex          one \\newcommand per number (prefix BK)
    paper_long/numbers_bench_sources.txt  every macro, its value and its source file

No number is typed by hand. Verdict macros carry the verdict strings of scripts/b2_analysis.py verbatim.

    python scripts/b3_paper_numbers.py
"""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BR = ROOT / "results" / "benchmark10"
PL = ROOT / "paper_long"

M: dict[str, tuple[str, str]] = {}


def mac(name, value, source):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"macro name must be letters only: {name!r}")
    if name in M:
        raise ValueError(f"macro defined twice: {name}")
    M[name] = (str(value), source)


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def sz(x, nd=2):
    return rf"\ensuremath{{{x:+.{nd}f}}}"


def ci(lo, hi, nd=2):
    return rf"\ensuremath{{[{lo:+.{nd}f},\,{hi:+.{nd}f}]}}"


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}"


def sci_pow(x):
    """Upper bound 10^k with k = ceil(log10 x), for a p value."""
    return rf"\ensuremath{{10^{{{int(np.ceil(np.log10(x)))}}}}}"


def main():
    an_p, op_p, gn_p, pr_p, rn_p = (BR / n for n in
                                    ("analysis.json", "operating_point.json", "gnn.json", "preregistration.json", "runs.jsonl"))
    an, op, gn, pr = (json.loads(p.read_text()) for p in (an_p, op_p, gn_p, pr_p))
    recs = [json.loads(l) for l in rn_p.read_text().splitlines() if l.strip()]
    A, O, G, P, R = (str(p.relative_to(ROOT)).replace("\\", "/") for p in (an_p, op_p, gn_p, pr_p, rn_p))

    # ---- data, scenarios, design (pre-registration) ----
    sc = pr["scenarios"]
    mac("BKUnits", len(pr["data"]["units"]), P)
    mac("BKHours", sc["n_hours"], P)
    mac("BKQubits", sc["n_qubits"], P)
    mac("BKWindows", len(sc["windows"]), P)
    mac("BKJitters", sc["n_jitters"], P)
    mac("BKJitterPct", f"{100 * sc['jitter']:.0f}", P)
    mac("BKScenarios", len(sc["windows"]) * sc["n_jitters"], P)
    mac("BKTrainWindows", len(sc["train_windows"]), P)
    mac("BKValWindows", len(sc["val_windows"]), P)
    mac("BKHeldWindows", len(sc["held_windows"]), P)
    mac("BKHeldScenarios", len(sc["held_scenarios"]), P)
    mac("BKGroups", pr["n_structural_groups"], P)
    n_inadeq = sum(not d["adequate_ground"] for d in sc["held_detail"].values())
    mac("BKInadequateGround", n_inadeq, P)
    disc = pr["data"]["discrepancies"]
    mac("BKNDiscrepancies", len(disc), P)
    names = {"U2": "Two", "U10": "Ten"}
    for d in disc:
        k = names[d["unit"]]
        mac(f"BKDiscUsed{k}", f"{d['used']:.0f}", P)
        mac(f"BKDiscAlt{k}", f"{d['R2']:.0f}", P)
    ds = pr["design"]
    mac("BKSeeds", len(ds["seeds"]), P)
    mac("BKPMax", max(ds["main_p"]), P)
    mac("BKEpsMain", f"{ds['main_eps']}", P)
    mac("BKNEps", len(ds["sweep_eps"]), P)
    mac("BKNRunsPlanned", ds["n_runs"], P)
    mac("BKPreregCommit", subprocess.run(["git", "log", "-1", "--format=%h", "--", P], cwd=ROOT,
                                         capture_output=True, text=True, check=True).stdout.strip(), "git log " + P)
    mac("BKPreregSha", hashlib.sha256(pr_p.read_bytes()).hexdigest()[:12], P + " (sha256, first 12 hex)")
    prim = pr["primary"]
    mac("BKPrimThreshold", f"{prim['threshold_r2']}", P)
    mac("BKSOneThreshold", f"{pr['secondary']['S1']['threshold_r2']}", P)
    mac("BKSTwoAlpha", f"{pr['secondary']['S2']['alpha']}", P)

    # ---- operating point and GCN ----
    mac("BKLambda", f2(op["lambda_demand"]), O)
    mac("BKBias", f"{op['demand_bias_mw']:.0f}", O)
    mac("BKSelN", op["selection_set"]["n"], O)
    mac("BKSelAdequacy", pct(op["selection"]["adequacy"]), O)
    mac("BKSelGapMean", pct(op["selection"]["gap_mean"], 2), O)
    mac("BKSelGapWorst", pct(op["selection"]["gap_worst"], 1), O)
    mac("BKTestAdequacy", pct(op["test"]["adequacy"]), O)
    mac("BKTestGapMean", pct(op["test"]["gap_mean"], 2), O)
    mac("BKTestGapWorst", pct(op["test"]["gap_worst"], 1), O)
    mac("BKGnnAcc", f3(gn["acc"]), G)
    mac("BKGnnBase", f3(gn["base"]), G)

    # ---- pre-registered tests (analysis.json) ----
    mac("BKNRuns", an["n_runs"], A)
    mac("BKNMissing", an["missing"], A)
    p1 = an["primary"]
    mac("BKPrimN", p1["n"], A)
    mac("BKPrimNZero", p1["n_excluded_zero_overlap"], A)
    mac("BKPrimRtwo", f3(p1["r2"]), A)
    mac("BKPrimVerdict", p1["verdict"], A)
    mac("BKPrimMAE", f3(p1["mae"]), A)
    mac("BKPrimOverlapRtwo", f3(p1["overlap_only_transfer_r2"]), A)
    ra = p1["resid_by_arm"]
    for arm, k in (("A", "A"), ("C-milp", "Cmilp"), ("D", "D"), ("E", "E"), ("F", "F")):
        mac(f"BKPrimResid{k}", sz(ra[arm], 3), A)
    warm = [ra[a] for a in ("C-milp", "D", "F")]
    mac("BKPrimResidWarmMin", f"{abs(max(warm)):.3f}", A)
    mac("BKPrimResidWarmMax", f"{abs(min(warm)):.3f}", A)
    s1 = an["S1"]
    mac("BKSOneRtwo", f3(s1["r2"]), A)
    mac("BKSOneCoefOv", f2(s1["coef"][1]), A)
    mac("BKSOneCoefBand", sz(s1["coef"][2], 2), A)
    mac("BKSOneVerdict", s1["verdict"], A)
    s2 = an["S2"]
    mac("BKSTwoOvRtwo", f3(s2["r2_ov"]), A)
    mac("BKSTwoLR", f"{s2['lr']:.0f}", A)
    mac("BKSTwoP", sci_pow(s2["p"]), A)
    mac("BKSTwoVerdict", s2["verdict"], A)
    s3 = an["S3"]
    g, s = s3["group"], s3["scenario"]
    mac("BKSThreeN", g["n"], A)
    mac("BKSThreeMean", sz(g["mean"], 3), A)
    mac("BKSThreeCI", ci(g["lo"], g["hi"], 3), A)
    mac("BKSThreeCITwo", ci(g["lo"], g["hi"], 2), A)
    mac("BKSThreeScenN", s["n"], A)
    mac("BKSThreeScenMean", sz(s["mean"], 3), A)
    mac("BKSThreeScenCI", ci(s["lo"], s["hi"], 3), A)
    w_, t_, l_ = s3["wtl_scen"]
    mac("BKSThreeWins", w_, A)
    mac("BKSThreeLosses", l_, A)
    mac("BKSThreeVerdict", s3["verdict"], A)
    w = an["W"]
    mac("BKWGroups", w["group"]["n"], A)
    mac("BKWScen", w["n_scenarios"], A)
    mac("BKWMean", sz(w["group"]["mean"], 2), A)
    mac("BKWCI", ci(w["group"]["lo"], w["group"]["hi"], 2), A)
    mac("BKWVerdict", w["verdict"], A)
    pdp = an["per_depth"]
    for p, k in (("1", "One"), ("2", "Two"), ("3", "Three")):
        mac(f"BKDepthRtwo{k}", f3(pdp[p]["r2"]), A)

    # ---- exploratory ----
    mp = an["mean_P"]
    for arm, k in (("A", "A"), ("C-milp", "Cmilp"), ("D", "D"), ("E", "E"), ("F", "F")):
        mac(f"BKPgnd{k}", f3(mp[arm]["1"]), A + " (mean_P, p = 1, eps = 0.1)")
        mac(f"BKPgnd{k}Three", f3(mp[arm]["3"]), A + " (mean_P, p = 3, eps = 0.1)")
    es = an["eps_sweep"]
    mac("BKSweepCmilpZero", f3(es["C-milp"]["0.0"]), A)
    mac("BKSweepDZero", f3(es["D"]["0.0"]), A)
    mac("BKSweepCmilpTen", f3(es["C-milp"]["0.1"]), A)
    mac("BKSweepCmilpQuarter", f3(es["C-milp"]["0.25"]), A)
    mac("BKSweepEpsQuarter", next(k for k in es["C-milp"] if float(k) == 0.25), A)
    best_d = max(es["D"].items(), key=lambda kv: kv[1])
    mac("BKSweepDBest", f3(best_d[1]), A)
    mac("BKSweepDBestEps", best_d[0], A)
    wp = {}
    for arm in ("C-milp", "D", "F"):
        wp[arm] = float(np.mean([r["n_pinned_wrong"] for r in recs
                                 if r["arm"] == arm and r["eps"] == ds["main_eps"] and r["p"] == 1]))
    mac("BKWrongCmilp", f2(wp["C-milp"]), R + " (mean n_pinned_wrong, eps 0.1, p = 1)")
    mac("BKWrongD", f2(wp["D"]), R)
    mac("BKWrongF", f2(wp["F"]), R)
    ex_p = BR / "exploratory.json"
    ex, X = json.loads(ex_p.read_text()), str(ex_p.relative_to(ROOT)).replace("\\", "/")
    mac("BKSignMaterial", f"{ex['material']}", X)
    for key, k in (("benchmark", "Bench"), ("haryana_L2", "Har")):
        e = ex[key]
        mac(f"BKSign{k}Agree", e["agree"], X)
        mac(f"BKSign{k}N", e["n"], X)
        mac(f"BKSign{k}Ties", e["ties"], X)
        mac(f"BKSign{k}Disagree", e["disagree"], X)
        mac(f"BKSign{k}MatAgree", e["agree_material"], X)
        mac(f"BKSign{k}MatN", e["n_material"], X)
        mac(f"BKSign{k}Rho", sz(e["spearman"], 2), X)
    mac("BKWallH", f"{an['run_wall_s'] / 3600:.1f}", A)
    mac("BKCpuH", f"{an['cpu_s_total'] / 3600:.0f}", A)

    head = ["% AUTO-GENERATED by scripts/b3_paper_numbers.py -- do not edit by hand.",
            f"% {len(M)} macros for the subsection 'Standard benchmark' (results/benchmark10/)."]
    body = [rf"\newcommand{{\{k}}}{{{v}}}" for k, (v, _) in sorted(M.items())]
    (PL / "numbers_bench.tex").write_text("\n".join(head + [""] + body) + "\n", encoding="utf-8")
    (PL / "numbers_bench_sources.txt").write_text(
        "\n".join(f"{k}\t{v}\t{src}" for k, (v, src) in sorted(M.items())) + "\n", encoding="utf-8")
    print(f"{len(M)} macros -> paper_long/numbers_bench.tex")


if __name__ == "__main__":
    main()
