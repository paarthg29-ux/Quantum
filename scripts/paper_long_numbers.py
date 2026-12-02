"""Every NEW number in the long-form paper (paper_long/), from result files. No number is typed by hand.

The long-form paper's original numbers are paper_long/numbers.tex (scripts/make_tables.py as of 0898f16)
and are not touched. This script writes the numbers added since then:

    paper_long/numbers_hw.tex         one \\newcommand per new in-text number
    paper_long/tables/maxcut.tex      MaxCut table (via make_tables.generalisation_section)
    paper_long/tables/hw*.tex         hardware tables
    paper_long/figures/fig_hw_*.pdf   hardware figures (only once hw_results.csv exists)
    paper_long/numbers_hw_sources.txt every macro, its value and its source file

Hardware RESULTS (results/hardware/hw_comparison.json, written by scripts/h6_retrieve.py) may not exist
yet. Every macro that needs them is then defined as a visible \\todo{...} placeholder; nothing is
invented. Re-run this script after h6 and the placeholders fill in.

    python scripts/paper_long_numbers.py
"""

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
HW = RES / "hardware"
PL = ROOT / "paper_long"
TABLES = PL / "tables"
FIGS = PL / "figures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

M: dict[str, tuple[str, str]] = {}  # name -> (value, source)


def mac(name, value, source):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"macro name must be letters only: {name!r}")
    if name in M:
        raise ValueError(f"macro defined twice: {name}")
    M[name] = (value, source)


def todo(name, what):
    mac(name, rf"\todo{{{what}}}", "MISSING: results/hardware/hw_comparison.json (hardware results not retrieved yet)")


def rel(p):
    p = Path(p)
    return str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p).replace("\\", "/")


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def sci(x, nd=1):
    m, e = f"{x:.{nd}e}".split("e")
    return rf"\ensuremath{{{m}\times 10^{{{int(e)}}}}}"


def sz(x, nd=1):
    """Signed number in math mode (real minus sign)."""
    return rf"\ensuremath{{{x:+.{nd}f}}}"


def table(name, colspec, header, body, midrules=()):
    lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for i, r in enumerate(body):
        if i in midrules:
            lines.append(r"\midrule")
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rel(TABLES / f"{name}.tex")


LV = {"L0": "Lzero", "L1": "Lone", "L2": "Ltwo"}
TABLE_SOURCES: dict[str, list[str]] = {}


# ---- step 1: corrections ported from the 9-page version ---------------------------------------


def ported_generalisation():
    """MaxCut transfer, ranking against depth-0 rules, eps-rule regret, band density: the very same
    function the 9-page build uses (scripts/make_tables.py), pointed at paper_long/tables."""
    import make_tables as MT

    MT.TABLES = TABLES
    MT.generalisation_section()
    src = {"MC": "results/s11_maxcut.json + s11_maxcut run store (scripts/s11_maxcut.py)",
           "RK": "results/s11_ranking.json", "ER": "results/s11_eps_regret.json",
           "BD": "results/s12_band_density.json"}
    for k, v in MT.MACROS.items():
        mac(k, v, src[k[:2]] + " [via make_tables.generalisation_section]")
    TABLE_SOURCES["tables/maxcut.tex"] = ["results/s11_maxcut.json", "results/s11_ranking.json", "s11 run store"]


# ---- step 2: noise model and hardware feasibility ---------------------------------------------


def noise_section():
    # equivalence
    eq = rows(HW / "equivalence.csv")
    s = rel(HW / "equivalence.csv")
    mac("HWEquivCases", str(len(eq)), s)
    mac("HWEquivWorst", sci(max(float(r["max_abs_dP"]) for r in eq)), s)
    mac("HWEquivTol", sci(float(eq[0]["tol"]), 0), s)

    # transpile table and RZZ split
    tr, rz = rows(HW / "transpile.csv"), {r["level"]: r for r in rows(HW / "rzz_split.csv")}
    st, sr = rel(HW / "transpile.csv"), rel(HW / "rzz_split.csv")

    def rng(vals, fmt=str):
        lo, hi = min(vals), max(vals)
        return fmt(lo) if lo == hi else f"{fmt(lo)}--{fmt(hi)}"

    body = []
    for L in ("L0", "L1", "L2"):
        t = [r for r in tr if r["level"] == L]
        z = rz[L]
        cz = [int(r["cz"]) for r in t]
        ata = [int(r["cz_all_to_all"]) for r in t]
        body.append([L, z["n"], f'{z["rzz_total"]} ({z["rzz_demand_within_hour"]}\\,+\\,{z["rzz_startup_across_hours"]})',
                     rng(ata), rng(cz), "+" + rng([int(r["swap_extra_2q"]) for r in t]),
                     rng([int(r["cz_depth"]) for r in t]), rng([int(r["depth"]) for r in t]),
                     rng([float(r["duration_us"]) for r in t], lambda v: f"{v:.1f}")])
        w = LV[L]
        mac(f"HWN{w}", z["n"], sr)
        mac(f"HWBlocks{w}", z["blocks"], sr)
        mac(f"HWRzzDemand{w}", z["rzz_demand_within_hour"], sr)
        mac(f"HWRzzStartup{w}", z["rzz_startup_across_hours"], sr)
        mac(f"HWRzz{w}", z["rzz_total"], sr)
        mac(f"HWCzAta{w}", rng(ata), st)
        mac(f"HWCz{w}", rng(cz), st)
        mac(f"HWRouteRatio{w}", f"{np.median(cz) / np.median(ata):.1f}", st)
    mac("HWHours", rz["L0"]["hours"], sr)
    TABLE_SOURCES[table("hwtranspile", "ccccccccc",
                        ["Level", "$n$", "RZZ (dem.\\,+\\,start)", "CZ a2a", "CZ Heron", "Routing", "CZ depth",
                         "Depth", r"$\mu$s"], body)] = [st, sr]

    # noise model
    txt = (HW / "h2_analysis.txt").read_text()
    sa = rel(HW / "h2_analysis.txt")
    e2, ero = re.search(r"e2 = ([0-9.e+-]+), median readout error e_ro = ([0-9.e+-]+)", txt).groups()
    mac("HWFakeEtwo", sci(float(e2)), sa)
    mac("HWFakeEro", sci(float(ero)), sa)
    ns = rows(HW / "noise_summary.csv")
    sn = rel(HW / "noise_summary.csv")
    for L, w in LV.items():
        mac(f"HWSmodel{w}", f2(np.median([float(r["s_model"]) for r in ns if r["level"] == L])), sn)
    nr = rows(HW / "noise_runs.csv")
    snr = rel(HW / "noise_runs.csv")
    mac("HWNoisePoints", str(len(nr)), snr)
    d = np.array([float(r["dep_P1"]) - float(r["aer_P1"]) for r in nr])
    # same definitions as scripts/h2_noise_prediction.py, part (c)
    relerr = np.array([(float(r["dep_P1"]) - float(r["aer_P1"])) / float(r["aer_P1"]) for r in nr
                       if float(r["aer_P1"]) > 0])
    mac("HWModelAerAbs", f"{np.mean(np.abs(d)):.4f}", snr)
    mac("HWModelAerRelMedian", sz(100 * np.median(relerr)), snr)
    mac("HWModelAerRelMedianAbs", f"{abs(100 * np.median(relerr)):.0f}", snr)
    dr = np.array([float(r["dep_ratio"]) - float(r["aer_ratio"]) for r in nr])
    mac("HWModelAerRatio", f3(-np.mean(dr)), snr)
    seff_rat, seff_p1 = [], []
    for L, w in LV.items():
        v = np.mean([float(r["s_eff"]) for r in nr if r["level"] == L])
        p = np.median([float(r["s_eff_P1"]) for r in nr if r["level"] == L and r["arm"] != "F"])
        seff_rat.append(v)
        seff_p1.append(p)
        mac(f"HWSeffRatio{w}", f2(v), snr)
        mac(f"HWSeffPone{w}", f2(p), snr)
    mac("HWSeffRatioMin", f2(min(seff_rat)), snr)
    mac("HWSeffRatioMax", f2(max(seff_rat)), snr)

    # detectability table
    arms = ["C-milp", "B", "C-oracle", "D-dem", "D", "F", "A"]
    by = {(r["level"], r["arm"]): r for r in ns}

    def sd(v):
        x = float(v)
        return "never" if not np.isfinite(x) else f3(x)

    body = [[a] + [sd(by[(L, a)]["s_detect_median"]) for L in LV] for a in arms]
    body.append(["device $s$"] + [f2(float(by[(L, "C-milp")]["s_model"])) for L in LV])
    TABLE_SOURCES[table("hwsdetect", "lccc", ["Arm", "L0", "L1", "L2"], body, midrules=(len(arms),))] = [sn]
    learned = [float(by[(L, a)]["s_detect_median"]) for L in LV for a in ("C-milp", "B", "C-oracle")]
    mac("HWDetectLearnedMin", f2(min(learned)), sn)
    mac("HWDetectLearnedMax", f2(max(learned)), sn)

    # band share under noise (3 representative scenarios) and best-of-1024 saturation
    bs = {r["K"]: r for r in rows(HW / "bandshare_noise.csv")}
    sb = rel(HW / "bandshare_noise.csv")
    for K, w in (("1", "One"), ("1024", "K")):
        mac(f"HWBS{w}Ideal", f3(float(bs[K]["R2_ideal"])), sb)
        mac(f"HWBS{w}Aer", f3(float(bs[K]["R2_noisy_aer"])), sb)
    mac("HWBSPoints", bs["1"]["points"], sb)
    sat_thr = 0.999  # README "saturated" definition
    sat = np.mean([float(r["ideal_P1024"]) > sat_thr for r in nr])
    mac("HWSaturatedPct", f"{100 * sat:.0f}", snr)
    mac("HWSatThr", str(sat_thr), "definition (results/hardware/README.md, band share under noise)")
    # the dose-span plan circuits, Aer pipeline test (h7)
    ap = json.loads((HW / "aer_pipeline_test" / "hw_comparison.json").read_text())["band_share"]
    sp = "results/hardware/aer_pipeline_test/hw_comparison.json"
    mac("HWPipeKPred", f3(ap["K1024_predicted"]), sp)
    mac("HWPipeKAer", f3(ap["K1024_raw"]), sp)
    mac("HWPipeOnePred", f3(ap["K1_predicted"]), sp)
    mac("HWPipeOneAer", f3(ap["K1_raw"]), sp)
    mac("HWPipePoints", str(ap["points"]), sp)

    # ablation
    ab = rows(HW / "ablation.csv")
    sab = rel(HW / "ablation.csv")
    body = []
    for r in ab:
        body.append([f'{r["level"]} {r["arm"]}', f'{float(r["ideal"]):.4f}'] +
                    [f2(float(r[f"{v}_over_ideal"])) for v in ("readout", "gate", "both", "depol", "thermal")])
    TABLE_SOURCES[table("hwablation", "lcccccc", ["", "Ideal", "Readout", "Gate", "Both", "Depol.", "Thermal"],
                        body, midrules=(4,))] = [sab]
    cm = [float(r[f"{v}_over_ideal"]) for r in ab if r["arm"] == "C-milp" for v in ("gate", "both")]
    mac("HWAblCmilpLossMin", f"{100 * (1 - max(cm)):.0f}", sab)
    mac("HWAblCmilpLossMax", f"{100 * (1 - min(cm)):.0f}", sab)
    for r in ab:
        if r["arm"] == "F":
            mac(f"HWAblFDepol{LV[r['level']]}", f2(float(r["depol_over_ideal"])), sab)
    z = ablation_z()
    sz_src = "results/hardware/ablation_runs.jsonl + angles.jsonl (paired noisy - ideal, 3 scenarios x 3 seeds)"
    for (v, L, a), val in z.items():
        mac(f"HWZ{a.replace('-', '')}{v.capitalize()}{LV[L]}", sz(val), sz_src)
    mac("HWZFDepolPooled", sz((z[("depol", "L0", "F")] + z[("depol", "L1", "F")]) / np.sqrt(2)),
        sz_src + "; Stouffer combination of L0 and L1")
    sw = {(r["level"], float(r["eps"])): float(r["F_ideal_P1"]) for r in rows(HW / "ablation_eps_sweep.csv")}
    sws = rel(HW / "ablation_eps_sweep.csv")
    for e, w in ((0.1, "Ten"), (0.15, "Fifteen"), (0.2, "Twenty")):
        mac(f"HWFSweep{w}", f"{sw[('L0', e)]:.4f}", sws)
        mac(f"HWSweepEps{w}", f"{e:.2f}", sws)


def ablation_z():
    import h_common as H

    from qguc.hardware.build import counts_to_probs

    ang = H.load_angles()
    runs = {}
    for line in (HW / "ablation_runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        runs.setdefault((r["variant"], r["level"], r["arm"]), []).append(r)
    out = {}
    for v, L, a in [("depol", 0, "F"), ("depol", 1, "F"), ("readout", 0, "F"), ("readout", 1, "F"),
                    ("thermal", 0, "F"), ("thermal", 1, "F"), ("gate", 1, "D")]:
        d = []
        for r in runs[(v, L, a)]:
            pb = H.problem(L, r["scenario"])
            d.append(counts_to_probs(r["counts"], pb.n)[pb.ev.ground].sum() - ang[(L, a, r["scenario"])]["p_opt_K1"])
        d = np.array(d)
        out[(v, f"L{L}", a)] = float(d.mean() / (d.std(ddof=1) / np.sqrt(d.size)))
    return out


# ---- step 3: hardware validation --------------------------------------------------------------


def git_time(c):
    return subprocess.run(["git", "log", "-1", "--date=format-local:%Y-%m-%d %H:%M:%S", "--format=%cd", c],
                          cwd=ROOT, capture_output=True, text=True, env={"TZ": "UTC", **_env()}).stdout.strip()


def _env():
    import os

    e = dict(os.environ)
    e["TZ"] = "UTC"
    return e


def git_find(subject):
    out = subprocess.run(["git", "log", "--format=%H %s"], cwd=ROOT, capture_output=True, text=True).stdout
    for line in out.splitlines():
        h, s = line.split(" ", 1)
        if s == subject:
            return h
    raise SystemExit(f"commit not found: {subject}")


def protocol_section():
    pre = json.loads((HW / "preregistration.json").read_text())
    sp = rel(HW / "preregistration.json")
    plan = pre["plan"]
    mac("HWBackend", pre["backend"].replace("_", r"\_"), sp)
    mac("HWShots", str(plan["shots"]), sp)
    mac("HWNArms", str(len(plan["arms"])), sp)
    mac("HWNScen", str(len(plan["scenarios"])), sp)
    mac("HWNMain", str(plan["main_circuits"]), sp)
    mac("HWNCal", str(plan["cal_circuits"]), sp)
    mac("HWNJobs", str(plan["jobs"]), sp)
    mac("HWQpuCons", f"{plan['conservative_qpu_s']:.0f}", sp)
    mac("HWPoolSize", str(plan["scenario_pool"]["size"]), sp)
    mac("HWPoolSeed", str(plan["scenario_pool"]["seed"]), sp)
    mac("HWEps", str(plan["eps"]), sp)
    for cat, w in (("tied", "Tied"), ("mid", "Mid"), ("high", "High")):
        c = plan["scenarios"][cat]
        mac(f"HWScen{w}", str(c["scenario"]), sp)
        wp = c["wrong_pins"]["L0"]
        mac(f"HWScen{w}Pins", f"{wp['D']}/{wp['F']}/{wp['C-milp']}", sp)
    for L, w in (("L0", "Lzero"), ("L1", "Lone")):
        lay = pre["layout"][L]
        mac(f"HWLayout{w}", ", ".join(map(str, lay["initial_layout"])), sp)
        mac(f"HWMeasured{w}", ", ".join(map(str, lay["measured_qubits"])), sp)
        czs = {a: v[0] if len(set(v)) == 1 else None for a, v in lay["cz_per_arm"].items()}
        vals = sorted(set(czs.values()))
        mac(f"HWCzFrozenMax{w}", str(max(vals)), sp)
        others = [a for a, v in czs.items() if v != max(vals)]
        mac(f"HWCzFrozenExc{w}", (", ".join(f"{a} {czs[a]}" for a in others)) if others else "none", sp)
        mac(f"HWOpt{w}", f"{lay['opt_level']}/{lay['seed']}", sp)
        s = pre["s_per_level"][L]
        mac(f"HWSpre{w}", f3(s["s_median_over_circuits"]), sp)
        mac(f"HWCzErr{w}", sci(s["median_cz_error_layout"], 2), sp)
        mac(f"HWRoErr{w}", sci(s["median_readout_error_layout"], 2), sp)
        n = len(lay["initial_layout"])
        mac(f"HWSgate{w}", f3(s["s_median_over_circuits"] / (1 - s["median_readout_error_layout"]) ** n),
            sp + " (s / (1 - e_ro)^n, as analysis_plan.json defines s_gate)")
    bc = pre["backends_compared"]
    for b, v in bc.items():
        nm = {"ibm_kingston": "Kingston", "ibm_fez": "Fez", "ibm_marrakesh": "Marrakesh"}[b]
        mac(f"HWSgeo{nm}", f3(v["s_geomean"]), sp)
    mac("HWCalibUTC", pre["calibration_timestamp"].replace("T", " ")[:19], sp)
    mac("HWPreregUTC", pre["created_utc"].replace("T", " ")[:19], sp)
    det = pre["predictions"]["detectability_vs_E"]
    mac("HWDetPredYes", str(sum(d["detectable"] for d in det)), sp)
    mac("HWDetPredNo", str(sum(not d["detectable"] for d in det)), sp)
    mac("HWDetPredN", str(len(det)), sp)
    mac("HWBSPredOne", f3(pre["predictions"]["band_share_R2"]["K1_predicted"]), sp)
    mac("HWBSPredK", f3(pre["predictions"]["band_share_R2"]["K1024_predicted"]), sp)
    for L, w in (("L0", "Lzero"), ("L1", "Lone")):
        mac(f"HWRankPred{w}", r" $>$ ".join(pre["predictions"]["ranking"][L]["by_mean_predicted_P1"]), sp)

    # test 2: predicted z per cell from the pre-registered depolarising predictions
    N = plan["shots"]
    P = {(p["level"], p["arm"], p["scenario"]): p["dep_P1"] for p in pre["predictions"]["per_circuit"]}
    weak = []
    for L in (0, 1):
        for sc in sorted({p["scenario"] for p in pre["predictions"]["per_circuit"]}):
            c = P[(L, "C-milp", sc)]
            for X in ("E", "F", "A"):
                x = P[(L, X, sc)]
                z = (c - x) / np.hypot(np.sqrt(c * (1 - c) / N), np.sqrt(x * (1 - x) / N))
                if z < 3:
                    weak.append((L, sc, X, z))
    mac("HWTwoPredZMin", f"{min(w[3] for w in weak):.1f}", sp + " (dep_P1, binomial sigma at 4096 shots)")
    mac("HWTwoPredZMax", f"{max(w[3] for w in weak):.1f}", sp + " (dep_P1, binomial sigma at 4096 shots)")
    mac("HWTwoPredCells", ", ".join(f"L{L} \\#{sc} vs {X} ({z:.1f})" for L, sc, X, z in weak), sp)
    mac("HWTwoPredNCells", str(len({(L, sc) for L, sc, _, _ in weak})), sp)
    mac("HWTwoPredNComp", str(len(weak)), sp)

    ana = json.loads((HW / "analysis_plan.json").read_text())
    sa = rel(HW / "analysis_plan.json")
    T = {t["id"]: t for t in ana["tests"]}
    mac("HWTauThr", str(T[1]["threshold"]), sa)
    mac("HWZThr", f"{T[2]['z']:.0f}", sa)
    mac("HWTwoCells", str(T[2]["cells"]), sa)
    mac("HWMagMin", str(T[3]["min_predicted"]), sa)
    mac("HWMagLo", str(T[3]["interval"][0]), sa)
    mac("HWMagHi", str(T[3]["interval"][1]), sa)
    mac("HWBSThr", str(T[5]["threshold"]), sa)
    mac("HWPermN", "5040", sa + " (7! orderings)")

    # timeline: commits and jobs
    jobs = [json.loads(l) for l in (HW / "jobs.jsonl").read_text().splitlines() if l.strip()]
    sj = rel(HW / "jobs.jsonl")
    for j in jobs:
        w = {0: "Lzero", 1: "Lone"}[j["level"]]
        mac(f"HWJob{w}", j["job_id"], sj)
        mac(f"HWJobTime{w}", j["submitted_utc"].replace("T", " ")[:19], sj)
    mac("HWJobCommit", jobs[0]["git_hash"][:7], sj)
    mac("HWJobDD", "off" if not any(j["dd"] for j in jobs) else "on", sj)
    mac("HWJobTwirl", "off" if not any(j["twirling"] for j in jobs) else "on", sj)
    for subj, w in (("hardware: pre-registered predictions", "Prereg"),
                    ("hardware: pre-registered analysis plan", "Plan"),
                    ("hardware: analysis plan status: committed after submission, before retrieval", "PlanFix"),
                    ("hardware: h6 evaluates the pre-registered analysis plan", "Hsix"),
                    ("hardware: job record for L0/L1 kingston submission", "JobRec")):
        h = git_find(subj)
        mac(f"HWCommit{w}", h[:7], f"git log (commit '{subj}')")
        mac(f"HWCommitTime{w}", git_time(h), f"git log (commit '{subj}', committer date, UTC)")
    mac("HWCodeCommit", pre["code_commit"][:7], sp)

    # disclosures
    accs, bases = [], []
    for L in ("L0", "L1"):
        for line in (HW / f"gnn_train_{L}.txt").read_text().splitlines():
            if line.strip().startswith("ALL"):
                parts = line.split("|")[-1].split()
                accs.append(float(parts[0]))
                bases.append(float(parts[1]))
    sg = "results/hardware/gnn_train_L0.txt, gnn_train_L1.txt (ALL row: held-out accuracy, majority baseline; 4 models)"
    mac("HWGnnAccMin", f2(min(accs)), sg)
    mac("HWGnnAccMax", f2(max(accs)), sg)
    mac("HWGnnBaseMin", f2(min(bases)), sg)
    mac("HWGnnBaseMax", f2(max(bases)), sg)


# ---- step 3: results (only once h6 has run) ---------------------------------------------------

RESULT_MACROS = {
    "HWTOneVerdict": "test 1 verdict", "HWTOneTauLzero": "tau L0", "HWTOneTauLone": "tau L1",
    "HWTOnePLzero": "p L0", "HWTOnePLone": "p L1", "HWTOneTauRawLzero": "raw tau L0", "HWTOneTauRawLone": "raw tau L1",
    "HWTTwoVerdict": "test 2 verdict", "HWTTwoPass": "cells passed", "HWTTwoPassRaw": "cells passed raw",
    "HWTTwoMinZ": "min z per cell",
    "HWTThreeVerdict": "test 3 verdict", "HWTThreeMedian": "median ratio", "HWTThreeMedianRaw": "median ratio raw",
    "HWTThreeN": "circuits", "HWTThreeRange": "ratio range",
    "HWTFourAcc": "accuracy", "HWTFourAccRaw": "accuracy raw", "HWTFourYY": "pred yes obs yes",
    "HWTFourYN": "pred yes obs no", "HWTFourNY": "pred no obs yes", "HWTFourNN": "pred no obs no",
    "HWTFiveVerdict": "test 5 verdict", "HWTFiveRtwo": "R2", "HWTFiveRtwoRaw": "R2 raw",
    "HWTSixPoneRawLzero": "s P1 raw L0", "HWTSixPoneRawLone": "s P1 raw L1",
    "HWTSixPoneMitLzero": "s P1 mit L0", "HWTSixPoneMitLone": "s P1 mit L1",
    "HWTSixRatioRawLzero": "s ratio raw L0", "HWTSixRatioRawLone": "s ratio raw L1",
    "HWTSixRatioMitLzero": "s ratio mit L0", "HWTSixRatioMitLone": "s ratio mit L1",
    "HWReadoutLzero": "median readout p(1|0)/p(0|1) L0", "HWReadoutLone": "median readout L1",
}


def results_section(comp_path, results_csv, figdir):
    """Fill the result macros from an h6 hw_comparison.json; figures from hw_results.csv."""
    comp = json.loads(Path(comp_path).read_text())
    src = rel(comp_path)
    t = comp["analysis_plan"]["tests"]
    t1, t2, t3, t4, t5, t6 = (t["1_ranking"], t["2_learned_vs_baseline"], t["3_magnitude"], t["4_resolvability"],
                              t["5_band_share"], t["6_noise_model_form"])
    mac("HWTOneVerdict", t1["verdict"], src)
    for L, w in (("L0", "Lzero"), ("L1", "Lone")):
        mac(f"HWTOneTau{w}", sz(t1["mit"][L]["tau"], 2), src)
        mac(f"HWTOneP{w}", f3(t1["mit"][L]["p_one_sided"]), src)
        mac(f"HWTOneTauRaw{w}", sz(t1["raw"][L]["tau"], 2), src)
    mac("HWTTwoVerdict", t2["verdict"], src)
    mac("HWTTwoPass", str(t2["cells_passed"]), src)
    mac("HWTTwoPassRaw", str(t2["cells_passed_raw"]), src)
    mac("HWTTwoMinZ", "; ".join(f"{c['level']} \\#{c['scenario']} {sz(min(v['mit'] for v in c['z'].values()))}"
                                for c in t2["cells"]), src)
    mac("HWTThreeVerdict", t3["verdict"], src)
    mac("HWTThreeMedian", f2(t3["median_ratio"]), src)
    mac("HWTThreeMedianRaw", f2(t3["median_ratio_raw"]), src)
    mac("HWTThreeN", str(len(t3["ratios"])), src)
    rr = [q["mit"] for q in t3["ratios"]]
    mac("HWTThreeRange", f"{min(rr):.2f}--{max(rr):.2f}", src)
    mac("HWTFourAcc", f2(t4["accuracy"]), src)
    mac("HWTFourAccRaw", f2(t4["accuracy_raw"]), src)
    cm = t4["confusion"]
    mac("HWTFourYY", str(cm["pred_yes_obs_yes"]), src)
    mac("HWTFourYN", str(cm["pred_yes_obs_no"]), src)
    mac("HWTFourNY", str(cm["pred_no_obs_yes"]), src)
    mac("HWTFourNN", str(cm["pred_no_obs_no"]), src)
    mac("HWTFiveVerdict", t5["verdict"], src)
    mac("HWTFiveRtwo", f3(t5["R2"]), src)
    mac("HWTFiveRtwoRaw", f3(t5["R2_raw"]), src)
    for L, w in (("L0", "Lzero"), ("L1", "Lone")):
        v = t6[L]
        mac(f"HWTSixPoneRaw{w}", f3(v["s_P1_raw"]), src)
        mac(f"HWTSixPoneMit{w}", f3(v["s_P1_mit"]), src)
        mac(f"HWTSixRatioRaw{w}", f3(v["s_ratio_raw"]), src)
        mac(f"HWTSixRatioMit{w}", f3(v["s_ratio_mit"]), src)
    # per-test raw/mitigated table (three magnitude ratios per circuit)
    body = [[q["level"], q["arm"], f"\\#{q['scenario']}", f2(q["mit"]), f2(q["raw"])] for q in t3["ratios"]]
    TABLE_SOURCES[table("hwmagnitude", "lllcc", ["Level", "Arm", "Scen.", "Mitigated", "Raw"], body)] = [src]
    readout_macros(results_csv)
    figures(results_csv, figdir)


def readout_macros(results_csv):
    rawdir = Path(results_csv).parent / "raw"  # raw counts sit beside hw_results.csv (h6)
    raw = sorted(rawdir.glob("*.json")) if rawdir.exists() else []
    import h6_retrieve as h6

    for f in raw:
        doc = json.loads(f.read_text())
        cal = {p["kind"]: p for p in doc["pubs"] if p["kind"] in ("cal0", "cal1")}
        p10, p01 = h6.confusion(cal["cal0"]["counts"], cal["cal1"]["counts"], len(cal["cal0"]["measured"]))
        w = {0: "Lzero", 1: "Lone"}[doc["job"]["level"]]
        mac(f"HWReadout{w}", f"{np.median(p10):.4f}/{np.median(p01):.4f}", rel(f))
    for w in ("Lzero", "Lone"):
        if f"HWReadout{w}" not in M:
            todo(f"HWReadout{w}", f"readout calibration {w}")


def figures(results_csv, figdir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from h2_noise_prediction import logistic_r2

    R = rows(results_csv)
    figdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ideal = np.array([float(r["ideal_P1"]) for r in R])
    pred = np.array([float(r["predicted_P1"]) for r in R])
    raw = np.array([float(r["raw_P1"]) for r in R])
    mit = np.array([float(r["mit_P1"]) for r in R])
    lo = max(1e-5, min(pred.min(), raw[raw > 0].min(), mit[mit > 0].min()) / 2)
    hi = max(ideal.max(), raw.max(), mit.max()) * 1.5
    ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.8, zorder=0, label="$y=x$")
    ax.scatter(pred, ideal, s=10, marker="x", color="0.5", lw=0.7, label="ideal")
    ax.scatter(pred, np.clip(raw, lo, None), s=12, facecolors="none", edgecolors="C0", lw=0.8, label="observed, raw")
    ax.scatter(pred, np.clip(mit, lo, None), s=10, color="C1", label="observed, mitigated")
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
           xlabel="pre-registered per-shot $P_{\\mathrm{opt}}$", ylabel="per-shot $P_{\\mathrm{opt}}$")
    ax.legend(fontsize=6.5, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(figdir / "fig_hw_pred_obs.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    x = np.log10([float(r["overlap0"]) / float(r["m_e05"]) for r in R])
    floor = mit[mit > 0].min() / 2  # zero observations are drawn hollow at this floor (log axis)
    for (lvl, mk), col in zip((("L0", "o"), ("L1", "s")), ("C0", "C1")):
        sel = np.array([r["level"] == lvl for r in R])
        pos, zero = sel & (mit > 0), sel & (mit <= 0)
        ax.scatter(x[pos], mit[pos], s=12, marker=mk, color=col, label=f"{lvl}, mitigated")
        if zero.any():
            ax.scatter(x[zero], np.full(zero.sum(), floor), s=14, marker=mk, facecolors="none", edgecolors=col,
                       label=f"{lvl}, observed 0")
    r2 = logistic_r2(x, mit)[0]
    ax.set(xlabel="band share $\\log_{10}(\\mathrm{overlap}/m_5)$", ylabel="observed per-shot $P_{\\mathrm{opt}}$",
           yscale="log", ylim=(floor / 1.6, mit.max() * 1.6), title=f"$R^2={r2:.3f}$ (logistic LS, zeros included)")
    ax.title.set_fontsize(8)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(figdir / "fig_hw_bandshare.pdf")
    plt.close(fig)


# ---- main -------------------------------------------------------------------------------------


def headline_section(comp_path):
    """Unsigned / rounded forms of the verdict numbers for prose (abstract, contributions, conclusion)."""
    comp = json.loads(Path(comp_path).read_text())
    src = rel(comp_path)
    t = comp["analysis_plan"]["tests"]
    # test 2: failed cells that the pre-registration predicted to pass (predicted z >= threshold for E, F and A)
    pre = json.loads((HW / "preregistration.json").read_text())
    N = pre["plan"]["shots"]
    P = {(f"L{p['level']}", p["arm"], p["scenario"]): p["dep_P1"] for p in pre["predictions"]["per_circuit"]}
    zthr = json.loads((HW / "analysis_plan.json").read_text())["tests"][1]["z"]

    def zpred(L, sc, X):
        c, x = P[(L, "C-milp", sc)], P[(L, X, sc)]
        return (c - x) / np.hypot(np.sqrt(c * (1 - c) / N), np.sqrt(x * (1 - x) / N))

    unexpected = [f"{c['level']} \\#{c['scenario']}" for c in t["2_learned_vs_baseline"]["cells"]
                  if not c["passed"] and all(zpred(c["level"], c["scenario"], X) >= zthr for X in ("E", "F", "A"))]
    mac("HWTTwoUnexpected", ", ".join(unexpected) if unexpected else "none", src + " + preregistration.json")
    mac("HWTTwoNUnexpected", str(len(unexpected)), src + " + preregistration.json")
    mac("HWTFourVerdict", t["4_resolvability"]["verdict"], src)
    mac("HWTSixVerdict", t["6_noise_model_form"]["verdict"], src)
    mac("HWAbsTauLzero", f2(t["1_ranking"]["mit"]["L0"]["tau"]), src)
    mac("HWAbsTauLone", f2(t["1_ranking"]["mit"]["L1"]["tau"]), src)
    mac("HWAbsPLone", f3(t["1_ranking"]["mit"]["L1"]["p_one_sided"]), src)
    mac("HWAbsPLzero", f3(t["1_ranking"]["mit"]["L0"]["p_one_sided"]), src)
    mac("HWBSPct", f"{100 * t['5_band_share']['R2']:.0f}", src)
    ana = json.loads((HW / "analysis_plan.json").read_text())
    mac("HWBSThrPct", f"{100 * ana['tests'][4]['threshold']:.0f}", rel(HW / "analysis_plan.json"))
    mac("HWOverFactor", f"{1 / t['3_magnitude']['median_ratio']:.1f}",
        src + " (1 / median mitigated observed-over-predicted ratio of test 3)")
    t6 = t["6_noise_model_form"]
    sobs = [t6[L][k] for L in ("L0", "L1") for k in ("s_P1_raw", "s_P1_mit")]
    srat = [t6[L][k] for L in ("L0", "L1") for k in ("s_ratio_raw", "s_ratio_mit")]
    mac("HWSobsMin", f2(min(sobs)), src)
    mac("HWSobsMax", f2(max(sobs)), src)
    mac("HWSratioMin", f2(min(srat)), src)
    mac("HWSratioMax", f2(max(srat)), src)
    pre = json.loads((HW / "preregistration.json").read_text())
    spre = [pre["s_per_level"][L]["s_median_over_circuits"] for L in ("L0", "L1")]
    mac("HWSpreMin", f2(min(spre)), rel(HW / "preregistration.json"))
    mac("HWSpreMax", f2(max(spre)), rel(HW / "preregistration.json"))
    over = [pre["s_per_level"][L]["s_median_over_circuits"] / t6[L]["s_P1_raw"] for L in ("L0", "L1")]
    mac("HWOverSMin", f"{min(over):.1f}", src + " + preregistration.json (pre-registered s / raw P_opt-implied s)")
    mac("HWOverSMax", f"{max(over):.1f}", src + " + preregistration.json (pre-registered s / raw P_opt-implied s)")


def exploratory_section():
    X = HW / "exploratory"
    if not (X / "a2_summary.json").exists():
        return
    cal_p = X / "a1_calibration.json"
    if cal_p.exists():
        cal = json.loads(cal_p.read_text())
        sc = rel(cal_p)
        mac("HWDeviceQubits", str(cal["backend_num_qubits"]), sc)
        for lv, w in (("0", "Lzero"), ("1", "Lone")):
            mac(f"HWQpuUsed{w}", str(cal["jobs"][lv]["usage"]["qpu_charge_time_seconds"]), sc)
            ts = cal["jobs"][lv]["timestamps"]
            mac(f"HWRunStart{w}", ts["running"].replace("T", " ")[:19], sc)
            mac(f"HWRunEnd{w}", ts["finished"].replace("T", " ")[:19], sc)
    s1p = X / "a1_summary.json"
    if s1p.exists():
        s1 = json.loads(s1p.read_text())
        so = rel(s1p)
        for L, w in (("L0", "Lzero"), ("L1", "Lone")):
            v = s1[L]
            mac(f"HWXSext{w}", f3(v["prereg"]["s_extended"]), so)
            mac(f"HWXSextRt{w}", f3(v["runtime"]["s_extended"]), so)
            mac(f"HWXSgro{w}", f3(v["prereg"]["s_gates_ro"]), so)
            mac(f"HWXSTone{w}", f3(v["prereg"]["s_T1"]), so)
            mac(f"HWXSTtwo{w}", f3(v["prereg"]["s_T2"]), so)
            mac(f"HWXLen{w}", f"{v['prereg']['length_us']:.1f}", so)
            mac(f"HWXIdle{w}", f"{v['prereg']['mean_idle_us']:.1f}", so)
            mac(f"HWXGap{w}", f"{100 * v['prereg']['gap_explained_log']:.0f}", so)
            mac(f"HWXGapRt{w}", f"{100 * v['runtime']['gap_explained_log']:.0f}", so)
            d = v["drift"]
            mac(f"HWXCzPre{w}", sci(d["cz_prereg"], 2), so)
            mac(f"HWXCzRun{w}", sci(d["cz_runtime"], 2), so)
            mac(f"HWXRoPre{w}", sci(d["ro_prereg"], 2), so)
            mac(f"HWXRoRun{w}", sci(d["ro_runtime"], 2), so)
            mac(f"HWXTonePre{w}", f"{d['t1_prereg_us']:.0f}", so)
            mac(f"HWXTwoPre{w}", f"{d['t2_prereg_us']:.0f}", so)
            mac(f"HWXToneRun{w}", f"{d['t1_runtime_us']:.0f}", so)
            mac(f"HWXTwoRun{w}", f"{d['t2_runtime_us']:.0f}", so)
            mac(f"HWXCzEdges{w}", str(d["cz_edges"]), so)
    s2 = json.loads((X / "a2_summary.json").read_text())
    so = rel(X / "a2_summary.json")
    mac("HWXRatioN", str(s2["n"]), so)
    mac("HWXRatioRet", f3(s2["median_ratio_retention"]), so)
    mac("HWXGainRet", f3(s2["median_gain_retention"]), so)
    mac("HWXGainRetPct", f"{100 * s2['median_gain_retention']:.0f}", so)
    mac("HWXPoneRet", f3(s2["median_P1_retention"]), so)
    mac("HWXPoneRetPct", f"{100 * s2['median_P1_retention']:.0f}", so)
    a2 = rows(X / "a2_ratio.csv")
    sa = rel(X / "a2_ratio.csv")
    by = {(r["level"], r["arm"], r["scenario"]): r for r in a2}
    body = []
    for sc in sorted({int(r["scenario"]) for r in a2}):
        for arm in ("A", "B", "C-milp", "C-oracle", "D", "E", "F"):
            cells = [arm, f"\\#{sc}"]
            for L in ("L0", "L1"):
                r = by[(L, arm, str(sc))]
                cells += [f3(float(r[k])) for k in ("ideal_ratio", "predicted_ratio", "raw_ratio", "mit_ratio")]
            body.append(cells)
    TABLE_SOURCES[table("hwratio", "ll|cccc|cccc",
                        ["Arm", "Scen.", "L0 ideal", "pred.", "raw", "mit.", "L1 ideal", "pred.", "raw", "mit."],
                        body, midrules=(7, 14))] = [sa]
    s3 = json.loads((X / "a3_summary.json").read_text())
    so = rel(X / "a3_summary.json")
    for name, w in (("all", "All"), ("predicted>=0.01", "Big"), ("all_without_L0s7_D_F", "NoOut")):
        for var, v in (("wrong_pins", "Pins"), ("pin_strength", "Str"), ("scenario", "Scen")):
            o = s3[name][var]
            mac(f"HWXRho{v}{w}", sz(o["rho"], 2), so)
            mac(f"HWXRhoP{v}{w}", f2(o["p"]), so)
        mac(f"HWXRhoN{w}", str(s3[name]["wrong_pins"]["n"]), so)
    out = s3["outliers_L0_s7"]
    mac("HWXOutD", f2(out["L0 s7 D"]["retention"]), so)
    mac("HWXOutF", f"{out['L0 s7 F']['retention']:.1f}", so)
    mac("HWXOutDPins", str(out["L0 s7 D"]["wrong_pins"]), so)
    mac("HWXOutFPins", str(out["L0 s7 F"]["wrong_pins"]), so)
    mac("HWXOutOthers", f2(s3["median_retention_L0_s7_others"]), so)
    mac("HWXRetLzero", f2(s3["median_retention_per_level"]["L0"]), so)
    mac("HWXRetLone", f2(s3["median_retention_per_level"]["L1"]), so)
    R = {(r["level"], r["arm"], int(r["scenario"])): r for r in rows(HW / "hw_results.csv")}
    sr = rel(HW / "hw_results.csv")
    for arm, w in (("D", "D"), ("F", "F")):
        r = R[("L0", arm, 7)]
        mac(f"HWXObs{w}", f3(float(r["mit_P1"])), sr)
        mac(f"HWXPred{w}", f3(float(r["predicted_mit_P1"])), sr)
        mac(f"HWXIdeal{w}", f3(float(r["ideal_P1"])), sr)
    s4 = json.loads((X / "a4_bandshare.json").read_text())
    so = rel(X / "a4_bandshare.json")
    mac("HWXBSLzero", f3(s4["L0"]["R2"]), so)
    mac("HWXBSLone", f3(s4["L1"]["R2"]), so)
    mac("HWXBSNLevel", str(s4["L0"]["n"]), so)
    mac("HWXBSFE", f3(s4["scenario_fixed_effects"]["R2"]), so)
    mac("HWXBSFEGroups", str(s4["scenario_fixed_effects"]["groups"]), so)
    mac("HWXBSLzeroNoOut", f3(s4["L0_without_s7_D_F"]["R2"]), so)
    mac("HWXBSLzeroNoOutN", str(s4["L0_without_s7_D_F"]["n"]), so)


DEV = {"ibm_kingston": "King", "ibm_fez": "Fez"}
CND = {"off": "Off", "on": "On"}


def run2_section():
    """Hardware run 2 (DD test, replication, ibm_fez): protocol, the six pre-registered verdicts (h12), the
    robustness table and the exploratory results (h14). Sources: results/hardware/run2/*."""
    R2 = HW / "run2"
    X2 = R2 / "exploratory"
    comp_p, pre_p, plan_p = R2 / "hw_comparison_dd.json", R2 / "preregistration_dd.json", R2 / "analysis_plan_dd.json"
    if not comp_p.exists():
        return
    comp, pre, plan = (json.loads(p.read_text()) for p in (comp_p, pre_p, plan_p))
    sc, sp, spl = rel(comp_p), rel(pre_p), rel(plan_p)
    T = comp["analysis_plan"]["tests"]
    TP = {t["id"]: t for t in plan["tests"]}

    # ---- protocol
    c = git_find("hardware run2: pre-registered DD predictions and analysis plan")
    mac("HWRCommitPrereg", c[:7], "git log")
    mac("HWRCommitTimePrereg", git_time(c), "git log")
    for name, subject in (("HWRCommitScripts", "hardware run2: DD plan, budget, submit/retrieve scripts and Aer dry run"),
                          ("HWRCommitJobRec", "hardware run2: job record (4 jobs, kingston + fez)")):
        h = git_find(subject)
        mac(name, h[:7], "git log")
        mac(name.replace("Commit", "CommitTime"), git_time(h), "git log")
    on_origin = subprocess.run(["git", "branch", "-r", "--contains", c], cwd=ROOT, capture_output=True, text=True).stdout.split()
    if not on_origin:
        raise SystemExit(f"run-2 pre-registration {c} is not on origin")
    mac("HWRCreatedUTC", pre["created_utc"].replace("T", " ")[:19], sp)
    D_ = pre["devices"]
    mac("HWRCalibPinKing", D_["ibm_kingston"]["pinned_calibration_utc"].replace("T", " ")[:19], sp)
    mac("HWRCalibLiveKing", D_["ibm_kingston"]["live_calibration_utc"].replace("T", " ")[:19], sp)
    mac("HWRCalibFez", D_["ibm_fez"]["pinned_calibration_utc"].replace("T", " ")[:19], sp)
    for L, lv in LV.items():
        if L not in D_["ibm_fez"]["levels"]:
            continue
        f = D_["ibm_fez"]["levels"][L]
        mac(f"HWRLayoutFez{lv}", ", ".join(map(str, f["initial_layout"])), sp)
        mac(f"HWROptFez{lv}", f"{f['opt_level']}/{f['seed']}", sp)
    cz = {(j["device"], j["level"]): sorted({cc["fingerprint"]["cz"] for cc in j["circuits"]}) for j in pre["jobs"]}
    for (d, lvl), v in cz.items():
        mac(f"HWRCz{DEV[d]}{LV[f'L{lvl}']}", str(v[0]) if len(v) == 1 else f"{v[0]}--{v[-1]}", sp)
    xs = [cc["dd_placement"]["dd_x_added"] for j in pre["jobs"] for cc in j["circuits"] if cc["condition"] == "on"]
    mac("HWRDDXMin", str(min(xs)), sp)
    mac("HWRDDXMax", str(max(xs)), sp)
    for d in DEV:
        mac(f"HWRXns{DEV[d]}", f"{D_[d]['dd_config']['x_duration_s_median'] * 1e9:.0f}", sp)
    mac("HWRIdentityMax", sci(max(v["identity"]["max_abs_diff"] for d in D_.values() for v in d["levels"].values()) or 1e-16, 0)
        if max(v["identity"]["max_abs_diff"] for d in D_.values() for v in d["levels"].values()) > 0 else "0", sp)
    mac("HWRIdentityTol", sci(pre["design"]["identity_tol"], 0), sp)
    mac("HWROrderSeed", str(pre["design"]["order_seed"]), sp)
    mac("HWRNJobs", str(len(pre["jobs"])), sp)
    mac("HWRNCircJob", str(pre["jobs"][0]["n_circuits"]), sp)
    mac("HWRNCircTotal", str(sum(j["n_circuits"] for j in pre["jobs"])), sp)
    mac("HWRQpuEst", f"{pre['budget']['chosen']['scaled_s']:.0f}", sp)
    jobs = [json.loads(line) for line in (R2 / "jobs.jsonl").read_text().splitlines() if line.strip()]
    sj = rel(R2 / "jobs.jsonl")
    cal = json.loads((X2 / "e1_calibration.json").read_text()) if (X2 / "e1_calibration.json").exists() else None
    used = 0
    for j in jobs:
        k = DEV[j["device"]] + LV["L%d" % j["level"]]
        mac(f"HWRJob{k}", j["job_id"], sj)
        mac(f"HWRJobTime{k}", j["submitted_utc"].replace("T", " ")[:19], sj)
        if j["prereg_commit"][:7] != c[:7]:
            raise SystemExit(f"job {j['job_id']} was not submitted against the run-2 pre-registration")
        if cal:
            q = cal["times"]["run2_usage"][j["job"]]["qpu_charge_time_seconds"]
            used += q
            mac(f"HWRQpuUsed{k}", str(q), rel(X2 / "e1_calibration.json") + " (IBM job metrics)")
    if cal:
        mac("HWRQpuUsed", str(used), rel(X2 / "e1_calibration.json") + " (IBM job metrics)")

    # ---- T1
    t = T["T1_dd_effect"]
    mac("HWRTOneVerdict", t["verdict"], sc)
    mac("HWRTOneMinP", str(TP["T1"]["min_P_off"]), spl)
    mac("HWRTOneAlpha", str(TP["T1"]["alpha"]), spl)
    for d in DEV:
        v = t[d]
        mac(f"HWRTOneD{DEV[d]}", sz(v["mit"]["median_log_ratio"], 3), sc)
        mac(f"HWRTOneRatio{DEV[d]}", f2(v["mit"]["median_ratio"]), sc)
        mac(f"HWRTOneP{DEV[d]}", f2(v["mit"]["p_one_sided"]), sc)
        mac(f"HWRTOneN{DEV[d]}", str(v["mit"]["n"]), sc)
        mac(f"HWRTOneDRaw{DEV[d]}", sz(v["raw"]["median_log_ratio"], 3), sc)
        mac(f"HWRTOnePRaw{DEV[d]}", f2(v["raw"]["p_one_sided"]), sc)
        mac(f"HWRTOneVerdict{DEV[d]}", v["verdict"], sc)
    # ---- T2
    t = T["T2_dd_closes_gap"]
    mac("HWRTTwoVerdict", t["verdict"], sc)
    for d in DEV:
        for L, lv in (("L0", "Lzero"), ("L1", "Lone")):
            for cond in ("off", "on"):
                e = t[d][f"{L}_{cond}"]
                k = f"{DEV[d]}{lv}{CND[cond]}"
                mac(f"HWRTTwoObs{k}", f3(e["mit"]["s_obs"]), sc)
                mac(f"HWRTTwoPred{k}", f3(e["mit"]["s_pred"]), sc)
                mac(f"HWRTTwoLog{k}", f2(e["mit"]["abs_log_obs_over_pred"]), sc)
                mac(f"HWRTTwoObsRaw{k}", f3(e["raw"]["s_obs"]), sc)
                mac(f"HWRTTwoPredRaw{k}", f3(e["raw"]["s_pred"]), sc)
    # ---- T3
    t = T["T3_replication"]
    mac("HWRTThreeVerdict", t["verdict"], sc)
    mac("HWRTThreeMedian", f2(t["mit"]["median_ratio"]), sc)
    mac("HWRTThreeMedianRaw", f2(t["raw"]["median_ratio"]), sc)
    mac("HWRTThreeNRatio", str(t["mit"]["n_ratio"]), sc)
    mac("HWRTThreeN", str(t["mit"]["n"]), sc)
    mac("HWRTThreeRho", f2(t["mit"]["spearman"]), sc)
    mac("HWRTThreeRhoRaw", f2(t["raw"]["spearman"]), sc)
    mac("HWRTThreeLo", str(TP["T3"]["interval"][0]), spl)
    mac("HWRTThreeHi", str(TP["T3"]["interval"][1]), spl)
    mac("HWRTThreeRhoThr", str(TP["T3"]["spearman_threshold"]), spl)
    mac("HWRTThreeMinP", str(TP["T3"]["min_P_run1"]), spl)
    mac("HWRSessionFactor", f"{t['mit']['median_ratio']:.1f}", sc + " (T3 median ratio, one decimal)")
    # ---- T4 / T5
    t4, t5 = T["T4_ranking"], T["T5_band_share"]
    mac("HWRTFourVerdict", t4["verdict"], sc)
    mac("HWRTFourThr", str(TP["T4"]["threshold"]), spl)
    mac("HWRTFiveVerdict", t5["verdict"], sc)
    mac("HWRTFiveThr", str(TP["T5"]["threshold"]), spl)
    taus, r2s = [], []
    for d in DEV:
        for cond in ("off", "on"):
            key = f"{d}_{cond}"
            mac(f"HWRTFiveRtwo{DEV[d]}{CND[cond]}", f3(t5[key]["pooled"]["R2"]), sc)
            mac(f"HWRTFiveRtwoRaw{DEV[d]}{CND[cond]}", f3(t5[key]["pooled"]["R2_raw"]), sc)
            mac(f"HWRTFivePred{DEV[d]}{CND[cond]}", f3(t5[key]["pooled"]["predicted"]), sc)
            for L, lv in (("L0", "Lzero"), ("L1", "Lone")):
                k = f"{DEV[d]}{CND[cond]}{lv}"
                mac(f"HWRTFourTau{k}", f2(t4[key][L]["mit"]["tau"]), sc)
                mac(f"HWRTFourP{k}", f3(t4[key][L]["mit"]["p_one_sided"]), sc)
                taus.append(t4[key][L]["mit"]["tau"])
                r2s.append(t5[key][L]["R2"])
    mac("HWRTauMin", f2(min(taus)), sc)
    mac("HWRTauMax", f2(max(taus)), sc)
    mac("HWRNCells", str(len(taus)), sc)
    pooled = [t5[f"{d}_{cond}"]["pooled"]["R2"] for d in DEV for cond in ("off", "on")]
    mac("HWRBSPooledPctMin", f"{100 * min(pooled):.0f}", sc + " (pooled R^2, 4 device x condition fits)")
    mac("HWRBSPooledPctMax", f"{100 * max(pooled):.0f}", sc + " (pooled R^2, 4 device x condition fits)")
    mac("HWRBSPctMin", f"{100 * min(r2s):.0f}", sc + " (per-level R^2, 8 cells)")
    mac("HWRBSPctMax", f"{100 * max(r2s):.0f}", sc + " (per-level R^2, 8 cells)")
    # ---- T6
    t = T["T6_cross_device"]
    mac("HWRTSixVerdict", t["verdict"], sc)
    mac("HWRTSixRho", f2(t["mit"]["spearman"]), sc)
    mac("HWRTSixRhoRaw", f2(t["raw"]["spearman"]), sc)

    # ---- exploratory (h14)
    if not (X2 / "e1_session.json").exists():
        return
    e1 = json.loads((X2 / "e1_session.json").read_text())
    s1 = rel(X2 / "e1_session.json")
    o = e1["observed"]
    mac("HWRXSessIQRLo", f2(o["q25"]), s1)
    mac("HWRXSessIQRHi", f2(o["q75"]), s1)
    mac("HWRXSessMin", f2(o["min"]), s1)
    mac("HWRXSessMax", f2(o["max"]), s1)
    mac("HWRXSessAbovePct", f"{100 * o['frac_above_1']:.0f}", s1)
    mac("HWRXSessLzero", f2(o["per_level"]["L0"]), s1)
    mac("HWRXSessLone", f2(o["per_level"]["L1"]), s1)
    mac("HWRSessionFactorLzero", f"{o['per_level']['L0']:.1f}", s1 + " (L0 median ratio, one decimal)")
    preds = [v for L in e1["models"].values() for v in L["predicted_P_ratio_run2_over_run1"].values()]
    mac("HWRXCalPredMin", f2(min(preds)), s1)
    mac("HWRXCalPredMax", f2(max(preds)), s1)
    mac("HWRXCalExplains", "yes" if e1["calibration_explains"] else "no", s1)
    for L, lv in (("L0", "Lzero"), ("L1", "Lone")):
        m = e1["models"][L]
        for k, name in (("s_gate_readout_mit", "Sgr"), ("s_extended_mit", "Sext")):
            mac(f"HWRXCalPred{name}{lv}", f2(m["predicted_P_ratio_run2_over_run1"][k]), s1)
        for q, name, fmt in (("cz_error", "Cz", lambda x: sci(x, 2)), ("readout_error", "Ro", lambda x: sci(x, 2)),
                             ("T1_us", "Tone", lambda x: f"{x:.0f}"), ("T2_us", "Ttwo", lambda x: f"{x:.0f}")):
            dd = m["drift"][q]
            mac(f"HWRXDrift{name}One{lv}", fmt(dd["median_run1"]), s1)
            mac(f"HWRXDrift{name}Two{lv}", fmt(dd["median_run2"]), s1)
            mac(f"HWRXDrift{name}RMin{lv}", f2(dd["min_ratio"]), s1)
            mac(f"HWRXDrift{name}RMax{lv}", f2(dd["max_ratio"]), s1)
    mac("HWRXRunOneUTC", e1["models"]["L0"]["run1_utc"].replace("T", " ")[:16], s1)
    mac("HWRXRunTwoUTC", e1["models"]["L0"]["run2_utc"].replace("T", " ")[:16], s1)
    import datetime as _dt

    gap = (_dt.datetime.fromisoformat(e1["models"]["L0"]["run2_utc"]) - _dt.datetime.fromisoformat(e1["models"]["L0"]["run1_utc"]))
    mac("HWRDaysApart", f"{gap.total_seconds() / 86400:.0f}", s1 + " (kingston L0 execution start, run 2 - run 1, days)")
    e2 = json.loads((X2 / "e2_simple_model.json").read_text())
    s2 = rel(X2 / "e2_simple_model.json")
    mac("HWRXSimpleSMin", f2(e2["mit_ratio_min"]), s2)
    mac("HWRXSimpleSMax", f2(e2["mit_ratio_max"]), s2)
    mac("HWRXSimpleSMed", f2(e2["mit_ratio_median"]), s2)
    t3s = e2["run1_test3_statistic"]
    mac("HWRXOverMin", f2(min(v["median_pred_over_obs"] for v in t3s.values())), s2)
    mac("HWRXOverMax", f2(max(v["median_pred_over_obs"] for v in t3s.values())), s2)
    mac("HWRXOverKingOff", f2(t3s["ibm_kingston|off"]["median_pred_over_obs"]), s2)
    mac("HWRXOverN", str(t3s["ibm_kingston|off"]["n"]), s2)
    for d in DEV:
        for cond in ("off", "on"):
            if (d, cond) != ("ibm_kingston", "off"):
                mac(f"HWRXOver{DEV[d]}{CND[cond]}", f2(t3s[f"{d}|{cond}"]["median_pred_over_obs"]), s2)
    e3 = json.loads((X2 / "e3_summary.json").read_text())
    s3 = rel(X2 / "e3_summary.json")
    for scope, name in (("ibm_kingston", "King"), ("ibm_fez", "Fez"), ("pooled", "Pool")):
        mac(f"HWRXIdleRho{name}", sz(e3[scope]["idle_fraction"]["rho"], 2), s3)
        mac(f"HWRXIdleP{name}", f2(e3[scope]["idle_fraction"]["p"]), s3)
        mac(f"HWRXPulseRho{name}", sz(e3[scope]["dd_pulses"]["rho"], 2), s3)
        mac(f"HWRXPulseP{name}", f2(e3[scope]["dd_pulses"]["p"]), s3)
        mac(f"HWRXDDN{name}", str(e3[scope]["idle_fraction"]["n"]), s3)
    mac("HWRXIdleFracMin", f2(e3["pooled"]["idle_fraction_range"][0]), s3)
    mac("HWRXIdleFracMax", f2(e3["pooled"]["idle_fraction_range"][1]), s3)
    e5 = json.loads((X2 / "e5_summary.json").read_text())
    s5 = rel(X2 / "e5_summary.json")
    mac("HWRXAboveF", str(e5["F"]["above"]), s5)
    mac("HWRXAboveCells", str(e5["F"]["cells"]), s5)
    mac("HWRXAboveFRunOne", str(e5["F"]["by_run"]["run1"]), s5)
    mac("HWRXAboveFRunTwo", str(e5["F"]["by_run"]["run2"]), s5)
    others = {a: v["above"] for a, v in e5.items() if a != "F"}
    mac("HWRXAboveOthersMax", str(max(others.values())), s5)
    mac("HWRXAboveOthersTotal", str(sum(others.values())), s5)
    mac("HWRXAboveOthersList", ", ".join(f"{a} {v}" for a, v in others.items()), s5)

    # robustness table (E4)
    rob = rows(X2 / "e4_robustness.csv")
    body = []
    for r in rob:
        body.append([r["run"], r["device"].replace("ibm_", ""), r["condition"], r["level"], f2(float(r["tau"])),
                     f3(float(r["p"])), f3(float(r["R2"])), f3(float(r["R2_pooled"]))])
    TABLE_SOURCES["hwrobust"] = [table("hwrobust", "cllcrrrr", ["Run", "Device", "DD", "Level", r"$\tau$", "$p$",
                                                                  "$R^2$ (level)", "$R^2$ (pooled)"], body, midrules=(2,)),
                                 rel(X2 / "e4_robustness.csv"), rel(HW / "hw_comparison.json"), sc]


def main(comp_path=HW / "hw_comparison.json", results_csv=HW / "hw_results.csv", out_tex=PL / "numbers_hw.tex",
         figdir=FIGS):
    TABLES.mkdir(parents=True, exist_ok=True)
    ported_generalisation()
    noise_section()
    protocol_section()
    complete = False
    if Path(comp_path).exists():
        comp = json.loads(Path(comp_path).read_text())
        complete = {"L0", "L1"} <= {lv["level"] for lv in comp.get("levels", [])}
    if complete:
        results_section(comp_path, results_csv, figdir)
        headline_section(comp_path)
        if Path(comp_path).resolve() == (HW / "hw_comparison.json").resolve():
            exploratory_section()
        mac("HWResultsComplete", "1", rel(comp_path))
        if Path(comp_path).resolve() == (HW / "hw_comparison.json").resolve():
            run2_section()
    else:
        for k, what in RESULT_MACROS.items():
            todo(k, what)
        mac("HWResultsComplete", "0", "results/hardware/hw_comparison.json absent or incomplete")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    lines = ["% AUTO-GENERATED by scripts/paper_long_numbers.py -- do not edit by hand.",
             f"% {len(M)} macros; source commit {sha} (plus any uncommitted result files).", ""]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, (v, _) in sorted(M.items())]
    Path(out_tex).write_text("\n".join(lines) + "\n", encoding="utf-8")
    src_lines = [f"{k}\t{v}\t{s}" for k, (v, s) in sorted(M.items())]
    src_lines += [f"[table] {t}\t\t{', '.join(s)}" for t, s in sorted(TABLE_SOURCES.items())]
    (Path(out_tex).parent / "numbers_hw_sources.txt").write_text("\n".join(src_lines) + "\n", encoding="utf-8")
    print(f"wrote {out_tex} ({len(M)} macros); hardware results {'COMPLETE' if complete else 'MISSING (todo placeholders)'}")
    for line in src_lines:
        print("  " + line)


if __name__ == "__main__":
    main()
