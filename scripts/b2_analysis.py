"""Benchmark step 2: pre-registered analysis of results/benchmark10/runs.jsonl.
Every test, threshold and verdict string below is fixed in
results/benchmark10/preregistration.json (this file is hashed there).

P = p_ground_K1024: exact probability that the best of 1024 samples is a QUBO
ground state. Band-share model ("ov + m_e05"): P = sigmoid(b0 + b1 log10 ov +
b2 log10 m_e05), ov = initial ground-state overlap, m_e05 = initial mass on states
within 5% of the spectral range of E_min (scripts/s8_mass.py, unchanged).

PRIMARY  the Haryana L2 fit (s8_mass_phase1.json, p = 1, 'ov + m_e05', coefficients
         unchanged) applied to every held-out benchmark run at p = 1 with overlap0 > 0.
         R^2 = 1 - RSS / TSS. CONFIRMED if R^2 >= 0.7, else NOT CONFIRMED.
S1       refit of the same model on the same runs: R^2 >= 0.8 -> MET, else NOT MET.
S2       band mass adds to overlap: Gaussian likelihood ratio of the least-squares fits
         'ov' vs 'ov + m_e05' on the same runs, LR = n ln(RSS_ov / RSS_band), chi^2(1);
         p < 0.01 -> MET, else NOT MET.
S3       C-milp vs D at eps = 0.1: per scenario, mean P over seeds 0-2 and p = 1, 2, 3;
         one value per structural group (GL: exact ground state + LP pin pattern, fixed
         in the pre-registration); mean difference C-milp - D with 95% t interval over
         groups. Lower bound > 0 -> MET; upper bound < 0 -> NOT MET (D better); else
         NOT MET (interval includes 0). Fewer than 3 groups -> NOT TESTABLE.
W        wrong pins at eps = 0.1, among the arms that pin bits (C-milp, D, F; A and E
         pin none): per (scenario, p), mean P over seeds of each arm; d = mean over arms
         with >= 3 wrong pins - mean over arms with 0 wrong pins, where both exist;
         d averaged over p per scenario, then one value per GL group, 95% t interval.
         Upper bound < 0 -> CONFIRMED; else NOT CONFIRMED. Fewer than 3 groups with
         both kinds of arm -> NOT TESTABLE.
Everything else printed under EXPLORATORY is exploratory.

    python scripts/b2_analysis.py
Writes results/benchmark10/analysis.json and analysis.txt.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import b1_run as B  # noqa: E402
import s8_mass as M  # noqa: E402

OUT = B.OUT
FEAT = OUT / "features.json"
Y = "p_ground_K1024"


def features(recs):
    from qguc.fastsim import probabilities, uniform_state
    from qguc.warmstart import regularise, warm_initial_state

    cache = {tuple(json.loads(k)): v for k, v in json.loads(FEAT.read_text()).items()} if FEAT.exists() else {}
    need = sorted({(r["arm"], r["eps"], r["scenario"], r["seed"] if r["arm"] == "E" else -1) for r in recs}
                  - set(cache))
    for i, (a, e, s, sd) in enumerate(need):
        pb = B.get_problem(s)
        arm = B.arm(a)
        psi = uniform_state(pb.n) if arm.c_source is None else \
            warm_initial_state(regularise(arm.c_source(pb, max(sd, 0), e).c, e))
        cache[(a, e, s, sd)] = M.features(probabilities(psi), pb.table, pb.ev)
        if (i + 1) % 50 == 0:
            print(f"  features {i + 1}/{len(need)}", flush=True)
    FEAT.write_text(json.dumps({json.dumps(list(k)): v for k, v in cache.items()}))
    for r in recs:
        f = cache[(r["arm"], r["eps"], r["scenario"], r["seed"] if r["arm"] == "E" else -1)]
        assert abs(f["overlap0"] - r["overlap0"]) <= 1e-5 * max(r["overlap0"], 1e-30) + 1e-12, (r, f["overlap0"])
        r.update({k: v for k, v in f.items() if k != "overlap0"})


def tint(v):
    v = np.asarray(v, float)
    n = v.size
    m = float(v.mean())
    half = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return dict(n=n, mean=m, lo=m - half, hi=m + half)


def by_group(vals: dict, gmap: dict) -> dict:
    out = {}
    for s, v in vals.items():
        out.setdefault(gmap[s], []).append(v)
    return {g: float(np.mean(v)) for g, v in out.items()}


def main():
    pre = json.loads(B.PREREG.read_text())
    gmap = {int(s): g for s, g in pre["structural_groups_GL"].items()}
    tk = B.tasks()
    recs = [r for r in B.load() if (r["arm"], r["eps"], r["scenario"], r["seed"], r["p"]) in tk]
    missing = len(tk) - len({(r["arm"], r["eps"], r["scenario"], r["seed"], r["p"]) for r in recs})
    features(recs)
    lines, res = [], dict(n_runs=len(recs), missing=missing)

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"{len(recs)} runs ({missing} of the pre-registered tasks missing); held-out scenarios "
        f"{len({r['scenario'] for r in recs})}; GL groups {len(set(gmap.values()))}")

    # ---------------- primary, S1, S2 (p = 1) ----------------
    rs = [r for r in recs if r["p"] == 1 and r["overlap0"] > 0]
    y = np.array([r[Y] for r in rs])
    arm = np.array([r["arm"] for r in rs])
    tss = float(((y - y.mean()) ** 2).sum())
    ov = np.log10([r["overlap0"] for r in rs])
    me5 = np.log10(np.maximum([r["m_e05"] for r in rs], 1e-300))
    X = np.column_stack([np.ones(len(y)), ov, me5])
    b_h = np.array(pre["primary"]["coefficients"])
    resid = y - M.sigmoid(X @ b_h)
    r2_tr = float(1 - resid @ resid / tss)
    v_primary = "CONFIRMED" if r2_tr >= pre["primary"]["threshold_r2"] else "NOT CONFIRMED"
    b_ov_h = np.array(pre["reported"]["overlap_only_coefficients"])
    res_ov_h = y - M.sigmoid(X[:, :2] @ b_ov_h)
    r2_ov_tr = float(1 - res_ov_h @ res_ov_h / tss)
    arms = sorted(set(arm))
    res["primary"] = dict(n=len(y), n_excluded_zero_overlap=sum(1 for r in recs if r["p"] == 1) - len(y),
                          r2=r2_tr, verdict=v_primary, coef=b_h.tolist(),
                          resid_by_arm={a: float(resid[arm == a].mean()) for a in arms},
                          mae=float(np.abs(resid).mean()), overlap_only_transfer_r2=r2_ov_tr)
    say(f"\nPRIMARY: Haryana L2 band-share fit {np.round(b_h, 3).tolist()} applied unchanged to {len(y)} held-out "
        f"runs at p = 1: R^2 = {r2_tr:.3f} (threshold {pre['primary']['threshold_r2']}) -> {v_primary}")
    say(f"  mean |error| {np.abs(resid).mean():.3f}; observed - predicted by arm: "
        + ", ".join(f"{a} {resid[arm == a].mean():+.3f}" for a in arms))
    say(f"  (reported) Haryana overlap-only fit applied unchanged: R^2 = {r2_ov_tr:.3f}")

    b_r, rss_b, _ = M.fit(X, y)
    b_o, rss_o, _ = M.fit(X[:, :2], y)
    r2_r = 1 - rss_b / tss
    v_s1 = "MET" if r2_r >= pre["secondary"]["S1"]["threshold_r2"] else "NOT MET"
    lr = len(y) * np.log(rss_o / rss_b)
    p_lr = float(stats.chi2.sf(lr, 1))
    v_s2 = "MET" if p_lr < pre["secondary"]["S2"]["alpha"] else "NOT MET"
    res["S1"] = dict(r2=float(r2_r), coef=b_r.tolist(), verdict=v_s1)
    res["S2"] = dict(lr=float(lr), p=p_lr, rss_ov=rss_o, rss_band=rss_b, r2_ov=float(1 - rss_o / tss),
                     coef_ov=b_o.tolist(), verdict=v_s2)
    say(f"S1: refit on the benchmark, R^2 = {r2_r:.3f} (coef {np.round(b_r, 3).tolist()}; threshold "
        f"{pre['secondary']['S1']['threshold_r2']}) -> {v_s1}")
    say(f"S2: overlap alone R^2 = {1 - rss_o / tss:.3f}; + band mass R^2 = {r2_r:.3f}; LR = {lr:.1f}, "
        f"p = {p_lr:.2e} (alpha {pre['secondary']['S2']['alpha']}) -> {v_s2}")

    # ---------------- S3: C-milp vs D ----------------
    main_ = [r for r in recs if r["eps"] == B.MAIN_EPS]

    def scen_mean(a, ps=B.MAIN_P):
        out = {}
        for r in main_:
            if r["arm"] == a and r["p"] in ps:
                out.setdefault(r["scenario"], []).append(r[Y])
        return {s: float(np.mean(v)) for s, v in out.items()}

    cm, d = scen_mean("C-milp"), scen_mean("D")
    common = sorted(set(cm) & set(d))
    diff_s = {s: cm[s] - d[s] for s in common}
    g = tint(list(by_group(diff_s, gmap).values()))
    if g["n"] < 3:
        v_s3 = "NOT TESTABLE"
    else:
        v_s3 = "MET" if g["lo"] > 0 else "NOT MET"
    sc = tint(list(diff_s.values()))
    res["S3"] = dict(group=g, scenario=sc, verdict=v_s3, direction="C-milp better" if g["mean"] > 0 else "D better",
                     wtl_scen=[int(sum(v > 1e-12 for v in diff_s.values())),
                               int(sum(abs(v) <= 1e-12 for v in diff_s.values())),
                               int(sum(v < -1e-12 for v in diff_s.values()))])
    say(f"S3: C-milp - D in P (eps 0.1, mean over seeds and p = 1-3): {g['n']} GL groups, {g['mean']:+.3f} "
        f"[{g['lo']:+.3f}, {g['hi']:+.3f}] -> {v_s3}; scenario level ({sc['n']}): {sc['mean']:+.3f} "
        f"[{sc['lo']:+.3f}, {sc['hi']:+.3f}], C-milp better/tie/worse {res['S3']['wtl_scen']}")

    # ---------------- W: wrong pins ----------------
    pin_arms = ("C-milp", "D", "F")
    cell = {}
    for r in main_:
        if r["arm"] in pin_arms:
            cell.setdefault((r["scenario"], r["p"], r["arm"]), []).append((r[Y], r["n_pinned_wrong"]))
    dsp = {}
    for (s, p, a), v in cell.items():
        P = float(np.mean([x[0] for x in v]))
        w = {x[1] for x in v}
        assert len(w) == 1, (s, p, a, w)  # c of C-milp, D, F does not depend on the seed
        dsp.setdefault((s, p), []).append((a, P, w.pop()))
    d_s = {}
    for (s, p), lst in dsp.items():
        hi = [P for a, P, w in lst if w >= 3]
        zero = [P for a, P, w in lst if w == 0]
        if hi and zero:
            d_s.setdefault(s, []).append(np.mean(hi) - np.mean(zero))
    d_s = {s: float(np.mean(v)) for s, v in d_s.items()}
    gw = tint(list(by_group(d_s, gmap).values())) if d_s else dict(n=0, mean=float("nan"), lo=float("nan"),
                                                                    hi=float("nan"))
    if gw["n"] < 3:
        v_w = "NOT TESTABLE"
    else:
        v_w = "CONFIRMED" if gw["hi"] < 0 else "NOT CONFIRMED"
    res["W"] = dict(group=gw, n_scenarios=len(d_s), scenario=tint(list(d_s.values())) if len(d_s) > 1 else None,
                    verdict=v_w)
    say(f"W: P(arms with >= 3 wrong pins) - P(arms with 0), same scenario: {len(d_s)} scenarios, {gw['n']} GL "
        f"groups, {gw['mean']:+.3f} [{gw['lo']:+.3f}, {gw['hi']:+.3f}] -> {v_w}")

    # ---------------- reported without threshold ----------------
    say("\nREPORTED (pre-registered, no threshold): Haryana fits per depth (s8_mass_phase2.json) at eps = 0.1:")
    res["per_depth"] = {}
    for p in B.MAIN_P:
        rr = [r for r in main_ if r["p"] == p and r["overlap0"] > 0]
        yy = np.array([r[Y] for r in rr])
        XX = np.column_stack([np.ones(len(yy)), np.log10([r["overlap0"] for r in rr]),
                              np.log10(np.maximum([r["m_e05"] for r in rr], 1e-300))])
        bb = np.array(pre["reported"]["phase2_coefficients"][str(p)])
        e = yy - M.sigmoid(XX @ bb)
        r2 = float(1 - e @ e / ((yy - yy.mean()) ** 2).sum())
        res["per_depth"][p] = dict(n=len(yy), r2=r2)
        say(f"  p = {p}: {len(yy)} runs, R^2 = {r2:.3f}")

    # ---------------- exploratory ----------------
    say("\nEXPLORATORY")
    say("  mean P (over held-out scenarios and seeds) at eps = 0.1:")
    res["mean_P"] = {}
    for a in B.MAIN_ARMS:
        row = {p: float(np.mean([r[Y] for r in main_ if r["arm"] == a and r["p"] == p])) for p in B.MAIN_P}
        res["mean_P"][a] = row
        say(f"    {a:>7}: " + "  ".join(f"p{p} {v:.3f}" for p, v in row.items()))
    say("  mean final gain g at eps = 0.1:")
    for a in B.MAIN_ARMS:
        say(f"    {a:>7}: " + "  ".join(
            f"p{p} {np.mean([r['g_final'] for r in main_ if r['arm'] == a and r['p'] == p]):.3f}" for p in B.MAIN_P))
    say("  eps sweep, p = 1, mean P:")
    res["eps_sweep"] = {}
    for a in B.SWEEP_ARMS:
        row = {e: float(np.mean([r[Y] for r in recs if r["arm"] == a and r["p"] == 1 and r["eps"] == e]))
               for e in B.EPS}
        res["eps_sweep"][a] = row
        say(f"    {a:>7}: " + "  ".join(f"{e:g}:{v:.3f}" for e, v in row.items()))
    say("  wrong pins per arm (held-out scenarios): " + ", ".join(
        f"{a} mean {np.mean([r['n_pinned_wrong'] for r in main_ if r['arm'] == a and r['p'] == 1]):.2f}"
        for a in pin_arms))
    say("  S3 per depth (scenario level): " + "; ".join(
        f"p{p} {tint([scen_mean('C-milp', (p,))[s] - scen_mean('D', (p,))[s] for s in common])['mean']:+.3f}"
        for p in B.MAIN_P))
    res["mean_initial_features"] = {}
    for a in arms:
        m = arm == a
        res["mean_initial_features"][a] = dict(log10_ov=float(ov[m].mean()), log10_me05=float(me5[m].mean()),
                                               P=float(y[m].mean()))
    say("  mean initial features at p = 1 by arm: " + "; ".join(
        f"{a} ov {v['log10_ov']:.2f} m_e05 {v['log10_me05']:.2f} P {v['P']:.3f}"
        for a, v in res["mean_initial_features"].items()))
    log = OUT / "run_log.json"
    if log.exists():
        res["run_wall_s"] = float(sum(h["wall_s"] for h in json.loads(log.read_text())))
        say(f"  run wall time {res['run_wall_s'] / 3600:.2f} h")
    res["cpu_s_total"] = float(sum(r["total_s"] for r in recs))
    say(f"  summed per-run time {res['cpu_s_total'] / 3600:.1f} CPU-h")
    (OUT / "analysis.txt").write_text("\n".join(lines) + "\n")
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
