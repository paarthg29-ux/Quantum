"""Retrieve and analyse the hardware jobs listed in results/hardware/jobs.jsonl. Safe to re-run.

1. For every job: if results/hardware/raw/<job_id>.json exists it is used as is
   (never re-fetched or overwritten); otherwise the job is fetched and, once
   DONE, its raw counts are saved there with the submission manifest.
   Jobs that are not finished are reported and skipped.
2. Tensored readout mitigation per level, from that job's cal0 / cal1
   circuits: for physical qubit q, M_q = [[1 - p(1|0), p(0|1)], [p(1|0), 1 - p(0|1)]]
   (columns: prepared 0 / 1). A main circuit's virtual qubit j was measured on
   physical qubit measured[j], so its distribution (in our state numbering,
   qguc.hardware.build.counts_to_probs) is corrected by applying M^{-1} of
   that qubit along bit j; negative entries are clipped to 0 and the vector
   renormalised.
3. Per circuit, raw and mitigated: per-shot P_opt (mass on the exact ground
   state(s)), best-of-1024, approximation ratio, implied s_eff =
   (P_opt - u) / (P_ideal - u). Per level: arm ranking by mean P_opt and its
   Kendall tau / Spearman rho against the pre-registered ranking. Band-share
   R^2 (logistic LS of P_opt on log10(overlap0 / m_e05)), raw and mitigated,
   against the pre-registered R^2.
4. Evaluates the six pre-registered tests of results/hardware/analysis_plan.json
   (pass/fail decided on mitigated per-shot P_opt, raw alongside) and prints
   one verdict line per test.
5. Writes results/hardware/hw_results.csv and hw_comparison.json.

    python scripts/h6_retrieve.py
"""

import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402
from h2_noise_prediction import logistic_r2  # noqa: E402

PREREG = H.OUT / "preregistration.json"
PLAN = H.OUT / "analysis_plan.json"
JOBS = H.OUT / "jobs.jsonl"
RAW = H.OUT / "raw"
K = 1024


def fetch(svc, rec):
    path = RAW / f"{rec['job_id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    job = svc.job(rec["job_id"])
    status = job.status()
    status = getattr(status, "name", str(status))
    if status != "DONE":
        print(f"  job {rec['job_id']} (L{rec['level']}): {status}; skipped")
        return None
    res = job.result()
    pubs = []
    for i, man in enumerate(rec["pubs"]):
        pubs.append(dict(**man, counts=res[i].data.meas.get_counts()))
    usage = None
    try:
        usage = job.usage()
    except Exception:  # noqa: BLE001  (usage metadata is optional)
        pass
    doc = dict(job=rec, pubs=pubs, qpu_usage_s=usage)
    RAW.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    print(f"  job {rec['job_id']} (L{rec['level']}): DONE, raw counts -> {path.relative_to(H.ROOT)}")
    return doc


def confusion(cal0, cal1, m):
    """Per clbit i: (p(1|0), p(0|1)) from all-0 / all-1 counts. Qiskit keys print clbit 0 rightmost."""
    def ones(counts):
        tot = sum(counts.values())
        return np.array([sum(v for k, v in counts.items() if k.replace(" ", "")[::-1][i] == "1") / tot for i in range(m)])

    return ones(cal0), 1.0 - ones(cal1)


def mitigate(p, p10, p01):
    """Apply prod_j M_j^{-1} to p (length 2^n, bit j = qubit j); clip and renormalise."""
    n = len(p10)
    v = p.reshape((2,) * n)  # C order: axis a holds bit n - 1 - a
    for j in range(n):
        M = np.array([[1 - p10[j], p01[j]], [p10[j], 1 - p01[j]]])
        v = np.moveaxis(np.tensordot(np.linalg.inv(M), v, axes=([1], [n - 1 - j])), 0, n - 1 - j)
    q = np.clip(v.reshape(-1), 0, None)
    return q / q.sum()


def metrics(p, pb, ideal_P1):
    ev = pb.ev
    u = len(ev.ground) / 2 ** pb.n
    P1 = float(p[ev.ground].sum())
    return dict(P1=P1, P1024=1 - (1 - P1) ** K, ratio=float(ev.ratio(p @ ev.E)),
                s_eff=(P1 - u) / (ideal_P1 - u) if ideal_P1 > u else float("nan"))


def _tau(a, b):
    """Kendall tau-a (no ties expected among 7 continuous values)."""
    n = len(a)
    s = sum(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) for i in range(n) for j in range(i + 1, n))
    return float(s / (n * (n - 1) / 2))


def _sig(p, n):
    return np.sqrt(max(p, 0.0) * (1 - p) / n)


def evaluate_plan(rows, pre, x):
    """The six tests of results/hardware/analysis_plan.json; pass/fail on mitigated P_opt, raw alongside."""
    plan = json.loads(PLAN.read_text())
    T = {t["id"]: t for t in plan["tests"]}
    N = plan["metrics"]["shots"]
    git = lambda *a: subprocess.run(["git", *a, "--", str(PLAN)], cwd=H.ROOT, capture_output=True, text=True)
    commit = git("log", "-1", "--format=%h").stdout.strip()
    dirty = git("diff", "--quiet", "HEAD").returncode != 0
    print(f"\n=== pre-registered analysis plan ({PLAN.name} @ {commit or 'UNCOMMITTED'}"
          f"{', MODIFIED since commit' if commit and dirty else ''}) ===")
    levels = sorted({r["level"] for r in rows})
    all_levels = pre["plan"]["levels"]
    by = {(r["level"], r["arm"], r["scenario"]): r for r in rows}
    out = dict(plan_commit=commit, plan_modified=dirty, levels_with_data=levels, tests={})

    # 1. ranking
    t, res = T[1], {}
    for tag in ("mit", "raw"):
        per = {}
        for L in levels:
            pm = pre["predictions"]["ranking"][L]["mean_predicted_P1"]
            arms = list(pm)
            pv = np.array([pm[a] for a in arms])
            ov = np.array([np.mean([r[f"{tag}_P1"] for r in rows if r["level"] == L and r["arm"] == a]) for a in arms])
            tau = _tau(pv, ov)
            perms = [_tau(pv, np.array(q)) for q in itertools.permutations(ov)]
            per[L] = dict(tau=tau, p_one_sided=float(np.mean([v >= tau - 1e-12 for v in perms])))
        res[tag] = per
    hits = sum(res["mit"][L]["tau"] >= t["threshold"] for L in levels)
    verdict = ("INCOMPLETE" if len(levels) < len(all_levels) else
               "CONFIRMED" if hits == len(all_levels) else "PARTIAL" if hits >= 1 else "NOT CONFIRMED")
    out["tests"]["1_ranking"] = dict(verdict=verdict, **res)
    print(f"1 ranking:        {verdict:13s} " + "; ".join(
        f"{L} tau {res['mit'][L]['tau']:+.2f} (p {res['mit'][L]['p_one_sided']:.3f}; raw {res['raw'][L]['tau']:+.2f})"
        for L in levels) + f"  [rule: tau >= {t['threshold']} at both levels]")

    # 2. learned vs baseline
    t, cells = T[2], []
    for L in levels:
        for sc in sorted({r["scenario"] for r in rows if r["level"] == L}):
            c = by[(L, "C-milp", sc)]
            zs = {}
            for X in ("E", "F", "A"):
                o = by[(L, X, sc)]
                zs[X] = {tag: float((c[f"{tag}_P1"] - o[f"{tag}_P1"]) /
                                    np.hypot(_sig(c[f"{tag}_P1"], N), _sig(o[f"{tag}_P1"], N))) for tag in ("mit", "raw")}
            cells.append(dict(level=L, scenario=sc, z=zs, passed=all(zs[X]["mit"] >= t["z"] for X in zs),
                              passed_raw=all(zs[X]["raw"] >= t["z"] for X in zs)))
    npass = sum(c["passed"] for c in cells)
    verdict = ("INCOMPLETE" if len(cells) < t["cells"] else "CONFIRMED" if npass == t["cells"] else "NOT CONFIRMED")
    out["tests"]["2_learned_vs_baseline"] = dict(verdict=verdict, cells_passed=npass, cells=cells,
                                                 cells_passed_raw=sum(c["passed_raw"] for c in cells))
    print(f"2 C-milp > E,F,A: {verdict:13s} {npass}/{len(cells)} cells at {t['z']:.0f} sigma "
          f"(raw {out['tests']['2_learned_vs_baseline']['cells_passed_raw']}/{len(cells)}); min z per cell: "
          + ", ".join(f"{c['level']} s{c['scenario']} {min(v['mit'] for v in c['z'].values()):+.1f}" for c in cells))

    # 3. magnitude
    t = T[3]
    inc = [r for r in rows if r["predicted_P1"] >= t["min_predicted"]]
    ratios = [dict(level=r["level"], arm=r["arm"], scenario=r["scenario"], mit=r["mit_P1"] / r["predicted_mit_P1"],
                   raw=r["raw_P1"] / r["predicted_P1"]) for r in inc]
    med = float(np.median([q["mit"] for q in ratios])) if ratios else float("nan")
    med_raw = float(np.median([q["raw"] for q in ratios])) if ratios else float("nan")
    lo, hi = t["interval"]
    verdict = ("INCOMPLETE" if len(levels) < len(all_levels) else
               "CONFIRMED" if lo <= med <= hi else "NOT CONFIRMED")
    out["tests"]["3_magnitude"] = dict(verdict=verdict, median_ratio=med, median_ratio_raw=med_raw, ratios=ratios)
    print(f"3 magnitude:      {verdict:13s} median observed/predicted {med:.2f} (raw {med_raw:.2f}) over "
          f"{len(ratios)} circuits with predicted P_opt >= {t['min_predicted']}  [rule: in [{lo}, {hi}]]")
    for q in ratios:
        print(f"      {q['level']} {q['arm']:>8} s{q['scenario']:<3d} mitigated {q['mit']:.2f}  raw {q['raw']:.2f}")

    # 4. resolvability
    t, comps = T[4], []
    for d in pre["predictions"]["detectability_vs_E"]:
        L = f"L{d['level']}"
        if L not in levels:
            continue
        o, e = by[(L, d["arm"], d["scenario"])], by[(L, "E", d["scenario"])]
        obs = {tag: bool(abs(o[f"{tag}_P1"] - e[f"{tag}_P1"]) >=
                         t["z"] * np.hypot(_sig(o[f"{tag}_P1"], N), _sig(e[f"{tag}_P1"], N))) for tag in ("mit", "raw")}
        comps.append(dict(level=L, arm=d["arm"], scenario=d["scenario"], predicted=bool(d["detectable"]),
                          observed=obs["mit"], observed_raw=obs["raw"]))
    cm = {f"pred_{a}_obs_{b}": sum(c["predicted"] == (a == "yes") and c["observed"] == (b == "yes") for c in comps)
          for a in ("yes", "no") for b in ("yes", "no")}
    acc = (cm["pred_yes_obs_yes"] + cm["pred_no_obs_no"]) / len(comps) if comps else float("nan")
    acc_raw = float(np.mean([c["predicted"] == c["observed_raw"] for c in comps])) if comps else float("nan")
    verdict = "INCOMPLETE" if len(comps) < 36 else "REPORTED"
    out["tests"]["4_resolvability"] = dict(verdict=verdict, confusion=cm, accuracy=acc, accuracy_raw=acc_raw,
                                           comparisons=comps)
    print(f"4 resolvability:  {verdict:13s} accuracy {acc:.2f} (raw {acc_raw:.2f}) over {len(comps)} comparisons; "
          f"predicted yes: observed yes {cm['pred_yes_obs_yes']}, no {cm['pred_yes_obs_no']}; "
          f"predicted no: observed yes {cm['pred_no_obs_yes']}, no {cm['pred_no_obs_no']}  [report-only]")

    # 5. band share
    t = T[5]
    r2 = {tag: logistic_r2(x, np.array([r[f"{tag}_P1"] for r in rows]))[0] for tag in ("mit", "raw")}
    verdict = ("INCOMPLETE" if len(rows) < 42 else "CONFIRMED" if r2["mit"] >= t["threshold"] else "NOT CONFIRMED")
    out["tests"]["5_band_share"] = dict(verdict=verdict, R2=r2["mit"], R2_raw=r2["raw"], predicted=t["predicted"],
                                        points=len(rows))
    print(f"5 band share:     {verdict:13s} R^2 {r2['mit']:.3f} (raw {r2['raw']:.3f}) over {len(rows)} circuits, "
          f"pre-registered {t['predicted']:.3f}  [rule: R^2 >= {t['threshold']}]")

    # 6. noise model form
    t, res = T[6], {}
    for L in levels:
        lv = [r for r in rows if r["level"] == L]
        a = np.array([r["ideal_P1"] - r["u"] for r in lv])
        ar = np.array([r["ideal_ratio"] - r["uniform_ratio"] for r in lv])
        fit = lambda col, ref, d: float(np.sum(d * np.array([r[col] - r[ref] for r in lv])) / np.sum(d * d))
        res[L] = dict(s_P1_raw=fit("raw_P1", "u", a), s_P1_mit=fit("mit_P1", "u", a),
                      s_ratio_raw=fit("raw_ratio", "uniform_ratio", ar), s_ratio_mit=fit("mit_ratio", "uniform_ratio", ar),
                      s_pre_registered=t["pre_registered_s"][L], s_gate_pre_registered=float(np.median([r["s_gate"] for r in lv])))
    out["tests"]["6_noise_model_form"] = dict(verdict="REPORTED", **res)
    for L in levels:
        v = res[L]
        print(f"6 noise model {L}: REPORTED      P_opt-implied s raw {v['s_P1_raw']:.3f} vs pre-registered "
              f"{v['s_pre_registered']:.3f}; mitigated {v['s_P1_mit']:.3f} vs s_gate {v['s_gate_pre_registered']:.3f}; "
              f"ratio-implied s raw {v['s_ratio_raw']:.3f}, mitigated {v['s_ratio_mit']:.3f}  [report-only]")
    print("Any analysis beyond these six tests is EXPLORATORY.")
    return out


def main():
    from scipy.stats import kendalltau, spearmanr

    from qguc.hardware.build import counts_to_probs

    if not JOBS.exists():
        raise SystemExit(f"{JOBS.relative_to(H.ROOT)} does not exist: nothing submitted yet")
    pre = json.loads(PREREG.read_text())
    predicted = {(p["level"], p["arm"], p["scenario"]): p for p in pre["predictions"]["per_circuit"]}
    jobs = [json.loads(line) for line in JOBS.read_text().splitlines() if line.strip()]
    svc = None
    if any(not (RAW / f"{j['job_id']}.json").exists() for j in jobs):
        from qiskit_ibm_runtime import QiskitRuntimeService

        svc = QiskitRuntimeService()
    rows, levels_done = [], []
    for rec in jobs:
        doc = fetch(svc, rec)
        if doc is None:
            continue
        level = rec["level"]
        cal = {p["kind"]: p for p in doc["pubs"] if p["kind"] in ("cal0", "cal1")}
        cal_q = cal["cal0"]["measured"]
        p10_c, p01_c = confusion(cal["cal0"]["counts"], cal["cal1"]["counts"], len(cal_q))
        conf = {q: (p10_c[i], p01_c[i]) for i, q in enumerate(cal_q)}
        print(f"  L{level} readout (from calibration): median p(1|0) {np.median(p10_c):.4f}, "
              f"median p(0|1) {np.median(p01_c):.4f}")
        for pub in doc["pubs"]:
            if pub["kind"] != "main":
                continue
            pb = P.plan_problem(level, pub["scenario"])
            pr = predicted[(level, pub["arm"], pub["scenario"])]
            raw = counts_to_probs(pub["counts"], pb.n)
            mit = mitigate(raw, np.array([conf[q][0] for q in pub["measured"]]),
                           np.array([conf[q][1] for q in pub["measured"]]))
            m_raw, m_mit = metrics(raw, pb, pr["ideal_P1"]), metrics(mit, pb, pr["ideal_P1"])
            u = len(pb.ev.ground) / 2 ** pb.n
            s_gate = pr["s"] / (1 - pre["s_per_level"][f"L{level}"]["median_readout_error_layout"]) ** pb.n
            rows.append(dict(level=f"L{level}", arm=pub["arm"], scenario=pub["scenario"], job_id=rec["job_id"],
                             ideal_P1=pr["ideal_P1"], predicted_P1=pr["dep_P1"],
                             **{f"raw_{k}": v for k, v in m_raw.items()}, **{f"mit_{k}": v for k, v in m_mit.items()},
                             raw_over_predicted=m_raw["P1"] / pr["dep_P1"], overlap0=pr["overlap0"], m_e05=pr["m_e05"],
                             u=u, s_pred=pr["s"], s_gate=s_gate, predicted_mit_P1=s_gate * pr["ideal_P1"] + (1 - s_gate) * u,
                             ideal_ratio=pr["ideal_ratio"], uniform_ratio=float(pb.ev.ratio(pb.ev.E.mean()))))
        levels_done.append(level)
    if not rows:
        print("no finished jobs yet")
        return
    H.write_csv(H.OUT / "hw_results.csv", rows)

    comp = dict(prereg_created_utc=pre["created_utc"], backend=pre["backend"], levels=[], band_share={})
    for level in sorted(set(levels_done)):
        lv = [r for r in rows if r["level"] == f"L{level}"]
        pred_rank = pre["predictions"]["ranking"][f"L{level}"]["by_mean_predicted_P1"]
        out = dict(level=f"L{level}", predicted_ranking=pred_rank)
        for tag in ("raw", "mit"):
            mean = {a: float(np.mean([r[f"{tag}_P1"] for r in lv if r["arm"] == a])) for a in pred_rank}
            rank = sorted(pred_rank, key=lambda a: -mean[a])
            pos_pred = [pred_rank.index(a) for a in pred_rank]
            pos_obs = [rank.index(a) for a in pred_rank]
            out[f"{tag}_ranking"] = rank
            out[f"{tag}_mean_P1"] = mean
            out[f"{tag}_kendall_tau"] = float(kendalltau(pos_pred, pos_obs).statistic)
            out[f"{tag}_spearman_rho"] = float(spearmanr(pos_pred, pos_obs).statistic)
        out["mean_raw_over_predicted_P1"] = float(np.mean([r["raw_over_predicted"] for r in lv]))
        comp["levels"].append(out)
        print(f"\nL{level}: predicted ranking {' > '.join(pred_rank)}")
        for tag in ("raw", "mit"):
            print(f"  {tag:>3} ranking {' > '.join(out[f'{tag}_ranking'])}  (Kendall tau {out[f'{tag}_kendall_tau']:+.2f}, "
                  f"Spearman {out[f'{tag}_spearman_rho']:+.2f})")
        print(f"  {'arm':>8} {'scen':>4} {'ideal':>8} {'predicted':>9} {'raw':>8} {'mitigated':>9} {'raw ratio':>9} {'s_eff raw':>9}")
        for r in lv:
            print(f"  {r['arm']:>8} {r['scenario']:4d} {r['ideal_P1']:8.4f} {r['predicted_P1']:9.4f} {r['raw_P1']:8.4f} "
                  f"{r['mit_P1']:9.4f} {r['raw_ratio']:9.4f} {r['raw_s_eff']:9.3f}")
    x = np.log10([r["overlap0"] / r["m_e05"] for r in rows])
    for tag in ("raw", "mit"):
        for kk, col in (("K1", f"{tag}_P1"), ("K1024", f"{tag}_P1024")):
            comp["band_share"][f"{kk}_{tag}"] = logistic_r2(x, np.array([r[col] for r in rows]))[0]
    pb = pre["predictions"]["band_share_R2"]
    comp["band_share"].update(K1_predicted=pb["K1_predicted"], K1024_predicted=pb["K1024_predicted"], points=len(rows))
    print(f"\nband-share R^2 ({len(rows)} circuits): K=1 raw {comp['band_share']['K1_raw']:.3f}, mitigated "
          f"{comp['band_share']['K1_mit']:.3f}, pre-registered {pb['K1_predicted']:.3f}; K=1024 raw "
          f"{comp['band_share']['K1024_raw']:.3f}, mitigated {comp['band_share']['K1024_mit']:.3f}, "
          f"pre-registered {pb['K1024_predicted']:.3f}")
    comp["analysis_plan"] = evaluate_plan(rows, pre, x)
    (H.OUT / "hw_comparison.json").write_text(json.dumps(comp, indent=1))
    print(f"-> {H.OUT / 'hw_results.csv'}, {H.OUT / 'hw_comparison.json'}")


if __name__ == "__main__":
    main()
