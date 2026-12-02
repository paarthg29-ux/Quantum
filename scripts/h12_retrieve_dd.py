"""Retrieve and analyse hardware run 2 (DD test). Safe to re-run.

1. For every job in results/hardware/run2/jobs.jsonl: raw/<job_id>.json is used as is if it exists (never
   re-fetched or overwritten); otherwise the job is fetched once DONE and saved there (h6_retrieve.fetch).
2. Tensored readout mitigation per (device, level) from that job's cal0 / cal1 circuits
   (h6_retrieve.confusion / mitigate).
3. Per circuit (device, level, arm, scenario, condition), raw and mitigated: per-shot P_opt, best-of-1024,
   approximation ratio (h6_retrieve.metrics), with the pre-registered predictions.
4. Evaluates the six tests of results/hardware/run2/analysis_plan_dd.json and prints one verdict line each.
5. Writes results/hardware/run2/hw_results_dd.csv and hw_comparison_dd.json (derived; rewritten each run).

    python scripts/h12_retrieve_dd.py
"""

from __future__ import annotations

import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402
import h6_retrieve as h6  # noqa: E402
import h9_dd_plan as D  # noqa: E402
from h2_noise_prediction import logistic_r2  # noqa: E402

DIR = D.RUN2  # h13 points this at the Aer dry-run directory
RUN1_RESULTS = H.OUT / "hw_results.csv"
KING, FEZ = "ibm_kingston", "ibm_fez"


def paths() -> dict:
    return dict(prereg=DIR / "preregistration_dd.json", plan=DIR / "analysis_plan_dd.json", jobs=DIR / "jobs.jsonl",
                raw=DIR / "raw", csv=DIR / "hw_results_dd.csv", json=DIR / "hw_comparison_dd.json")


# ---- data ------------------------------------------------------------------------------------------


def load_rows(pre) -> tuple[list[dict], list[str]]:
    from qguc.hardware.build import counts_to_probs

    p = paths()
    jobs = [json.loads(line) for line in p["jobs"].read_text().splitlines() if line.strip()]
    svc = None
    if any(not (p["raw"] / f"{j['job_id']}.json").exists() for j in jobs):
        from qiskit_ibm_runtime import QiskitRuntimeService

        svc = QiskitRuntimeService()
    h6.RAW = p["raw"]  # h6.fetch saves to h6.RAW and never overwrites
    pred = {(d, p_["level"], p_["arm"], p_["scenario"]): p_ for d, dp in pre["predictions"].items()
            for p_ in dp["per_circuit"]}
    rows, done = [], []
    for rec in jobs:
        doc = h6.fetch(svc, rec)
        if doc is None:
            continue
        dev, level, L = rec["device"], rec["level"], f"L{rec['level']}"
        cal = {q["kind"]: q for q in doc["pubs"] if q["kind"] in ("cal0", "cal1")}
        cq = cal["cal0"]["measured"]
        p10, p01 = h6.confusion(cal["cal0"]["counts"], cal["cal1"]["counts"], len(cq))
        conf = {q: (p10[i], p01[i]) for i, q in enumerate(cq)}
        print(f"  {dev} {L} readout: median p(1|0) {np.median(p10):.4f}, p(0|1) {np.median(p01):.4f}")
        for pos, pub in enumerate(doc["pubs"]):
            if pub["kind"] != "main":
                continue
            pb = P.plan_problem(level, pub["scenario"])
            pr = pred[(dev, L, pub["arm"], pub["scenario"])]
            raw = counts_to_probs(pub["counts"], pb.n)
            mit = h6.mitigate(raw, np.array([conf[q][0] for q in pub["measured"]]),
                              np.array([conf[q][1] for q in pub["measured"]]))
            cond = pub["condition"]
            m_raw, m_mit = h6.metrics(raw, pb, pr["ideal_P1"]), h6.metrics(mit, pb, pr["ideal_P1"])
            rows.append(dict(device=dev, level=L, arm=pub["arm"], scenario=pub["scenario"], condition=cond,
                             position=pos, job_id=rec["job_id"], ideal_P1=pr["ideal_P1"], u=pr["u"],
                             pred_raw=pr[f"pred_{cond}_raw"], pred_mit=pr[f"pred_{cond}_mit"],
                             **{f"raw_{k}": v for k, v in m_raw.items()}, **{f"mit_{k}": v for k, v in m_mit.items()},
                             overlap0=pr["overlap0"], m_e05=pr["m_e05"]))
        done.append(f"{dev}:{L}")
    return rows, done


# ---- tests -------------------------------------------------------------------------------------------


def sel(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def ls_s(rs, col) -> float:
    a = np.array([r["ideal_P1"] - r["u"] for r in rs])
    b = np.array([r[col] - r["u"] for r in rs])
    return float(np.sum(a * b) / np.sum(a * a))


def t1(rows, dev, floor, t) -> dict:
    from scipy.stats import wilcoxon

    out = {}
    for tag in ("mit", "raw"):
        off = {(r["level"], r["arm"], r["scenario"]): r for r in sel(rows, device=dev, condition="off")}
        on = {(r["level"], r["arm"], r["scenario"]): r for r in sel(rows, device=dev, condition="on")}
        keys = [k for k in off if k in on and off[k][f"{tag}_P1"] >= t["min_P_off"]]
        d = np.array([np.log(max(on[k][f"{tag}_P1"], floor) / max(off[k][f"{tag}_P1"], floor)) for k in keys])
        p = float(wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue) if len(d) >= 2 and np.any(d) else float("nan")
        out[tag] = dict(n=len(d), n_pairs=len([k for k in off if k in on]), median_log_ratio=float(np.median(d)) if len(d) else float("nan"),
                        median_ratio=float(np.exp(np.median(d))) if len(d) else float("nan"), p_one_sided=p)
    v = out["mit"]
    out["verdict"] = ("INCOMPLETE" if v["n_pairs"] < 42 else
                      "CONFIRMED" if v["median_log_ratio"] > 0 and v["p_one_sided"] < t["alpha"] else "NOT CONFIRMED")
    return out


def t2(rows, pre, dev) -> dict:
    out = {}
    pred = pre["predictions"][dev]["summaries"]["implied_s"]
    for L in ("L0", "L1"):
        for cond in ("off", "on"):
            rs = sel(rows, device=dev, level=L, condition=cond)
            if len(rs) < 21:
                continue
            e = {}
            for tag in ("mit", "raw"):
                so, sp = ls_s(rs, f"{tag}_P1"), pred[f"{L}_{cond}_{tag}"]
                e[tag] = dict(s_obs=so, s_pred=sp, abs_log_obs_over_pred=float(abs(np.log(so / sp))) if so > 0 else float("inf"))
            out[f"{L}_{cond}"] = e
    return out


def kendall_perm(pv, ov) -> tuple[float, float]:
    tau = h6._tau(pv, ov)
    perms = [h6._tau(pv, np.array(q)) for q in itertools.permutations(ov)]
    return tau, float(np.mean([v >= tau - 1e-12 for v in perms]))


def t4(rows, pre, dev, cond) -> dict:
    out = {}
    for L in ("L0", "L1"):
        rs = sel(rows, device=dev, level=L, condition=cond)
        if len(rs) < 21:
            continue
        pm = pre["predictions"][dev]["summaries"]["ranking"][f"{L}_{cond}"]["mean_predicted_mit_P1"]
        arms = list(pm)
        pv = np.array([pm[a] for a in arms])
        res = {}
        for tag in ("mit", "raw"):
            ov = np.array([np.mean([r[f"{tag}_P1"] for r in rs if r["arm"] == a]) for a in arms])
            tau, p = kendall_perm(pv, ov)
            res[tag] = dict(tau=tau, p_one_sided=p, observed_ranking=[arms[i] for i in np.argsort(-ov, kind="stable")])
        res["predicted_ranking"] = sorted(arms, key=lambda a: -pm[a])
        out[L] = res
    return out


def r2(rs, tag) -> float:
    x = np.log10([r["overlap0"] / r["m_e05"] for r in rs])
    return logistic_r2(x, np.array([r[f"{tag}_P1"] for r in rs]))[0]


def t5(rows, pre, dev, cond) -> dict:
    out = {}
    pred = pre["predictions"][dev]["summaries"]["band_share_R2"]
    for scope, rs in (("pooled", sel(rows, device=dev, condition=cond)),
                      ("L0", sel(rows, device=dev, condition=cond, level="L0")),
                      ("L1", sel(rows, device=dev, condition=cond, level="L1"))):
        if len(rs) < 3:
            continue
        out[scope] = dict(R2=r2(rs, "mit"), R2_raw=r2(rs, "raw"), n=len(rs),
                          predicted=pred.get(f"{cond}_mit_{scope}"))
    return out


def evaluate(rows, pre) -> dict:
    from scipy.stats import spearmanr

    p = paths()
    plan = json.loads(p["plan"].read_text())
    T = {t["id"]: t for t in plan["tests"]}
    floor = 0.5 / plan["metrics"]["shots"]
    g = lambda *a: subprocess.run(["git", *a, "--", str(p["plan"])], cwd=H.ROOT, capture_output=True, text=True)  # noqa: E731
    commit = g("log", "-1", "--format=%h").stdout.strip()
    dirty = g("diff", "--quiet", "HEAD").returncode != 0
    devs = [d for d in (KING, FEZ) if sel(rows, device=d)]
    out = dict(plan_commit=commit, plan_modified=dirty, devices_with_data=devs, tests={})
    print(f"\n=== pre-registered analysis plan ({p['plan'].name} @ {commit or 'UNCOMMITTED'}"
          f"{', MODIFIED since commit' if commit and dirty else ''}) ===")

    # T1
    res = {d: t1(rows, d, floor, T["T1"]) for d in devs}
    verdict = res[KING]["verdict"] if KING in res else "NOT RUN"
    out["tests"]["T1_dd_effect"] = dict(verdict=verdict, **res)
    print(f"T1 DD effect:      {verdict:13s} " + "; ".join(
        f"{d}: median log(P_on/P_off) {v['mit']['median_log_ratio']:+.3f} (x{v['mit']['median_ratio']:.2f}), Wilcoxon p "
        f"{v['mit']['p_one_sided']:.2g}, n {v['mit']['n']} [{v['verdict']}]; raw {v['raw']['median_log_ratio']:+.3f} "
        f"p {v['raw']['p_one_sided']:.2g}" for d, v in res.items())
        + f"  [rule: kingston median > 0 and p < {T['T1']['alpha']}]")

    # T2
    res = {d: t2(rows, pre, d) for d in devs}
    k = res.get(KING, {})
    if all(f"{L}_{c}" in k for L in ("L0", "L1") for c in ("off", "on")):
        wins = [k[f"{L}_on"]["mit"]["s_obs"] > k[f"{L}_off"]["mit"]["s_obs"] for L in ("L0", "L1")]
        verdict = "CONFIRMED" if all(wins) else "NOT CONFIRMED"
    else:
        verdict = "INCOMPLETE" if k else "NOT RUN"
    out["tests"]["T2_dd_closes_gap"] = dict(verdict=verdict, **res)
    print(f"T2 DD closes gap:  {verdict:13s} " + "; ".join(
        f"{d} {L}: s_obs off {v[f'{L}_off']['mit']['s_obs']:.3f} -> on {v[f'{L}_on']['mit']['s_obs']:.3f}"
        for d, v in res.items() for L in ("L0", "L1") if f"{L}_off" in v and f"{L}_on" in v)
        + "  [rule: s_on > s_off at both kingston levels]")
    for d, v in res.items():
        for key, e in v.items():
            print(f"      {d} {key}: mitigated s_obs {e['mit']['s_obs']:.3f} vs pred {e['mit']['s_pred']:.3f} "
                  f"|log| {e['mit']['abs_log_obs_over_pred']:.2f}; raw {e['raw']['s_obs']:.3f} vs {e['raw']['s_pred']:.3f} "
                  f"|log| {e['raw']['abs_log_obs_over_pred']:.2f}")

    # T3
    t = T["T3"]
    if KING in devs and RUN1_RESULTS.exists():
        with RUN1_RESULTS.open(newline="") as f:
            r1 = {(r["level"], r["arm"], int(r["scenario"])): r for r in csv.DictReader(f)}
        off = {(r["level"], r["arm"], r["scenario"]): r for r in sel(rows, device=KING, condition="off")}
        common = [k_ for k_ in r1 if k_ in off]
        res = {}
        for tag in ("mit", "raw"):
            a = np.array([float(r1[k_][f"{tag}_P1"]) for k_ in common])
            b = np.array([off[k_][f"{tag}_P1"] for k_ in common])
            el = a >= t["min_P_run1"]
            res[tag] = dict(n=len(common), n_ratio=int(el.sum()), median_ratio=float(np.median(b[el] / a[el])),
                            spearman=float(spearmanr(a, b).statistic))
        lo, hi = t["interval"]
        m = res["mit"]
        verdict = ("INCOMPLETE" if m["n"] < 42 else
                   "CONFIRMED" if lo <= m["median_ratio"] <= hi and m["spearman"] >= t["spearman_threshold"] else "NOT CONFIRMED")
    else:
        res, verdict = {}, "NOT RUN"
    out["tests"]["T3_replication"] = dict(verdict=verdict, **res)
    if res:
        print(f"T3 replication:    {verdict:13s} kingston DD-off / run 1: median ratio {res['mit']['median_ratio']:.2f} "
              f"(n {res['mit']['n_ratio']}), Spearman {res['mit']['spearman']:+.2f} (n {res['mit']['n']}); raw "
              f"{res['raw']['median_ratio']:.2f}, {res['raw']['spearman']:+.2f}  [rule: ratio in {t['interval']}, rho >= "
              f"{t['spearman_threshold']}]")
    else:
        print(f"T3 replication:    {verdict}")

    # T4
    t = T["T4"]
    res = {f"{d}_{c}": t4(rows, pre, d, c) for d in devs for c in ("on", "off")}
    k = res.get(f"{KING}_on", {})
    verdict = ("NOT RUN" if not k else "INCOMPLETE" if len(k) < 2 else
               "CONFIRMED" if all(k[L]["mit"]["tau"] >= t["threshold"] for L in ("L0", "L1")) else "NOT CONFIRMED")
    out["tests"]["T4_ranking"] = dict(verdict=verdict, **res)
    print(f"T4 ranking:        {verdict:13s} " + "; ".join(
        f"{key} {L} tau {v['mit']['tau']:+.2f} (p {v['mit']['p_one_sided']:.3f}; raw {v['raw']['tau']:+.2f})"
        for key, lv in res.items() for L, v in lv.items()) + f"  [rule: kingston DD-on tau >= {t['threshold']} at both levels]")

    # T5
    t = T["T5"]
    res = {f"{d}_{c}": t5(rows, pre, d, c) for d in devs for c in ("on", "off")}
    k = res.get(f"{KING}_on", {}).get("pooled")
    verdict = ("NOT RUN" if k is None else "INCOMPLETE" if k["n"] < 42 else
               "CONFIRMED" if k["R2"] >= t["threshold"] else "NOT CONFIRMED")
    out["tests"]["T5_band_share"] = dict(verdict=verdict, **res)
    print(f"T5 band share:     {verdict:13s} " + "; ".join(
        f"{key} {sc} R^2 {v['R2']:.3f} (raw {v['R2_raw']:.3f}, pred {v['predicted']:.3f}, n {v['n']})"
        for key, s in res.items() for sc, v in s.items()) + f"  [rule: kingston DD-on pooled R^2 >= {t['threshold']}]")

    # T6
    if KING in devs and FEZ in devs:
        a = {(r["level"], r["arm"], r["scenario"]): r for r in sel(rows, device=KING, condition="on")}
        b = {(r["level"], r["arm"], r["scenario"]): r for r in sel(rows, device=FEZ, condition="on")}
        common = [k_ for k_ in a if k_ in b]
        res = {tag: dict(spearman=float(spearmanr([a[k_][f"{tag}_P1"] for k_ in common],
                                                   [b[k_][f"{tag}_P1"] for k_ in common]).statistic), n=len(common))
               for tag in ("mit", "raw")}
        verdict = "REPORTED" if len(common) == 42 else "INCOMPLETE"
        print(f"T6 cross-device:   {verdict:13s} Spearman kingston DD-on vs fez DD-on {res['mit']['spearman']:+.2f} "
              f"(raw {res['raw']['spearman']:+.2f}), n {res['mit']['n']}  [report-only]")
    else:
        res, verdict = {}, "NOT RUN"
        print(f"T6 cross-device:   {verdict}")
    out["tests"]["T6_cross_device"] = dict(verdict=verdict, **res)
    print("Any analysis beyond T1-T6 is EXPLORATORY.")
    return out


def main():
    p = paths()
    if not p["jobs"].exists():
        raise SystemExit(f"{p['jobs'].relative_to(H.ROOT)} does not exist: nothing submitted yet")
    pre = json.loads(p["prereg"].read_text())
    rows, done = load_rows(pre)
    if not rows:
        print("no finished jobs yet")
        return
    H.write_csv(p["csv"], rows)
    for dev in (KING, FEZ):
        for L in ("L0", "L1"):
            rs = sel(rows, device=dev, level=L)
            if not rs:
                continue
            print(f"\n{dev} {L}: {'arm':>8} {'scen':>4} {'ideal':>7} | {'pred off':>8} {'obs off':>8} | "
                  f"{'pred on':>8} {'obs on':>8} | on/off")
            for a in P.PLAN_ARMS:
                for s in P.plan_scenario_ids():
                    o = sel(rs, arm=a, scenario=s, condition="off")
                    n = sel(rs, arm=a, scenario=s, condition="on")
                    if o and n:
                        o, n = o[0], n[0]
                        print(f"  {a:>8} {s:4d} {o['ideal_P1']:7.4f} | {o['pred_mit']:8.4f} {o['mit_P1']:8.4f} | "
                              f"{n['pred_mit']:8.4f} {n['mit_P1']:8.4f} | {n['mit_P1'] / max(o['mit_P1'], 1e-9):5.2f}")
    comp = dict(prereg_created_utc=pre["created_utc"], jobs_with_data=done, analysis_plan=evaluate(rows, pre))
    p["json"].write_text(json.dumps(comp, indent=1))
    print(f"-> {p['csv'].relative_to(H.ROOT)}, {p['json'].relative_to(H.ROOT)}")


if __name__ == "__main__":
    main()
