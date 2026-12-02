"""EXPLORATORY analysis of hardware run 2 (beyond the six pre-registered tests T1-T6). Changes no test or verdict.

Reads results/hardware/{preregistration.json, hw_results.csv, hw_comparison.json, exploratory/*} (run 1) and
results/hardware/run2/{preregistration_dd.json, hw_results_dd.csv, hw_comparison_dd.json, jobs.jsonl} (run 2).
IBM is contacted READ-ONLY (job metadata and historical calibration via target_history; nothing submitted).
Outputs: results/hardware/run2/exploratory/.

  E1  session variability, kingston DD-off (identical circuits, identical qubits): run-2 / run-1 per-circuit
      mitigated P_opt (ratio distribution over circuits with run-1 P >= 0.005, Spearman over all 42); kingston
      calibration in force at run-1 and at run-2 execution (CZ error per edge used, readout, T1, T2 on the
      frozen qubits); s_gate_readout and s_extended recomputed from each, and the run-2/run-1 ratio they predict.
  E2  simple model on run 2: s_gate_readout (implied-s of its predictions, least squares) vs observed implied s
      per device x level x condition; ratio s_model / s_obs (raw vs raw, mitigated vs mitigated).
  E3  DD effect per circuit, d = log(P_on / P_off) (mitigated; P_off >= 0.005, floor 0.5 / shots), vs idle
      fraction (mean idle time / circuit duration, DD-off ASAP schedule) and vs number of DD pulses: Spearman
      per device and pooled.
  E4  robustness table: Kendall tau (predicted vs observed arm means) and band-share R^2 per (run, device,
      condition, level) cell, plus pooled R^2.
  E5  observed (mitigated) P_opt above ideal by > 2 SE (SE = sqrt(P (1 - P) / 4096) at the observed P),
      counted per arm over every (run, device, condition, level, scenario) cell.

    python scripts/h14_run2_exploratory.py [--offline]   (--offline reuses the cached e1_calibration.json)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402
import h6_retrieve as h6  # noqa: E402
import h9_dd_plan as D  # noqa: E402
from h2_noise_prediction import logistic_r2  # noqa: E402
from h4_preregister import cz_key  # noqa: E402
from h8_exploratory import schedule_survival  # noqa: E402

R1 = H.OUT
R2 = D.RUN2
OUT = R2 / "exploratory"
SHOTS = 4096
FLOOR = 0.5 / SHOTS


def read_csv(path) -> list[dict]:
    with open(path, newline="") as f:
        out = list(csv.DictReader(f))
    for r in out:
        for k, v in r.items():
            try:
                r[k] = int(v) if k in ("scenario", "position") else float(v)
            except (TypeError, ValueError):
                pass
    return out


def spear(x, y) -> dict:
    from scipy.stats import spearmanr

    t = spearmanr(x, y)
    return dict(rho=float(t.statistic), p=float(t.pvalue), n=len(x))


# ---- E1 ----------------------------------------------------------------------------------------------


def run_times() -> dict:
    """Execution start (UTC) of the kingston jobs of run 1 (cached in h8's a1_calibration.json) and run 2."""
    a1 = json.loads((R1 / "exploratory" / "a1_calibration.json").read_text())
    t1 = {int(k): v["timestamps"]["running"] for k, v in a1["jobs"].items()}
    from qiskit_ibm_runtime import QiskitRuntimeService

    svc = QiskitRuntimeService()
    t2, usage = {}, {}
    for line in (R2 / "jobs.jsonl").read_text().splitlines():
        r = json.loads(line)
        m = svc.job(r["job_id"]).metrics()
        ts = m.get("timestamps", {})
        t2[r["job"]] = ts.get("running") or ts.get("created")
        usage[r["job"]] = m.get("usage")
    return dict(run1={f"ibm_kingston:L{k}": v for k, v in t1.items()}, run2=t2, run2_usage=usage), svc


def calib_on(target, circuits) -> dict:
    """Calibration quantities on the frozen qubits / edges of ``circuits`` (list of (key, tq, measured))."""
    cz = D.cz_name(target)
    edges, measured, active = set(), set(), set()
    for _, tq, mq in circuits:
        for ins in tq.data:
            qs = tuple(tq.find_bit(q).index for q in ins.qubits)
            if ins.operation.num_qubits == 2:
                edges.add(cz_key(target, qs))
            if ins.operation.name not in ("barrier", "delay"):
                active.update(qs)
        measured.update(mq)
    e = {f"{a}-{b}": float(target[cz][(a, b)].error) for a, b in sorted(edges)}
    ro = {str(q): float(target["measure"][(q,)].error) for q in sorted(measured)}
    t1 = {str(q): float(target.qubit_properties[q].t1) * 1e6 for q in sorted(active)}
    t2 = {str(q): float(target.qubit_properties[q].t2) * 1e6 for q in sorted(active)}
    return dict(cz_error=e, readout_error=ro, T1_us=t1, T2_us=t2,
                median=dict(cz=float(np.median(list(e.values()))), readout=float(np.median(list(ro.values()))),
                            T1_us=float(np.median(list(t1.values()))), T2_us=float(np.median(list(t2.values())))))


def e1(offline: bool) -> dict:
    cache = OUT / "e1_calibration.json"
    if offline and cache.exists():
        cal = json.loads(cache.read_text())
    else:
        times, svc = run_times()
        backend = svc.backend("ibm_kingston")
        pin = json.loads(D.RUN1_PREREG.read_text())["calibration_timestamp"]
        build_t = D.pinned_target(backend, pin)
        frozen = D.run1_frozen()
        cal = dict(times=times, levels={})
        for level in P.PLAN_LEVELS:
            L = f"L{level}"
            circs = []
            for scen in P.plan_scenario_ids():
                for arm in P.PLAN_ARMS:
                    tq = D.transpile_pinned(P.logical_circuit(level, arm, scen), build_t, frozen[level])
                    circs.append((f"{arm}|{scen}", tq, P.measured_qubits(tq)))
            lv = {}
            for run in ("run1", "run2"):
                t = dt.datetime.fromisoformat(str(times[run][f"ibm_kingston:{L}"]).replace("Z", "+00:00"))
                tgt = backend.target_history(datetime=t)
                c = calib_on(tgt, circs)
                n = len(frozen[level]["initial_layout"])
                per = {}
                for key, tq, mq in circs:
                    sv = schedule_survival(tq, tgt, mq)
                    per[key] = dict(s_gate_readout=(1 - c["median"]["cz"]) ** sv["n_cz"] * (1 - c["median"]["readout"]) ** n,
                                    s_extended=sv["s_extended"], s_ro=sv["s_ro"])
                lv[run] = dict(execution_utc=t.isoformat(), calibration=c, per_circuit=per)
            cal["levels"][L] = lv
        OUT.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(cal, indent=1, default=str))

    # observed session ratio
    r1 = {(r["level"], r["arm"], r["scenario"]): r for r in read_csv(R1 / "hw_results.csv")}
    r2 = {(r["level"], r["arm"], r["scenario"]): r for r in read_csv(R2 / "hw_results_dd.csv")
          if r["device"] == "ibm_kingston" and r["condition"] == "off"}
    keys = sorted(r1)
    a = np.array([r1[k]["mit_P1"] for k in keys])
    b = np.array([r2[k]["mit_P1"] for k in keys])
    el = a >= 0.005
    ratio = b[el] / a[el]
    obs = dict(n=len(keys), n_ratio=int(el.sum()), median=float(np.median(ratio)), q25=float(np.percentile(ratio, 25)),
               q75=float(np.percentile(ratio, 75)), min=float(ratio.min()), max=float(ratio.max()),
               frac_above_1=float(np.mean(ratio > 1)), spearman=spear(a, b),
               per_level={L: float(np.median(ratio[[k[0] == L for k, e in zip(keys, el) if e]]))
                          for L in ("L0", "L1")})
    # predicted session ratio from each model, same circuits
    pred = {}
    for L, lv in cal["levels"].items():
        ks = list(lv["run1"]["per_circuit"])
        q = {}
        for m in ("s_gate_readout", "s_extended"):
            for tag in ("raw", "mit"):
                rr = [(lv["run2"]["per_circuit"][k][m] / (lv["run2"]["per_circuit"][k]["s_ro"] if tag == "mit" and m == "s_extended" else 1))
                      / (lv["run1"]["per_circuit"][k][m] / (lv["run1"]["per_circuit"][k]["s_ro"] if tag == "mit" and m == "s_extended" else 1))
                      for k in ks]
                q[f"{m}_{tag}"] = float(np.median(rr))
        c1, c2 = lv["run1"]["calibration"], lv["run2"]["calibration"]
        drift = {}
        for qty in ("cz_error", "readout_error", "T1_us", "T2_us"):
            v1, v2 = np.array(list(c1[qty].values())), np.array([c2[qty][k] for k in c1[qty]])
            rel_ = v2 / v1
            drift[qty] = dict(median_run1=float(np.median(v1)), median_run2=float(np.median(v2)),
                              median_ratio=float(np.median(rel_)), min_ratio=float(rel_.min()), max_ratio=float(rel_.max()),
                              n=len(v1), n_changed=int(np.sum(np.abs(rel_ - 1) > 1e-9)))
        pred[L] = dict(predicted_P_ratio_run2_over_run1=q, drift=drift,
                       run1_utc=lv["run1"]["execution_utc"], run2_utc=lv["run2"]["execution_utc"])
    explains = any(v >= 1.3 for L in pred.values() for v in L["predicted_P_ratio_run2_over_run1"].values())
    out = dict(observed=obs, models=pred, calibration_explains=explains,
               statement=("The reported calibration predicts at most a x{:.2f} change between the sessions (median over "
                          "circuits, any model); observed x{:.2f}. {}").format(
                   max(v for L in pred.values() for v in L["predicted_P_ratio_run2_over_run1"].values()), obs["median"],
                   "The reported calibration does NOT explain the difference." if not explains else
                   "The reported calibration predicts a change of this size."))
    (OUT / "e1_session.json").write_text(json.dumps(out, indent=1))
    return out


# ---- E2 ----------------------------------------------------------------------------------------------


def ls_s(pred, ideal, u):
    a, b = np.asarray(ideal) - np.asarray(u), np.asarray(pred) - np.asarray(u)
    return float(np.sum(a * b) / np.sum(a * a))


def e2() -> dict:
    pre = json.loads((R2 / "preregistration_dd.json").read_text())
    obs = json.loads((R2 / "hw_comparison_dd.json").read_text())["analysis_plan"]["tests"]["T2_dd_closes_gap"]
    out = {}
    for dev, dp in pre["predictions"].items():
        for L in ("L0", "L1"):
            pc = [p for p in dp["per_circuit"] if p["level"] == L]
            ideal, u = [p["ideal_P1"] for p in pc], [p["u"] for p in pc]
            sm = {tag: ls_s([p[f"pred_gate_readout_{tag}"] for p in pc], ideal, u) for tag in ("raw", "mit")}
            for cond in ("off", "on"):
                o = obs[dev][f"{L}_{cond}"]
                out[f"{dev}|{L}|{cond}"] = {tag: dict(s_model=sm[tag], s_obs=o[tag]["s_obs"], ratio=sm[tag] / o[tag]["s_obs"])
                                            for tag in ("raw", "mit")}
    # run-1 test-3 statistic on run 2: median over circuits (predicted >= 0.01) of predicted / observed, mitigated,
    # prediction = the run-1 model (s_gate_readout with readout removed), observed = mitigated P_opt
    rows = {(r["device"], r["level"], r["arm"], r["scenario"], r["condition"]): r for r in read_csv(R2 / "hw_results_dd.csv")}
    t3 = {}
    for dev, dp in pre["predictions"].items():
        for cond in ("off", "on"):
            q = [p["pred_gate_readout_mit"] / rows[(dev, p["level"], p["arm"], p["scenario"], cond)]["mit_P1"]
                 for p in dp["per_circuit"] if p["pred_gate_readout_raw"] >= 0.01
                 and rows[(dev, p["level"], p["arm"], p["scenario"], cond)]["mit_P1"] > 0]
            t3[f"{dev}|{cond}"] = dict(median_pred_over_obs=float(np.median(q)), n=len(q))
    rs = [v["mit"]["ratio"] for v in out.values()]
    rr = [v["raw"]["ratio"] for v in out.values()]
    summ = dict(cells=out, run1_test3_statistic=t3, mit_ratio_min=min(rs), mit_ratio_max=max(rs), mit_ratio_median=float(np.median(rs)),
                raw_ratio_min=min(rr), raw_ratio_max=max(rr), raw_ratio_median=float(np.median(rr)),
                kingston_off_mit=[out[f"ibm_kingston|{L}|off"]["mit"]["ratio"] for L in ("L0", "L1")],
                kingston_off_raw=[out[f"ibm_kingston|{L}|off"]["raw"]["ratio"] for L in ("L0", "L1")])
    (OUT / "e2_simple_model.json").write_text(json.dumps(summ, indent=1))
    return summ


# ---- E3 ----------------------------------------------------------------------------------------------


def e3() -> dict:
    pre = json.loads((R2 / "preregistration_dd.json").read_text())
    rows = read_csv(R2 / "hw_results_dd.csv")
    by = {(r["device"], r["level"], r["arm"], r["scenario"], r["condition"]): r for r in rows}
    pts = []
    for dev, dp in pre["predictions"].items():
        for p in dp["per_circuit"]:
            k = (dev, p["level"], p["arm"], p["scenario"])
            off, on = by[k + ("off",)], by[k + ("on",)]
            if off["mit_P1"] < 0.005:
                continue
            pts.append(dict(device=dev, level=p["level"], arm=p["arm"], scenario=p["scenario"],
                            d=float(np.log(max(on["mit_P1"], FLOOR) / max(off["mit_P1"], FLOOR))),
                            idle_fraction=p["mean_idle_us"] / p["length_us"], dd_pulses=p["dd_x_added"],
                            mean_idle_us=p["mean_idle_us"]))
    H.write_csv(OUT / "e3_dd_effect.csv", pts)
    out = {}
    for scope in ("ibm_kingston", "ibm_fez", "pooled"):
        sub = pts if scope == "pooled" else [q for q in pts if q["device"] == scope]
        out[scope] = {v: spear([q[v] for q in sub], [q["d"] for q in sub]) for v in ("idle_fraction", "dd_pulses")}
        out[scope]["median_d"] = float(np.median([q["d"] for q in sub]))
        out[scope]["idle_fraction_range"] = [float(min(q["idle_fraction"] for q in sub)),
                                             float(max(q["idle_fraction"] for q in sub))]
        out[scope]["dd_pulses_range"] = [int(min(q["dd_pulses"] for q in sub)), int(max(q["dd_pulses"] for q in sub))]
    (OUT / "e3_summary.json").write_text(json.dumps(out, indent=1))
    return out


# ---- E4 ----------------------------------------------------------------------------------------------


def e4() -> list[dict]:
    t1 = json.loads((R1 / "hw_comparison.json").read_text())["analysis_plan"]["tests"]
    a4 = json.loads((R1 / "exploratory" / "a4_bandshare.json").read_text())
    t2 = json.loads((R2 / "hw_comparison_dd.json").read_text())["analysis_plan"]["tests"]
    cells = []
    for L in ("L0", "L1"):
        cells.append(dict(run=1, device="ibm_kingston", condition="off", level=L, tau=t1["1_ranking"]["mit"][L]["tau"],
                          p=t1["1_ranking"]["mit"][L]["p_one_sided"], R2=a4[L]["R2"], R2_pooled=a4["pooled"]["R2"]))
    for dev in ("ibm_kingston", "ibm_fez"):
        for cond in ("off", "on"):
            for L in ("L0", "L1"):
                tk = t2["T4_ranking"][f"{dev}_{cond}"][L]["mit"]
                b = t2["T5_band_share"][f"{dev}_{cond}"]
                cells.append(dict(run=2, device=dev, condition=cond, level=L, tau=tk["tau"], p=tk["p_one_sided"],
                                  R2=b[L]["R2"], R2_pooled=b["pooled"]["R2"]))
    H.write_csv(OUT / "e4_robustness.csv", cells)
    return cells


# ---- E5 ----------------------------------------------------------------------------------------------


def e5() -> dict:
    cells = [dict(run=1, device="ibm_kingston", condition="off", **{k: r[k] for k in ("level", "arm", "scenario", "mit_P1", "ideal_P1")})
             for r in read_csv(R1 / "hw_results.csv")]
    cells += [dict(run=2, **{k: r[k] for k in ("device", "condition", "level", "arm", "scenario", "mit_P1", "ideal_P1")})
              for r in read_csv(R2 / "hw_results_dd.csv")]
    for c in cells:
        se = np.sqrt(max(c["mit_P1"], 0) * (1 - c["mit_P1"]) / SHOTS)
        c["z_above_ideal"] = float((c["mit_P1"] - c["ideal_P1"]) / se) if se > 0 else float("nan")
        c["above"] = bool(se > 0 and c["mit_P1"] - c["ideal_P1"] > 2 * se)
    H.write_csv(OUT / "e5_above_ideal.csv", cells)
    out = {}
    for a in P.PLAN_ARMS:
        sub = [c for c in cells if c["arm"] == a]
        out[a] = dict(above=sum(c["above"] for c in sub), cells=len(sub),
                      by_run={f"run{r}": sum(c["above"] for c in sub if c["run"] == r) for r in (1, 2)},
                      detail=[f"run{c['run']} {c['device']} {c['condition']} {c['level']} s{c['scenario']}: obs "
                              f"{c['mit_P1']:.4f} ideal {c['ideal_P1']:.4f} (z {c['z_above_ideal']:+.1f})" for c in sub if c["above"]])
    (OUT / "e5_summary.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    s1, s2, s3, c4, s5 = e1(args.offline), e2(), e3(), e4(), e5()
    print("EXPLORATORY (not pre-registered)")
    o = s1["observed"]
    print(f"E1 session (kingston DD-off run 2 / run 1, mitigated): median x{o['median']:.2f} (IQR {o['q25']:.2f}-{o['q75']:.2f}, "
          f"range {o['min']:.2f}-{o['max']:.2f}, {o['frac_above_1'] * 100:.0f}% > 1, n {o['n_ratio']}); per level "
          + ", ".join(f"{k} x{v:.2f}" for k, v in o["per_level"].items())
          + f"; Spearman {o['spearman']['rho']:+.2f} (n {o['spearman']['n']})")
    for L, v in s1["models"].items():
        print(f"   {L} (run 1 {v['run1_utc'][:16]}, run 2 {v['run2_utc'][:16]}): predicted run2/run1 "
              + ", ".join(f"{k} x{x:.3f}" for k, x in v["predicted_P_ratio_run2_over_run1"].items()))
        print("      drift (run2/run1 per edge/qubit, median [min, max], changed/n): " + "; ".join(
            f"{q} {d['median_run1']:.3g} -> {d['median_run2']:.3g} (x{d['median_ratio']:.2f} [{d['min_ratio']:.2f}, "
            f"{d['max_ratio']:.2f}], {d['n_changed']}/{d['n']})" for q, d in v["drift"].items()))
    print(f"   {s1['statement']}")
    print(f"E2 simple model s_gate_readout / s_obs: mitigated x{s2['mit_ratio_min']:.2f}-{s2['mit_ratio_max']:.2f} "
          f"(median {s2['mit_ratio_median']:.2f}); raw x{s2['raw_ratio_min']:.2f}-{s2['raw_ratio_max']:.2f} "
          f"(median {s2['raw_ratio_median']:.2f})")
    print("   run-1 test-3 statistic (median predicted/observed, mitigated, s_gate_readout, predicted >= 0.01): "
          + ", ".join(f"{k} x{v['median_pred_over_obs']:.2f} (n {v['n']})" for k, v in s2["run1_test3_statistic"].items()))
    for k, v in s2["cells"].items():
        print(f"   {k}: model {v['mit']['s_model']:.3f} obs {v['mit']['s_obs']:.3f} x{v['mit']['ratio']:.2f} (raw "
              f"{v['raw']['s_model']:.3f} / {v['raw']['s_obs']:.3f} x{v['raw']['ratio']:.2f})")
    for sc, v in s3.items():
        print(f"E3 {sc}: median d {v['median_d']:+.3f}; idle fraction rho {v['idle_fraction']['rho']:+.2f} (p "
              f"{v['idle_fraction']['p']:.2f}, n {v['idle_fraction']['n']}); DD pulses rho {v['dd_pulses']['rho']:+.2f} "
              f"(p {v['dd_pulses']['p']:.2f})")
    print("E4 robustness:")
    for c in c4:
        print(f"   run {c['run']} {c['device']:>12} {c['condition']:>3} {c['level']}: tau {c['tau']:+.2f} (p {c['p']:.3f}), "
              f"R^2 {c['R2']:.3f} (pooled {c['R2_pooled']:.3f})")
    print("E5 observed > ideal + 2 SE: " + ", ".join(f"{a} {v['above']}/{v['cells']}" for a, v in s5.items()))
    for a, v in s5.items():
        for d in v["detail"]:
            print(f"   {a}: {d}")


if __name__ == "__main__":
    main()
