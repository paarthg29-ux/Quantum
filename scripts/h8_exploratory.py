"""EXPLORATORY analysis of the ibm_kingston run (beyond the six pre-registered tests).

Nothing here changes a pre-registered test, rule or verdict. Reads results/hardware/{preregistration.json,
hw_results.csv, hw_comparison.json, raw/*.json}; IBM is contacted READ-ONLY (job metadata and historical
calibration via QiskitRuntimeService; no job is submitted). Outputs go to results/hardware/exploratory/.

  A1  extended survival estimate per circuit on the frozen layout and transpiled schedule:
        s_ext = prod_CZ(1 - e_edge) * prod_1q(1 - e_q) * prod_meas(1 - e_ro,q)
                * prod_q exp(-t_idle,q / T1_q) * exp(-t_idle,q / T2_q)
      (idle time per active physical qubit = circuit length before measurement - its busy time, ASAP),
      at the pre-registration calibration and at the calibration in force when each job ran; drift of CZ
      and readout error on the frozen qubits between the two.
      NOTE: exp(-t/T1) * exp(-t/T2) double-counts part of T1 (T2 already contains it); it is an
      upper bound on idle decay, as the specification asked.
  A2  approximation ratio: ideal / predicted / observed raw / mitigated, per circuit; retention medians.
  A3  retention (observed / predicted per-shot P_opt) against wrong pins, mean pin strength |c - 0.5|
      and scenario: Spearman rho with n; the L0 #7 D and F outliers flagged.
  A4  band-share R^2 per level (K = 1, mitigated) and with (level, scenario) fixed effects.

    python scripts/h8_exploratory.py              # A1 needs IBM read access; A2-A4 are offline
    python scripts/h8_exploratory.py --offline    # skip A1's IBM calls (uses the cached a1_*.json if present)
"""

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402
from h2_noise_prediction import logistic_r2, sigmoid  # noqa: E402

HW = H.OUT
OUT = HW / "exploratory"
PRE = json.loads((HW / "preregistration.json").read_text())
COMP = json.loads((HW / "hw_comparison.json").read_text())
JOBS = [json.loads(l) for l in (HW / "jobs.jsonl").read_text().splitlines() if l.strip()]


def rows():
    with open(HW / "hw_results.csv", newline="") as f:
        out = list(csv.DictReader(f))
    for r in out:
        for k, v in r.items():
            try:
                r[k] = int(v) if k == "scenario" else float(v)
            except ValueError:
                pass
    return out


def write_csv(name, rs):
    H.write_csv(OUT / name, rs)


# ---- A1 ----------------------------------------------------------------------------------------


def schedule_survival(tq, target, measured):
    """Per-circuit survival factors from the transpiled circuit and a Target (errors, durations, T1/T2)."""
    clock, busy = {}, {}
    e_cz, e_1q, n_cz = 1.0, 1.0, 0
    for inst in tq.data:
        name = inst.operation.name
        qs = tuple(tq.find_bit(q).index for q in inst.qubits)
        if name in ("barrier", "measure"):
            continue
        props = target[name].get(qs) if name in target else None
        dur = (props.duration or 0.0) if props is not None else 0.0
        err = (props.error or 0.0) if props is not None else 0.0
        if len(qs) == 2:
            e_cz *= 1 - err
            n_cz += 1
        else:
            e_1q *= 1 - err
        start = max(clock.get(q, 0.0) for q in qs)
        for q in qs:
            clock[q] = start + dur
            busy[q] = busy.get(q, 0.0) + dur
    length = max(clock.values())
    ro = 1.0
    for q in measured:
        p = target["measure"].get((q,))
        ro *= 1 - ((p.error or 0.0) if p is not None else 0.0)
    t1_f = t2_f = 1.0
    idle = {}
    for q in busy:
        t_idle = length - busy[q]
        idle[q] = t_idle
        qp = target.qubit_properties[q]
        t1_f *= np.exp(-t_idle / qp.t1) if qp and qp.t1 else 1.0
        t2_f *= np.exp(-t_idle / qp.t2) if qp and qp.t2 else 1.0
    return dict(n_cz=n_cz, s_cz=e_cz, s_1q=e_1q, s_ro=ro, s_T1=t1_f, s_T2=t2_f,
                s_gates_ro=e_cz * e_1q * ro, s_extended=e_cz * e_1q * ro * t1_f * t2_f,
                length_us=length * 1e6, mean_idle_us=float(np.mean(list(idle.values()))) * 1e6,
                active_qubits=len(busy))


def a1(offline):
    cache = OUT / "a1_calibration.json"
    if offline:
        if not cache.exists():
            print("A1 skipped (offline, no cache)")
            return None
        return json.loads(cache.read_text())
    from qiskit_ibm_runtime import QiskitRuntimeService

    from qguc.hardware.build import to_qiskit

    svc = QiskitRuntimeService()
    backend = svc.backend(PRE["backend"])
    t_pre = dt.datetime.fromisoformat(PRE["calibration_timestamp"]) + dt.timedelta(minutes=1)
    tgt_pre = backend.target_history(datetime=t_pre)
    out = dict(prereg_calibration_query_utc=t_pre.isoformat(), jobs={}, circuits=[], drift={},
               backend=backend.name, backend_num_qubits=int(backend.num_qubits),
               backend_processor=str(getattr(backend, "processor_type", None) or ""))
    for j in JOBS:
        job = svc.job(j["job_id"])
        m = job.metrics()
        ts = m.get("timestamps", {})
        run_at = ts.get("running") or ts.get("created")
        out["jobs"][str(j["level"])] = dict(job_id=j["job_id"], timestamps=ts, usage=m.get("usage"))
        t_run = dt.datetime.fromisoformat(str(run_at).replace("Z", "+00:00"))
        tgt_run = backend.target_history(datetime=t_run)
        lvl = f"L{j['level']}"
        man = PRE["manifest"][lvl]
        frozen = dict(initial_layout=man["initial_layout"], opt_level=man["opt_level"], seed=man["seed"])
        # drift on the frozen qubits / edges, pre-registration calibration vs run-time calibration
        cz_edges, meas_q = set(), set()
        for c in man["circuits"]:
            pb = P.plan_problem(j["level"], c["scenario"])
            tq = transpile_on_target(to_qiskit(pb, c["arm"], c["gammas"], c["betas"], c=c["c"]), tgt_pre, frozen)
            if H.two_qubit_ops(tq) != c["expected_cz"] or P.measured_qubits(tq) != c["expected_measured"]:
                raise SystemExit(f"rebuild differs from the pre-registration: {lvl} {c['arm']} s{c['scenario']}")
            mq = c["expected_measured"]
            for inst in tq.data:
                if inst.operation.num_qubits == 2:
                    cz_edges.add(tuple(tq.find_bit(q).index for q in inst.qubits))
            meas_q.update(mq)
            for tag, tgt in (("prereg", tgt_pre), ("runtime", tgt_run)):
                sv = schedule_survival(tq, tgt, mq)
                out["circuits"].append(dict(level=lvl, arm=c["arm"], scenario=c["scenario"], calibration=tag, **sv))

        def med(tgt, op, keys):
            v = [tgt[op][k].error for k in keys if k in tgt[op] and tgt[op][k] is not None and tgt[op][k].error is not None]
            return float(np.median(v))

        cz = "cz" if "cz" in tgt_pre else "ecr"
        out["drift"][lvl] = dict(run_utc=t_run.isoformat(), cz_edges=len(cz_edges), measured=len(meas_q),
                                 cz_prereg=med(tgt_pre, cz, cz_edges), cz_runtime=med(tgt_run, cz, cz_edges),
                                 ro_prereg=med(tgt_pre, "measure", [(q,) for q in meas_q]),
                                 ro_runtime=med(tgt_run, "measure", [(q,) for q in meas_q]),
                                 t1_prereg_us=float(np.median([tgt_pre.qubit_properties[q].t1 for q in meas_q])) * 1e6,
                                 t1_runtime_us=float(np.median([tgt_run.qubit_properties[q].t1 for q in meas_q])) * 1e6,
                                 t2_prereg_us=float(np.median([tgt_pre.qubit_properties[q].t2 for q in meas_q])) * 1e6,
                                 t2_runtime_us=float(np.median([tgt_run.qubit_properties[q].t2 for q in meas_q])) * 1e6)
    cache.write_text(json.dumps(out, indent=1, default=str))
    return out


def transpile_on_target(qc, target, frozen):
    """As h_plan.transpile_frozen, but against a historical Target (the pre-registration calibration)."""
    from qiskit.transpiler import generate_preset_pass_manager

    pm = generate_preset_pass_manager(optimization_level=frozen["opt_level"], target=target,
                                      seed_transpiler=frozen["seed"], initial_layout=frozen["initial_layout"])
    return pm.run(qc)


def a1_summary(cal):
    if cal is None:
        return None
    res = {}
    t6 = COMP["analysis_plan"]["tests"]["6_noise_model_form"]
    for lvl in ("L0", "L1"):
        lv = {}
        for tag in ("prereg", "runtime"):
            cs = [c for c in cal["circuits"] if c["level"] == lvl and c["calibration"] == tag]
            lv[tag] = {k: float(np.median([c[k] for c in cs])) for k in
                       ("s_cz", "s_1q", "s_ro", "s_T1", "s_T2", "s_gates_ro", "s_extended", "length_us", "mean_idle_us")}
        s_pre = PRE["s_per_level"][lvl]["s_median_over_circuits"]
        s_obs = t6[lvl]["s_P1_raw"]
        for tag in ("prereg", "runtime"):
            s_ext = lv[tag]["s_extended"]
            lv[tag]["gap_explained_log"] = float(np.log(s_pre / s_ext) / np.log(s_pre / s_obs))
        res[lvl] = dict(s_preregistered=s_pre, s_observed_P1_raw=s_obs, **lv, drift=cal["drift"][lvl])
    (OUT / "a1_summary.json").write_text(json.dumps(res, indent=1))
    return res


# ---- A2-A4 -------------------------------------------------------------------------------------


def a2(R):
    pc = {(f"L{p['level']}", p["arm"], p["scenario"]): p for p in PRE["predictions"]["per_circuit"]}
    out = []
    for r in R:
        p = pc[(r["level"], r["arm"], r["scenario"])]
        out.append(dict(level=r["level"], arm=r["arm"], scenario=r["scenario"], ideal_ratio=r["ideal_ratio"],
                        predicted_ratio=p["dep_ratio"], raw_ratio=r["raw_ratio"], mit_ratio=r["mit_ratio"],
                        uniform_ratio=r["uniform_ratio"], ideal_P1=r["ideal_P1"], mit_P1=r["mit_P1"]))
    write_csv("a2_ratio.csv", out)
    ret_ratio = [o["mit_ratio"] / o["ideal_ratio"] for o in out]
    ret_gain = [(o["mit_ratio"] - o["uniform_ratio"]) / (o["ideal_ratio"] - o["uniform_ratio"]) for o in out]
    ret_p1 = [o["mit_P1"] / o["ideal_P1"] for o in out]
    s = dict(n=len(out), median_ratio_retention=float(np.median(ret_ratio)),
             median_gain_retention=float(np.median(ret_gain)), median_P1_retention=float(np.median(ret_p1)),
             median_ratio_retention_raw=float(np.median([o["raw_ratio"] / o["ideal_ratio"] for o in out])))
    (OUT / "a2_summary.json").write_text(json.dumps(s, indent=1))
    return s


def a3(R):
    from scipy.stats import spearmanr

    pc = {(f"L{p['level']}", p["arm"], p["scenario"]): p for p in PRE["predictions"]["per_circuit"]}
    man = {(lvl, c["arm"], c["scenario"]): c for lvl, m in PRE["manifest"].items() for c in m["circuits"]}
    out = []
    for r in R:
        key = (r["level"], r["arm"], r["scenario"])
        c = man[key]["c"]
        strength = 0.0 if c is None else float(np.mean(np.abs(np.asarray(c) - 0.5)))
        out.append(dict(level=r["level"], arm=r["arm"], scenario=r["scenario"],
                        retention=r["mit_P1"] / r["predicted_mit_P1"], predicted_mit_P1=r["predicted_mit_P1"],
                        wrong_pins=pc[key]["n_pinned_wrong"], pin_strength=strength))
    write_csv("a3_retention.csv", out)

    def rho(sub, var):
        x = [o[var] for o in sub]
        y = [o["retention"] for o in sub]
        if len(set(x)) < 2:
            return dict(rho=float("nan"), p=float("nan"), n=len(sub))
        t = spearmanr(x, y)
        return dict(rho=float(t.statistic), p=float(t.pvalue), n=len(sub))

    big = [o for o in out if o["predicted_mit_P1"] >= 0.01]
    sets = {"all": out, "predicted>=0.01": big,
            "all_without_L0s7_D_F": [o for o in out if not (o["level"] == "L0" and o["scenario"] == 7 and o["arm"] in ("D", "F"))]}
    res = {name: {v: rho(sub, v) for v in ("wrong_pins", "pin_strength", "scenario")} for name, sub in sets.items()}
    med = {}
    for lvl in ("L0", "L1"):
        med[lvl] = float(np.median([o["retention"] for o in out if o["level"] == lvl]))
    flag = {f"{o['level']} s{o['scenario']} {o['arm']}": o for o in out
            if o["level"] == "L0" and o["scenario"] == 7 and o["arm"] in ("D", "F")}
    res["median_retention_per_level"] = med
    res["outliers_L0_s7"] = flag
    res["median_retention_L0_s7_others"] = float(np.median(
        [o["retention"] for o in out if o["level"] == "L0" and o["scenario"] == 7 and o["arm"] not in ("D", "F")]))
    (OUT / "a3_summary.json").write_text(json.dumps(res, indent=1))
    return res


def fe_r2(x, y, groups):
    """Logistic LS with one intercept per group and a common slope; R^2 on y."""
    from scipy.optimize import least_squares

    g = sorted(set(groups))
    G = np.array([[1.0 if gi == k else 0.0 for k in g] for gi in groups])
    X = np.column_stack([G, x])
    r = least_squares(lambda b: sigmoid(X @ b) - y, np.r_[np.zeros(len(g)), 1.0], method="lm", max_nfev=20000)
    res = sigmoid(X @ r.x) - y
    return float(1 - res @ res / ((y - y.mean()) ** 2).sum()), len(g)


def a4(R):
    x = np.log10([r["overlap0"] / r["m_e05"] for r in R])
    y = np.array([r["mit_P1"] for r in R])
    out = dict(pooled=dict(R2=logistic_r2(x, y)[0], n=len(R)))
    for lvl in ("L0", "L1"):
        sel = np.array([r["level"] == lvl for r in R])
        out[lvl] = dict(R2=logistic_r2(x[sel], y[sel])[0], n=int(sel.sum()))
    keep = np.array([not (r["level"] == "L0" and r["scenario"] == 7 and r["arm"] in ("D", "F")) for r in R])
    sel = keep & np.array([r["level"] == "L0" for r in R])
    out["L0_without_s7_D_F"] = dict(R2=logistic_r2(x[sel], y[sel])[0], n=int(sel.sum()))
    r2, k = fe_r2(x, y, [(r["level"], r["scenario"]) for r in R])
    out["scenario_fixed_effects"] = dict(R2=r2, n=len(R), groups=k)
    (OUT / "a4_bandshare.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    R = rows()
    s1 = a1_summary(a1(args.offline))
    s2, s3, s4 = a2(R), a3(R), a4(R)
    print("EXPLORATORY (not pre-registered)")
    if s1:
        for lvl, v in s1.items():
            d = v["drift"]
            print(f"A1 {lvl}: s pre-registered {v['s_preregistered']:.3f}; extended (prereg cal) "
                  f"{v['prereg']['s_extended']:.3f} [gates+ro {v['prereg']['s_gates_ro']:.3f}, T1 {v['prereg']['s_T1']:.3f}, "
                  f"T2 {v['prereg']['s_T2']:.3f}, length {v['prereg']['length_us']:.1f} us, mean idle "
                  f"{v['prereg']['mean_idle_us']:.1f} us]; extended (run-time cal) {v['runtime']['s_extended']:.3f}; "
                  f"observed {v['s_observed_P1_raw']:.3f}; gap explained (log) {v['prereg']['gap_explained_log']:.2f} / "
                  f"{v['runtime']['gap_explained_log']:.2f}")
            print(f"   drift ({d['run_utc']}): CZ {d['cz_prereg']:.2e} -> {d['cz_runtime']:.2e} on {d['cz_edges']} edges; "
                  f"readout {d['ro_prereg']:.2e} -> {d['ro_runtime']:.2e} on {d['measured']} qubits; "
                  f"T1 {d['t1_prereg_us']:.0f} -> {d['t1_runtime_us']:.0f} us; T2 {d['t2_prereg_us']:.0f} -> {d['t2_runtime_us']:.0f} us")
    print(f"A2: median retention (mitigated / ideal), n = {s2['n']}: approximation ratio "
          f"{s2['median_ratio_retention']:.3f} (gain {s2['median_gain_retention']:.3f}); per-shot P_opt {s2['median_P1_retention']:.3f}")
    for name in ("all", "predicted>=0.01", "all_without_L0s7_D_F"):
        print(f"A3 {name}: " + "; ".join(f"{v} rho {s3[name][v]['rho']:+.2f} (p {s3[name][v]['p']:.3f}, n {s3[name][v]['n']})"
                                         for v in ("wrong_pins", "pin_strength", "scenario")))
    for k, o in s3["outliers_L0_s7"].items():
        print(f"   outlier {k}: retention {o['retention']:.2f} (wrong pins {o['wrong_pins']}); other arms at L0 s7: "
              f"median {s3['median_retention_L0_s7_others']:.2f}")
    print(f"A4: band-share R^2 (K=1, mitigated): pooled {s4['pooled']['R2']:.3f} (n {s4['pooled']['n']}); "
          f"L0 {s4['L0']['R2']:.3f} (n {s4['L0']['n']}); L1 {s4['L1']['R2']:.3f} (n {s4['L1']['n']}); "
          f"scenario fixed effects {s4['scenario_fixed_effects']['R2']:.3f} ({s4['scenario_fixed_effects']['groups']} groups)")


if __name__ == "__main__":
    main()
