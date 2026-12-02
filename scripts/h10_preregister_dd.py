"""Pre-register hardware run 2 (DD test, replication, second device) from LIVE calibration. Submits nothing.

Builds the run-2 design (h9_dd_plan.design: frozen layouts, DD-off / DD-on ISA circuits on each device's
pinned calibration target, job order, ideal-simulator identity check), the budget (h9_dd_budget), and from
the LIVE calibration of both devices on the frozen qubits, per circuit:

  s_gate_readout = (1 - e2_layout)^N_CZ (1 - e_ro_layout)^n        (run 1's model, h4_preregister)
  s_extended     = prod_CZ(1 - e) prod_1q(1 - e) prod_meas(1 - e_ro) prod_q exp(-t_idle/T1) exp(-t_idle/T2)
                   (h8_exploratory.schedule_survival on the DD-off circuit; ASAP idle time)
  s_DD           = prod_CZ(1 - e) prod_1q(1 - e) prod_meas(1 - e_ro) prod_q exp(-t_idle/T1)
                   x prod_DD-pulses(1 - e_x)
  ASSUMPTION (s_DD): DD removes idle dephasing completely (the exp(-t/T2) factor is dropped) and does not
  suppress T1 (amplitude damping during the same idle time is kept); the added X pulses cost their own
  calibrated error. Idle time is taken from the DD-off schedule.

Predicted per-shot P_opt: P = s P_ideal + (1 - s) g / 2^n with s = s_extended (DD-off) or s_DD (DD-on).
These include readout loss (raw); the readout-mitigated prediction divides s by its readout factor.
Predicted arm ranking (mean over scenarios, mitigated) per device x level x condition; predicted band-share
R^2 (logistic LS on log10(overlap0 / m_e05)).

Writes results/hardware/run2/preregistration_dd.json and analysis_plan_dd.json and commits them ALONE
("hardware run2: pre-registered DD predictions and analysis plan"); prints the full commit hash.

    python scripts/h10_preregister_dd.py [--no-commit]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402
import h9_dd_budget as B  # noqa: E402
import h9_dd_plan as D  # noqa: E402
from h2_noise_prediction import logistic_r2  # noqa: E402
from h4_preregister import code_state, cz_key, git  # noqa: E402
from h8_exploratory import schedule_survival  # noqa: E402

PREREG = D.RUN2 / "preregistration_dd.json"
PLAN = D.RUN2 / "analysis_plan_dd.json"
RUN1_RESULTS = H.OUT / "hw_results.csv"
PINNED_SCRIPTS = ("h_common.py", "h_plan.py", "h2_noise_prediction.py", "h4_preregister.py", "h6_retrieve.py",
                  "h8_exploratory.py", "h9_dd_plan.py", "h9_dd_budget.py", "h10_preregister_dd.py",
                  "h11_submit_dd.py", "h12_retrieve_dd.py", "h13_dd_aer_dryrun.py")
COMMIT_MSG = "hardware run2: pre-registered DD predictions and analysis plan"


def sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def git_state() -> dict:
    untracked = git("ls-files", "--others", "--exclude-standard", "--", "scripts", "qguc").split()
    return dict(head=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"), **code_state(),
                untracked_code_files=untracked,
                script_sha256={f: sha256(H.ROOT / "scripts" / f) for f in PINNED_SCRIPTS},
                angles_plan_sha256=sha256(P.PLAN_ANGLES), run1_preregistration_sha256=sha256(D.RUN1_PREREG),
                run1_results_sha256=sha256(RUN1_RESULTS))


def versions() -> dict:
    import qiskit
    import qiskit_aer
    import qiskit_ibm_runtime
    import scipy

    return dict(python=sys.version.split()[0], qiskit=qiskit.__version__, qiskit_aer=qiskit_aer.__version__,
                qiskit_ibm_runtime=qiskit_ibm_runtime.__version__, numpy=np.__version__, scipy=scipy.__version__)


# ---- predictions -----------------------------------------------------------------------------------


def ls_s(pred, ideal, u) -> float:
    """Least-squares s of run 1's test 6: P - u = s (P_ideal - u)."""
    a, b = np.asarray(ideal) - np.asarray(u), np.asarray(pred) - np.asarray(u)
    return float(np.sum(a * b) / np.sum(a * a))


def device_predictions(backend, dev) -> dict:
    """Per-circuit survival factors and predictions from the LIVE calibration of ``backend``."""
    live = backend.target
    angles = P.plan_angles()
    cz = D.cz_name(live)
    per, levels = [], {}
    for level in P.PLAN_LEVELS:
        built = dev["_built"][level]
        edges, measured = set(), set()
        for b in built.values():
            off = b["off"]
            for ins in off.data:
                if ins.operation.num_qubits == 2:
                    edges.add(cz_key(live, tuple(off.find_bit(q).index for q in ins.qubits)))
            measured.update(b["measured"])
        e2 = float(np.median([live[cz][e].error for e in edges]))
        ero = float(np.median([live["measure"][(q,)].error for q in measured]))
        n_lay = len(dev["levels"][level]["frozen"]["initial_layout"])
        t1 = [live.qubit_properties[q].t1 for q in measured]
        t2 = [live.qubit_properties[q].t2 for q in measured]
        levels[f"L{level}"] = dict(median_cz_error_layout=e2, median_readout_error_layout=ero, cz_edges_used=len(edges),
                                   measured_union=sorted(measured), median_T1_us=float(np.median(t1)) * 1e6,
                                   median_T2_us=float(np.median(t2)) * 1e6)
        for (arm, scen), b in built.items():
            rec = angles[(level, arm, scen)]
            sv = schedule_survival(b["off"], live, b["measured"])
            ddx = float(np.prod([(1 - (live["x"][(int(q),)].error or 0.0)) ** k
                                 for q, k in b["placement"]["dd_x_per_qubit"].items()]))
            s_gr = (1 - e2) ** sv["n_cz"] * (1 - ero) ** n_lay
            s_ext = sv["s_extended"]
            s_dd = sv["s_cz"] * sv["s_1q"] * sv["s_ro"] * sv["s_T1"] * ddx
            u = len(rec["ground"]) / 2 ** rec["n"]
            pi = rec["p_opt_K1"]
            dep = lambda s: s * pi + (1 - s) * u  # noqa: E731
            per.append(dict(
                level=f"L{level}", arm=arm, scenario=scen, n=rec["n"], ideal_P1=pi, u=u,
                overlap0=rec["overlap0"], m_e05=rec["m_e05"], n_pinned_wrong=rec["n_pinned_wrong"],
                n_cz=sv["n_cz"], s_cz=sv["s_cz"], s_1q=sv["s_1q"], s_ro=sv["s_ro"], s_T1=sv["s_T1"], s_T2=sv["s_T2"],
                s_dd_pulses=ddx, dd_x_added=b["placement"]["dd_x_added"], length_us=sv["length_us"],
                mean_idle_us=sv["mean_idle_us"], s_gate_readout=s_gr, s_extended=s_ext, s_DD=s_dd,
                pred_off_raw=dep(s_ext), pred_on_raw=dep(s_dd),
                pred_off_mit=dep(s_ext / sv["s_ro"]), pred_on_mit=dep(s_dd / sv["s_ro"]),
                pred_gate_readout_raw=dep(s_gr), pred_gate_readout_mit=dep(s_gr / (1 - ero) ** n_lay)))
    return dict(levels=levels, per_circuit=per)


def summaries(per) -> dict:
    out = dict(ranking={}, implied_s={}, band_share_R2={}, dd_effect={})
    x_all = np.log10([p["overlap0"] / p["m_e05"] for p in per])
    for cond in ("off", "on"):
        for tag in ("mit", "raw"):
            y = np.array([p[f"pred_{cond}_{tag}"] for p in per])
            out["band_share_R2"][f"{cond}_{tag}_pooled"] = logistic_r2(x_all, y)[0]
        for L in ("L0", "L1"):
            lv = [p for p in per if p["level"] == L]
            mean = {a: float(np.mean([p[f"pred_{cond}_mit"] for p in lv if p["arm"] == a])) for a in P.PLAN_ARMS}
            out["ranking"][f"{L}_{cond}"] = dict(by_mean_predicted_mit_P1=sorted(P.PLAN_ARMS, key=lambda a: -mean[a]),
                                                 mean_predicted_mit_P1=mean)
            x = np.log10([p["overlap0"] / p["m_e05"] for p in lv])
            out["band_share_R2"][f"{cond}_mit_{L}"] = logistic_r2(x, np.array([p[f"pred_{cond}_mit"] for p in lv]))[0]
            for tag in ("mit", "raw"):
                out["implied_s"][f"{L}_{cond}_{tag}"] = ls_s([p[f"pred_{cond}_{tag}"] for p in lv],
                                                             [p["ideal_P1"] for p in lv], [p["u"] for p in lv])
    for L in ("L0", "L1"):
        lv = [p for p in per if p["level"] == L]
        out["implied_s"][f"{L}_gate_readout_raw"] = ls_s([p["pred_gate_readout_raw"] for p in lv],
                                                         [p["ideal_P1"] for p in lv], [p["u"] for p in lv])
    elig = [p for p in per if p["pred_off_mit"] >= 0.005]
    lr = [np.log(p["pred_on_mit"] / p["pred_off_mit"]) for p in elig]
    out["dd_effect"] = dict(median_log_ratio_mit=float(np.median(lr)), n_eligible=len(elig),
                            median_ratio_mit=float(np.exp(np.median(lr))))
    return out


# ---- analysis plan ---------------------------------------------------------------------------------


def analysis_plan(prereg_rel: str, created: str) -> dict:
    return dict(
        title="Pre-registered analysis plan for QGUC hardware run 2 (dynamical decoupling, replication, second device)",
        written_utc=created, preregistration=dict(file=prereg_rel),
        status="Written and committed together with the pre-registration, BEFORE any run-2 job was submitted.",
        rules=["Every test below is reported regardless of outcome.",
               "No test is added, dropped, or re-thresholded after data are seen.",
               "Any analysis not listed here is labelled EXPLORATORY wherever it is reported.",
               "A test whose data are missing (job not run, failed, or dropped by the budget) is reported as "
               "INCOMPLETE / NOT RUN, never re-defined."],
        metrics=dict(
            primary=dict(name="per-shot P_opt, readout-mitigated",
                         definition="probability mass on the exact ground state(s) after tensored readout mitigation "
                                    "from the SAME job's all-|0> / all-|1> calibration circuits (scripts/h6_retrieve.py "
                                    "confusion + mitigate: per measured physical qubit, inverse 2x2 confusion matrix; "
                                    "negatives clipped, renormalised)"),
            reported_alongside="per-shot P_opt, raw; every test is also computed on raw and printed; pass/fail on primary",
            shots=P.SHOTS, floor="before any logarithm, P is floored at 0.5 / shots = 1.22e-4",
            conditions="DD-off = run-1 ISA circuit; DD-on = same + ALAP X-X DD (preregistration_dd.json: dd_config)",
            predictions="preregistration_dd.json predictions[device].per_circuit: pred_{off,on}_{mit,raw}"),
        tests=[
            dict(id="T1", name="dd_effect", primary=True,
                 statistic="Per device, paired over all circuits (both levels, 7 arms x 3 scenarios x 2 levels = 42): "
                           "d = log(P_DD-on / P_DD-off), primary metric, restricted to circuits with P_DD-off >= 0.005. "
                           "One-sided Wilcoxon signed-rank test, H1: d > 0 (scipy.stats.wilcoxon(d, alternative='greater', "
                           "zero_method='wilcox')).",
                 min_P_off=0.005, alpha=0.01,
                 pass_rule="CONFIRMED if, on ibm_kingston, median d > 0 AND one-sided Wilcoxon p < 0.01; NOT CONFIRMED "
                           "otherwise. ibm_fez is computed and reported the same way (verdict reported, not part of "
                           "the T1 pass rule).", report="n eligible, median d, exp(median d), p, for both devices; raw too"),
            dict(id="T2", name="dd_closes_gap",
                 statistic="Per device x level x condition, implied s by least squares over the 21 circuits as run-1 "
                           "test 6: s = sum(a b) / sum(a^2), a = P_ideal - u, b = P_obs - u, u = g / 2^n; primary "
                           "(mitigated) and raw. Predicted s: the same estimator applied to the pre-registered "
                           "predictions (mitigated: pred_*_mit; raw: pred_*_raw).",
                 pass_rule="CONFIRMED if s_DD-on,observed > s_DD-off,observed (mitigated) at BOTH ibm_kingston levels; "
                           "NOT CONFIRMED otherwise.",
                 report="per device x level x condition: s_obs, s_pred, |log(s_obs / s_pred)| (each condition against "
                        "its own prediction: DD-off vs s_extended, DD-on vs s_DD), mitigated and raw; ibm_fez the same."),
            dict(id="T3", name="replication",
                 statistic="ibm_kingston DD-off vs run 1 (results/hardware/hw_results.csv, mit_P1), per circuit "
                           "(same 42 circuits, same layout, same transpiled circuits). ratio = P_run2 / P_run1 over "
                           "circuits with run-1 mitigated P_opt >= 0.005 (19 of 42); Spearman rho over all 42.",
                 min_P_run1=0.005, interval=[0.67, 1.5], spearman_threshold=0.8,
                 pass_rule="CONFIRMED if the median ratio lies in [0.67, 1.5] AND Spearman rho >= 0.8; NOT CONFIRMED "
                           "otherwise."),
            dict(id="T4", name="ranking",
                 statistic="Kendall tau-a between predicted (predictions.summaries.ranking[L_on].mean_predicted_mit_P1) "
                           "and observed (primary metric) per-shot P_opt across the 7 arms, each arm averaged over the 3 "
                           "scenarios, per level; DD-on; ibm_kingston. One-sided permutation p over all 7! orderings "
                           "reported.",
                 threshold=0.6,
                 pass_rule="CONFIRMED if tau >= 0.6 at both levels (ibm_kingston, DD-on); NOT CONFIRMED otherwise. "
                           "Reported also for DD-off and for ibm_fez (not part of the pass rule)."),
            dict(id="T5", name="band_share",
                 statistic="R^2 of the logistic least-squares fit (h2_noise_prediction.logistic_r2) of observed per-shot "
                           "P_opt (primary) on x = log10(overlap0 / m_e05), ibm_kingston DD-on, pooled over L0 and L1 "
                           "(42 circuits).",
                 threshold=0.8,
                 pass_rule="CONFIRMED if R^2 >= 0.8; NOT CONFIRMED otherwise. Reported also per level, for DD-off and "
                           "for ibm_fez, with the pre-registered predicted R^2."),
            dict(id="T6", name="cross_device",
                 statistic="Spearman rho of per-circuit P_opt (primary), ibm_kingston DD-on vs ibm_fez DD-on, 42 circuits.",
                 pass_rule="REPORTED only (no threshold).")])


# ---- main --------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-commit", action="store_true")
    args = ap.parse_args()
    from qiskit_ibm_runtime import QiskitRuntimeService

    svc = QiskitRuntimeService()
    backends = {n: svc.backend(n) for n in D.DEVICES}
    design = D.design(backends)
    pub = D.public(design)

    # budget (live account usage)
    usage = B.account_usage()
    r1 = B.run1_per_circuit_s()
    available = float(usage["usage_remaining_seconds"]) - B.RESERVE_S
    chosen, dropped = B.decide(available, r1["per_circuit_s"])
    cons, cons_dropped = B.decide(available, r1["per_circuit_s"], key="conservative_s")
    if chosen is None:
        raise SystemExit(f"budget: {dropped}")
    budget = dict(account=usage, run1=r1, reserve_s=B.RESERVE_S, available_s=available, binding_estimate="scaled_s",
                  per_circuit_s=r1["per_circuit_s"], full_plan=B.estimate(B.jobs_planned(), r1["per_circuit_s"]),
                  dropped=dropped, chosen=chosen,
                  if_conservative_were_binding=dict(dropped=cons_dropped, estimate=cons),
                  live_guard="h11 refuses a job if live remaining - (scaled estimates of jobs already submitted in the "
                             "same invocation) - (this job's scaled estimate) < reserve_s")
    print(f"budget: remaining {usage['usage_remaining_seconds']} s, available {available:.0f} s; binding (scaled) "
          f"{chosen['scaled_s']:.0f} s for {chosen['jobs']}; dropped {dropped or 'nothing'}; conservative "
          f"{chosen['conservative_s']:.0f} s")

    preds, devices = {}, {}
    angles = P.plan_angles()
    for name, backend in backends.items():
        dp = device_predictions(backend, design[name])
        dp["summaries"] = summaries(dp["per_circuit"])
        preds[name] = dp
        dev = pub[name]
        devices[name] = dict(
            live_calibration_utc=dev["live_calibration_utc"], pinned_calibration_utc=dev["pinned_calibration_utc"],
            pinned_note=("run 1's calibration: DD-off circuits are run 1's circuits exactly" if name == "ibm_kingston"
                         else "calibration at pre-registration (layout frozen on it)"),
            dd_config=dev["dd_config"], support_check=dev.get("support"),
            levels={f"L{lv}": dict(initial_layout=v["frozen"]["initial_layout"], opt_level=v["frozen"]["opt_level"],
                                   seed=v["frozen"]["seed"], frozen_detail=v["frozen"],
                                   calibration_qubits=v["measured_union"], same_circuits_as_run1=v["same_circuits_as_run1"],
                                   identity=dict(max_abs_diff=v["identity"]["max_abs_diff"], tol=v["identity"]["tol"],
                                                 max_P1_off_vs_exact=v["identity"]["max_P1_off_vs_exact"]),
                                   durations_s=v["durations_s"], calibration=dp["levels"][f"L{lv}"])
                    for lv, v in dev["levels"].items()})

    jobs = []
    for job in chosen["jobs"]:
        name, L = job.split(":")
        lv = int(L[1:])
        v = pub[name]["levels"][lv]
        circuits = []
        for key in v["order"]:
            arm, scen, cond = key.split("|")
            c = v["circuits"][f"{arm}|{scen}"]
            rec = angles[(lv, arm, int(scen))]
            circuits.append(dict(key=key, arm=arm, scenario=int(scen), condition=cond, measured=c["measured"],
                                 fingerprint=c[cond], dd_placement=c["placement"] if cond == "on" else None,
                                 gammas=rec["gammas"], betas=rec["betas"], c=rec["c"], ground=rec["ground"]))
        jobs.append(dict(job=job, device=name, level=lv, order=v["order"], order_seed=v["order_seed"],
                         calibration_qubits=v["measured_union"], n_circuits=len(v["order"]) + 2,
                         scaled_estimate_s=chosen["per_job_scaled_s"][job], circuits=circuits))

    created = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    doc = dict(
        created_utc=created, git=git_state(), versions=versions(),
        design=dict(levels=[f"L{lv}" for lv in P.PLAN_LEVELS], arms=list(P.PLAN_ARMS), scenarios=list(P.plan_scenario_ids()),
                    angles="results/hardware/angles_plan.jsonl (run 1's stored angles)", conditions=list(D.CONDITIONS),
                    shots=P.SHOTS, sampler="SamplerV2, job mode, one job per (device, level); options: "
                    "dynamical_decoupling.enable = False, twirling.enable_gates = False, twirling.enable_measure = False "
                    "(DD is explicit in the DD-on circuits)", order_seed=D.ORDER_SEED,
                    job_layout="42 main circuits in the recorded seeded random order, then cal0 (all |0>), cal1 (all |1>) "
                               "on the level's calibration_qubits", identity_tol=D.IDENTITY_TOL),
        devices=devices, budget=budget, jobs=jobs,
        model=dict(
            depolarising="P = s P_ideal + (1 - s) g / 2^n",
            s_gate_readout="(1 - e2_layout)^N_CZ (1 - e_ro_layout)^n (run 1; medians over the level's edges / measured qubits)",
            s_extended="prod_CZ(1-e) prod_1q(1-e) prod_meas(1-e_ro) prod_q exp(-t_idle/T1) exp(-t_idle/T2), DD-off ASAP "
                       "schedule (h8_exploratory.schedule_survival; exp(-t/T1) exp(-t/T2) double-counts part of T1: "
                       "upper bound on idle decay, as h8 A1)",
            s_DD="prod_CZ(1-e) prod_1q(1-e) prod_meas(1-e_ro) prod_q exp(-t_idle/T1) x prod_DD-pulses(1 - e_x)",
            assumption="DD-on: DD removes idle dephasing completely (exp(-t_idle/T2) dropped) and does not suppress T1 "
                       "(exp(-t_idle/T1) kept, same DD-off idle time); the DD X pulses cost their calibrated error.",
            mitigated="readout-mitigated prediction: s / s_ro (s_ro = prod_meas(1 - e_ro)); for s_gate_readout: "
                      "s / (1 - e_ro_layout)^n",
            calibration="LIVE calibration at pre-registration (devices[*].live_calibration_utc)"),
        predictions=preds)
    D.RUN2.mkdir(parents=True, exist_ok=True)
    PREREG.write_text(json.dumps(doc, indent=1, default=str))
    rel = str(PREREG.relative_to(H.ROOT)).replace("\\", "/")
    PLAN.write_text(json.dumps(analysis_plan(rel, created), indent=1))
    print(f"wrote {rel}, {PLAN.relative_to(H.ROOT)}")

    for name, dp in preds.items():
        print(f"\n{name} (live calibration {devices[name]['live_calibration_utc']})")
        for L, c in dp["levels"].items():
            lv = [p for p in dp["per_circuit"] if p["level"] == L]
            med = lambda k: float(np.median([p[k] for p in lv]))  # noqa: E731
            print(f"  {L}: CZ err {c['median_cz_error_layout']:.2e}, readout {c['median_readout_error_layout']:.2e}, "
                  f"T1 {c['median_T1_us']:.0f} us, T2 {c['median_T2_us']:.0f} us; median s: gate+ro "
                  f"{med('s_gate_readout'):.3f}, extended {med('s_extended'):.3f}, DD {med('s_DD'):.3f} "
                  f"(T1 {med('s_T1'):.3f}, T2 {med('s_T2'):.3f}, DD pulses {med('s_dd_pulses'):.3f})")
        s = dp["summaries"]
        for k, r in s["ranking"].items():
            print(f"  ranking {k}: " + " > ".join(f"{a} {r['mean_predicted_mit_P1'][a]:.4f}" for a in r["by_mean_predicted_mit_P1"]))
        print("  implied s (LS): " + ", ".join(f"{k} {v:.3f}" for k, v in s["implied_s"].items()))
        print("  band-share R^2: " + ", ".join(f"{k} {v:.3f}" for k, v in s["band_share_R2"].items()))
        print(f"  predicted DD effect: median log(P_on / P_off) {s['dd_effect']['median_log_ratio_mit']:+.3f} "
              f"(x{s['dd_effect']['median_ratio_mit']:.2f}) over {s['dd_effect']['n_eligible']} eligible circuits")

    if not args.no_commit:
        rels = [rel, str(PLAN.relative_to(H.ROOT)).replace("\\", "/")]
        if git("diff", "--cached", "--name-only"):
            raise SystemExit("refusing to commit: something is already staged")
        git("add", *rels)
        staged = sorted(git("diff", "--cached", "--name-only").split())
        if staged != sorted(rels):
            raise SystemExit(f"refusing to commit: staged {staged}")
        subprocess.run(["git", "commit", "-q", "-m", COMMIT_MSG + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"],
                       cwd=H.ROOT, check=True)
        print(f"committed: {git('rev-parse', 'HEAD')}")


if __name__ == "__main__":
    main()
