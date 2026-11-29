"""Pre-register the hardware predictions from LIVE calibration (reads calibration only, no jobs).

For ibm_kingston, ibm_fez and ibm_marrakesh: freeze one layout per plan level
(h_plan.freeze_layout on the live target), transpile every plan circuit onto
it, and compute the global fidelity from the live calibration of the
FROZEN-LAYOUT qubits only:
    e2   = median live CZ error over the CZ edges the level's circuits use
    e_ro = median live readout error over the measured qubits
    s    = (1 - e2)^N_CZ (1 - e_ro)^n        (per circuit; N_CZ from its transpile)
(also recorded: s_product = prod over the circuit's CZ gates (1 - e_edge) x
prod over measured qubits (1 - e_q)). The backend with the highest
geometric-mean s over the plan levels is chosen; all three are reported.

Predictions (per arm per scenario): ideal per-shot P_opt (exact simulator at
the plan angles), depolarising prediction s P + (1 - s) g / 2^n, best-of-1024,
approximation ratio; per-level arm ranking by mean predicted P_opt; the
detectability threshold against arm E; the predicted band-share R^2.

Writes results/hardware/preregistration.json and commits it ALONE
("hardware: pre-registered predictions"); prints the commit hash.

    python scripts/h4_preregister.py [--no-commit]
"""

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402
from h2_noise_prediction import detect_threshold, logistic_r2  # noqa: E402

BACKENDS = ("ibm_kingston", "ibm_fez", "ibm_marrakesh")
PREREG = H.OUT / "preregistration.json"
K = 1024


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=H.ROOT, capture_output=True, text=True, check=True).stdout.strip()


def code_state() -> dict:
    """Tracked files under scripts/ and qguc/ that differ from HEAD (untracked files ignored), and
    whether those differences are whitespace-only (git diff -w)."""
    files = git("diff", "--name-only", "HEAD", "--", "scripts", "qguc").split()
    ws_only = subprocess.run(["git", "diff", "-w", "--quiet", "HEAD", "--", "scripts", "qguc"],
                             cwd=H.ROOT).returncode == 0
    return dict(code_dirty_files=files, code_dirty_whitespace_only=bool(files) and ws_only)


def cz_key(target, edge):
    """The target's key for a CZ on ``edge`` (CZ is symmetric; a target may list one direction)."""
    if edge in target["cz"]:
        return edge
    if edge[::-1] in target["cz"]:
        return edge[::-1]
    raise KeyError(f"no CZ on {edge} in the target")


def backend_plan(backend) -> dict:
    """Frozen layouts, per-circuit transpile stats and live-calibration s for one backend."""
    t = backend.target
    props = backend.properties()
    out = dict(backend=backend.name, calibration_timestamp=props.last_update_date.astimezone(dt.timezone.utc).isoformat()
               if props is not None else None, levels={})
    for level in P.PLAN_LEVELS:
        fr = P.freeze_layout(backend, level)
        circuits, edges, measured = [], set(), set()
        for scen in P.plan_scenario_ids():
            for arm in P.PLAN_ARMS:
                tq = P.transpile_frozen(P.logical_circuit(level, arm, scen), backend, fr)
                cz_edges = [cz_key(t, tuple(tq.find_bit(q).index for q in ins.qubits))
                            for ins in tq.data if ins.operation.num_qubits == 2]
                mq = P.measured_qubits(tq)
                edges.update(cz_edges)
                measured.update(mq)
                e_prod = float(np.prod([1 - t["cz"][e].error for e in cz_edges]))
                r_prod = float(np.prod([1 - t["measure"][(q,)].error for q in mq]))
                circuits.append(dict(arm=arm, scenario=scen, cz=len(cz_edges), cz_depth=H.two_qubit_depth(tq),
                                     depth=tq.depth(), measured=mq, s_product=e_prod * r_prod))
        e2 = float(np.median([t["cz"][e].error for e in edges]))
        ero = float(np.median([t["measure"][(q,)].error for q in measured]))
        n = len(fr["initial_layout"])
        for c in circuits:
            c["s"] = (1 - e2) ** c["cz"] * (1 - ero) ** n
        fr.update(n=n, median_cz_error_layout=e2, median_readout_error_layout=ero, cz_edges_used=len(edges),
                  measured_union=sorted(measured), circuits=circuits,
                  s_level=float(np.median([c["s"] for c in circuits])),
                  device_median_cz_error=float(np.median([p.error for p in t["cz"].values() if p and p.error is not None])),
                  device_median_readout_error=float(np.median([p.error for p in t["measure"].values()
                                                               if p and p.error is not None])))
        out["levels"][str(level)] = fr
    out["s_geomean"] = float(np.exp(np.mean([np.log(out["levels"][str(lv)]["s_level"]) for lv in P.PLAN_LEVELS])))
    return out


def predictions(chosen) -> dict:
    angles = P.plan_angles()
    per, rank, detect = [], {}, []
    for level in P.PLAN_LEVELS:
        fr = chosen["levels"][str(level)]
        circ = {(c["arm"], c["scenario"]): c for c in fr["circuits"]}
        for scen in P.plan_scenario_ids():
            for arm in P.PLAN_ARMS:
                rec, c = angles[(level, arm, scen)], circ[(arm, scen)]
                u = len(rec["ground"]) / 2 ** rec["n"]
                dep = c["s"] * rec["p_opt_K1"] + (1 - c["s"]) * u
                per.append(dict(level=level, arm=arm, scenario=scen, n=rec["n"], s=c["s"], s_product=c["s_product"],
                                ideal_P1=rec["p_opt_K1"], dep_P1=dep, dep_P1_s_product=c["s_product"] * rec["p_opt_K1"]
                                + (1 - c["s_product"]) * u, ideal_P1024=rec["p_opt_K1024"], dep_P1024=1 - (1 - dep) ** K,
                                ideal_ratio=rec["ratio"], dep_ratio=c["s"] * rec["ratio"] + (1 - c["s"]) * rec["r_unif"],
                                uniform_P1=u, overlap0=rec["overlap0"], m_e05=rec["m_e05"],
                                n_pinned_wrong=rec["n_pinned_wrong"]))
        lv = [p for p in per if p["level"] == level]
        mean = {a: float(np.mean([p["dep_P1"] for p in lv if p["arm"] == a])) for a in P.PLAN_ARMS}
        rank[f"L{level}"] = dict(by_mean_predicted_P1=sorted(P.PLAN_ARMS, key=lambda a: -mean[a]), mean_predicted_P1=mean,
                                 per_scenario={str(s): sorted(P.PLAN_ARMS, key=lambda a: -next(
                                     p["dep_P1"] for p in lv if p["arm"] == a and p["scenario"] == s))
                                     for s in P.plan_scenario_ids()})
        for scen in P.plan_scenario_ids():
            e = next(p for p in lv if p["arm"] == "E" and p["scenario"] == scen)
            for p in lv:
                if p["scenario"] == scen and p["arm"] != "E":
                    s_star = detect_threshold(p["ideal_P1"], e["ideal_P1"], p["uniform_P1"])
                    detect.append(dict(level=level, arm=p["arm"], scenario=scen, s_star=s_star if np.isfinite(s_star) else None,
                                       s_device=p["s"], detectable=bool(np.isfinite(s_star) and p["s"] >= s_star),
                                       sign="X>E" if p["ideal_P1"] > e["ideal_P1"] else "X<E"))
    x = np.log10([p["overlap0"] / p["m_e05"] for p in per])
    r2 = {k: logistic_r2(x, np.array([p[k] for p in per]))[0] for k in ("ideal_P1", "dep_P1", "ideal_P1024", "dep_P1024")}
    return dict(per_circuit=per, ranking=rank, detectability_vs_E=detect,
                band_share_R2=dict(x="log10(overlap0 / m_e05)", fit="logistic least squares", points=len(per),
                                   K1_ideal=r2["ideal_P1"], K1_predicted=r2["dep_P1"],
                                   K1024_ideal=r2["ideal_P1024"], K1024_predicted=r2["dep_P1024"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-commit", action="store_true")
    args = ap.parse_args()
    from qiskit_ibm_runtime import QiskitRuntimeService

    svc = QiskitRuntimeService()
    plans = {}
    for name in BACKENDS:
        b = svc.backend(name)
        plans[name] = backend_plan(b)
        lv = plans[name]["levels"]
        print(f"{name}: calibration {plans[name]['calibration_timestamp']}; " + "; ".join(
            f"L{k}: layout CZ err {v['median_cz_error_layout']:.2e} (device {v['device_median_cz_error']:.2e}), "
            f"readout {v['median_readout_error_layout']:.2e} (device {v['device_median_readout_error']:.2e}), "
            f"CZ {sorted({c['cz'] for c in v['circuits']})}, s {v['s_level']:.3f}" for k, v in lv.items())
            + f"; geomean s {plans[name]['s_geomean']:.3f}", flush=True)
    chosen = max(plans.values(), key=lambda p: p["s_geomean"])
    print(f"chosen: {chosen['backend']} (highest predicted s)")

    pred = predictions(chosen)
    angles = P.plan_angles()
    size = P.plan_size()
    manifest = {}
    for level in P.PLAN_LEVELS:
        fr = chosen["levels"][str(level)]
        manifest[f"L{level}"] = dict(
            initial_layout=fr["initial_layout"], opt_level=fr["opt_level"], seed=fr["seed"],
            calibration_qubits=fr["measured_union"],
            circuits=[dict(arm=a, scenario=s, gammas=angles[(level, a, s)]["gammas"], betas=angles[(level, a, s)]["betas"],
                           c=angles[(level, a, s)]["c"], ground=angles[(level, a, s)]["ground"],
                           expected_cz=next(c["cz"] for c in fr["circuits"] if c["arm"] == a and c["scenario"] == s),
                           expected_measured=next(c["measured"] for c in fr["circuits"] if c["arm"] == a and c["scenario"] == s))
                      for s in P.plan_scenario_ids() for a in P.PLAN_ARMS])
    doc = dict(
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        code_commit=git("rev-parse", "HEAD"), **code_state(),
        backend=chosen["backend"], calibration_timestamp=chosen["calibration_timestamp"],
        plan=dict(levels=[f"L{lv}" for lv in P.PLAN_LEVELS], arms=list(P.PLAN_ARMS), scenarios=P.plan_scenarios(),
                  scenario_pool=dict(seed=H.SCEN_SEED, size=P.PLAN_POOL, n_hours=H.N_HOURS), eps=H.EPS, p=H.P,
                  sampler="SamplerV2, job mode, one job per level, no twirling, no DD", **size),
        layout={f"L{k}": dict(initial_layout=v["initial_layout"], opt_level=v["opt_level"], seed=v["seed"],
                              measured_qubits=v["measured_union"], cz_per_arm={a: sorted({c["cz"] for c in v["circuits"]
                                                                                         if c["arm"] == a}) for a in P.PLAN_ARMS})
                for k, v in chosen["levels"].items()},
        s_per_level={f"L{k}": dict(s_median_over_circuits=v["s_level"], median_cz_error_layout=v["median_cz_error_layout"],
                                   median_readout_error_layout=v["median_readout_error_layout"],
                                   cz_edges_used=v["cz_edges_used"]) for k, v in chosen["levels"].items()},
        backends_compared={n: dict(calibration_timestamp=p["calibration_timestamp"], s_geomean=p["s_geomean"],
                                   s_per_level={f"L{k}": v["s_level"] for k, v in p["levels"].items()},
                                   layouts={f"L{k}": v["initial_layout"] for k, v in p["levels"].items()})
                           for n, p in plans.items()},
        model="P_noisy = s P_ideal + (1 - s) g / 2^n; s = (1 - e2_layout)^N_CZ (1 - e_ro_layout)^n",
        predictions=pred, manifest=manifest)
    PREREG.write_text(json.dumps(doc, indent=1))
    print(f"wrote {PREREG.relative_to(H.ROOT)}")
    for lv, r in pred["ranking"].items():
        print(f"  predicted ranking {lv}: " + " > ".join(f"{a} ({r['mean_predicted_P1'][a]:.4f})"
                                                       for a in r["by_mean_predicted_P1"]))
    b = pred["band_share_R2"]
    print(f"  band-share R^2: K=1 ideal {b['K1_ideal']:.3f} predicted {b['K1_predicted']:.3f}; "
          f"K=1024 ideal {b['K1024_ideal']:.3f} predicted {b['K1024_predicted']:.3f}")

    if not args.no_commit:
        git("add", str(PREREG.relative_to(H.ROOT)))
        staged = git("diff", "--cached", "--name-only").split()
        if staged != [str(PREREG.relative_to(H.ROOT)).replace("\\", "/")]:
            raise SystemExit(f"refusing to commit: other files are staged {staged}")
        subprocess.run(["git", "commit", "-q", "-m", "hardware: pre-registered predictions\n\n"
                        "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], cwd=H.ROOT, check=True)
        print(f"committed: {git('rev-parse', 'HEAD')}")


if __name__ == "__main__":
    main()
