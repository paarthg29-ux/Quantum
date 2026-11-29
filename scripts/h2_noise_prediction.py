"""Noise prediction for the p = 1 circuits on a fake IBM Heron backend (simulation only).

(a) Global depolarising model. P_noisy = s P_ideal + (1 - s) / 2^n with
        s = (1 - e2)^N2 * (1 - e_ro)^n,
    e2 / e_ro = the backend's MEDIAN CZ / readout error, N2 = best transpiled
    CZ count of (level, arm) from h1 (results/hardware/transpile.csv). Under
    this model P(one shot is optimal) = s P1 + (1 - s) g / 2^n (g ground
    states), best-of-K = 1 - (1 - P1)^K (the exact tail formula of
    qguc.sampling summed over the ground block) and the ratio is
    s r + (1 - s) r_unif.
(b) Aer: AerSimulator.from_backend(fake backend) on the transpiled circuits
    (h1's best opt level / seed per (level, arm)), 8192 shots. Seeds 0, 1, 2
    at L0/L1 (exact density-matrix method; seeds only resample shots). L2
    (16q) needs per-shot trajectories (~2 min per run), so it runs ONE seed
    by default (--l2-seeds to change); its spread is the binomial SE.
(c) (a) vs (b): error of the model, and the effective s_eff that would make
    the model exact, s_eff = (r_aer - r_unif) / (r_ideal - r_unif).
(d) Detectability threshold s*_X. With a common s for every arm the model
    mixes each arm's distribution with the SAME uniform one, so
    P_X(s) - P_E(s) = s (P_X - P_E) never changes sign. s*_X is therefore the
    noise level below which the difference to arm E can no longer be RESOLVED:
    the smallest s with s |P_X - P_E| >= 3 sqrt(var_X + var_E), per-shot P_opt,
    N = 4096 shots per circuit, binomial variances at the noisy probabilities.
    Computed per scenario (the hardware compares arms within a scenario).
    SUPERSEDED definition (still printed in noise_summary.csv as s_star): the
    s at which arm X's noisy best-of-1024 falls to arm E's ideal best-of-1024,
        s* = (P1_E - u) / (P1_X - u),     u = g / 2^n,
    (best-of-K is monotone in P1, so the K = 1024 equation reduces to this),
    on the scenario-mean P1 per (level, arm). An arm with P1_X <= P1_E has no
    s* (it does not beat E even noiseless). "helps on device" = s_model > s*.
    s_eff is reported two ways: from P_opt, (P1_aer - u) / (P1_ideal - u),
    and from the ratio, which reacts differently to non-uniform noise.
(e) Band share: logistic least-squares fit of P_opt on log10(overlap0 / m_e05)
    across arms, levels and scenarios, ideal vs Aer-noisy, R^2 for K = 1024
    and K = 1.

    python scripts/h2_noise_prediction.py            # Aer runs (resumable) + analysis
    python scripts/h2_noise_prediction.py --no-aer   # analysis from stored runs only
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402

SHOTS, K = 8192, 1024
AER_RUNS = H.OUT / "aer_runs.jsonl"


def median_errors(backend):
    t = backend.target
    two_q = [o for o in t.operation_names if t.operation_from_name(o).num_qubits == 2]
    e2 = np.median([p.error for o in two_q for p in t[o].values() if p is not None and p.error is not None])
    ero = np.median([p.error for p in t["measure"].values() if p is not None and p.error is not None])
    return float(e2), float(ero), two_q


def best_transpile_settings():
    import csv

    with (H.OUT / "transpile.csv").open() as f:
        return {(int(r["level"][1:]), r["arm"]): r for r in csv.DictReader(f)}


def run_aer(backend, settings, l2_seeds):
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_aer import AerSimulator

    from qguc.hardware.build import to_qiskit

    done = set()
    if AER_RUNS.exists():
        for line in AER_RUNS.read_text().splitlines():
            r = json.loads(line)
            done.add((r["level"], r["arm"], r["scenario"], r["seed"]))
    sim = AerSimulator.from_backend(backend)
    angles = H.load_angles()
    for level in H.LEVELS:
        seeds = (0, 1, 2) if level < 2 else tuple(range(l2_seeds))
        for scen in H.scenarios(level):
            pb = H.problem(level, scen)
            for arm in H.ARMS:
                todo = [s for s in seeds if (level, arm, scen, s) not in done]
                if not todo:
                    continue
                st = settings[(level, arm)]
                rec = angles[(level, arm, scen)]
                pm = generate_preset_pass_manager(optimization_level=int(st["best_opt_level"]), backend=backend,
                                                  seed_transpiler=int(st["best_seed"]))
                tq = pm.run(to_qiskit(pb, arm, rec["gammas"], rec["betas"], c=rec["c"]))
                for seed in todo:
                    t0 = time.perf_counter()
                    res = sim.run(tq, shots=SHOTS, seed_simulator=seed).result()
                    counts = res.get_counts()
                    out = dict(level=level, arm=arm, scenario=scen, seed=seed, shots=SHOTS,
                               cz=H.two_qubit_ops(tq), method=res.results[0].metadata.get("method"),
                               wall_s=time.perf_counter() - t0, counts=counts)
                    with AER_RUNS.open("a") as f:
                        f.write(json.dumps(out) + "\n")
                    print(f"  aer L{level} s{scen:02d} {arm:>8} seed {seed}: {out['wall_s']:.1f} s "
                          f"({out['method']})", flush=True)


N_DETECT = 4096


def detect_threshold(p_x, p_e, u, n=N_DETECT, z=3.0):
    """Smallest s in (0, 1] with s |p_x - p_e| >= z sqrt(var_x + var_e), var = P(s)(1 - P(s)) / n,
    P(s) = s p + (1 - s) u (global depolarising). inf if not reached at s = 1."""
    s = np.linspace(1e-5, 1.0, 100_000)
    px, pe = s * p_x + (1 - s) * u, s * p_e + (1 - s) * u
    ok = s * abs(p_x - p_e) >= z * np.sqrt((px * (1 - px) + pe * (1 - pe)) / n)
    return float(s[np.argmax(ok)]) if ok.any() else float("inf")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logistic_r2(x, y):
    from scipy.optimize import least_squares

    X = np.column_stack([np.ones(len(x)), x])
    r = least_squares(lambda b: sigmoid(X @ b) - y, np.array([0.0, 1.0]), method="lm", max_nfev=20000)
    res = sigmoid(X @ r.x) - y
    tss = ((y - y.mean()) ** 2).sum()
    return float(1 - res @ res / tss) if tss > 0 else float("nan"), r.x.tolist()


def analyse(backend, settings):
    from qguc.hardware.build import counts_to_probs

    e2, ero, two_q = median_errors(backend)
    print(f"\nbackend {backend.name}: median {two_q} error e2 = {e2:.3e}, median readout error e_ro = {ero:.3e}")
    angles = H.load_angles()
    aer = {}
    for line in AER_RUNS.read_text().splitlines() if AER_RUNS.exists() else []:
        r = json.loads(line)
        aer.setdefault((r["level"], r["arm"], r["scenario"]), []).append(r)

    rows = []
    for (level, arm, scen), rec in sorted(angles.items()):
        pb = H.problem(level, scen)
        ev, n = pb.ev, pb.n
        g, u = len(ev.ground), len(ev.ground) / 2 ** n
        n2 = int(settings[(level, arm)]["cz"])
        s = (1 - e2) ** n2 * (1 - ero) ** n
        p1_dep = s * rec["p_opt_K1"] + (1 - s) * u
        row = dict(level=f"L{level}", n=n, arm=arm, scenario=scen, n_ground=g, cz=n2, s_model=s,
                   r_unif=rec["r_unif"], ideal_ratio=rec["ratio"], ideal_P1=rec["p_opt_K1"],
                   ideal_P1024=rec["p_opt_K1024"], dep_ratio=s * rec["ratio"] + (1 - s) * rec["r_unif"],
                   dep_P1=p1_dep, dep_P1024=1 - (1 - p1_dep) ** K,
                   overlap0=rec["overlap0"], m_e05=rec["m_e05"])
        runs = aer.get((level, arm, scen), [])
        if runs:
            P1s, ratios = [], []
            for r in runs:
                p = counts_to_probs(r["counts"], n)
                P1s.append(float(p[ev.ground].sum()))
                ratios.append(float(ev.ratio(p @ ev.E)))
            P1 = float(np.mean(P1s))
            se = float(np.std(P1s, ddof=1) / np.sqrt(len(P1s))) if len(P1s) > 1 else float(
                np.sqrt(P1 * (1 - P1) / (SHOTS * len(P1s))))
            row.update(aer_seeds=len(runs), aer_ratio=float(np.mean(ratios)), aer_P1=P1, aer_P1_se=se,
                       aer_P1024=1 - (1 - P1) ** K,
                       s_eff=(np.mean(ratios) - rec["r_unif"]) / (rec["ratio"] - rec["r_unif"]),
                       s_eff_P1=(P1 - u) / (rec["p_opt_K1"] - u))
        rows.append(row)

    H.write_csv(H.OUT / "noise_runs.csv", rows)

    # per (level, arm) summary: means over the 3 scenarios
    summ = []
    for level in H.LEVELS:
        for arm in H.ARMS:
            rs = [r for r in rows if r["level"] == f"L{level}" and r["arm"] == arm]
            m = lambda k, rs=rs: float(np.mean([r[k] for r in rs])) if all(k in r for r in rs) else float("nan")  # noqa: E731
            summ.append(dict(level=f"L{level}", n=rs[0]["n"], arm=arm, cz=rs[0]["cz"], s_model=m("s_model"),
                             s_eff_ratio=m("s_eff"), s_eff_P1=m("s_eff_P1"),
                             ideal_ratio=m("ideal_ratio"), dep_ratio=m("dep_ratio"), aer_ratio=m("aer_ratio"),
                             ideal_P1=m("ideal_P1"), dep_P1=m("dep_P1"), aer_P1=m("aer_P1"),
                             ideal_P1024=m("ideal_P1024"), dep_P1024=m("dep_P1024"), aer_P1024=m("aer_P1024")))
    # (d) detectability threshold, per scenario, then summarised per (level, arm)
    byk = {(r["level"], r["arm"], r["scenario"]): r for r in rows}
    for r in rows:
        e = byk[(r["level"], "E", r["scenario"])]
        u = r["n_ground"] / 2 ** r["n"]
        r["s_detect"] = detect_threshold(r["ideal_P1"], e["ideal_P1"], u) if r["arm"] != "E" else float("nan")
        r["sign_vs_E"] = "" if r["arm"] == "E" else ("X>E" if r["ideal_P1"] > e["ideal_P1"] else "X<E")
    H.write_csv(H.OUT / "noise_runs.csv", rows)
    for r in summ:
        ss = [x["s_detect"] for x in rows if x["level"] == r["level"] and x["arm"] == r["arm"]]
        sg = [x["sign_vs_E"] for x in rows if x["level"] == r["level"] and x["arm"] == r["arm"]]
        r["s_detect_per_scenario"] = json.dumps([round(v, 4) if np.isfinite(v) else None for v in ss])
        r["sign_vs_E_per_scenario"] = json.dumps(sg)
        r["s_detect_median"] = float(np.median([v if np.isfinite(v) else np.inf for v in ss])) if r["arm"] != "E" else float("nan")
    # SUPERSEDED break-even (kept for the record): arm X noisy = arm E ideal, on scenario-mean P1
    for r in summ:
        e = next(x for x in summ if x["level"] == r["level"] and x["arm"] == "E")
        u = float(np.mean([x["n_ground"] / 2 ** x["n"] for x in rows if x["level"] == r["level"]]))
        if r["arm"] == "E":
            r.update(s_star=float("nan"), s_star_note="reference arm")
        elif r["ideal_P1"] <= e["ideal_P1"]:
            r.update(s_star=float("nan"), s_star_note="never helps: below arm E even noiseless")
        else:
            r.update(s_star=(e["ideal_P1"] - u) / (r["ideal_P1"] - u), s_star_note="")
        r["s_device_vs_s_star"] = ("helps on device" if np.isfinite(r["s_star"]) and r["s_model"] > r["s_star"]
                                   else ("" if not np.isfinite(r["s_star"]) else "does NOT help on device"))
    H.write_csv(H.OUT / "noise_summary.csv", summ)

    print("\n(a)+(b) per level x arm, means over 3 scenarios  [ideal | depolarising model | Aer]")
    print(f"  {'':3} {'arm':>8} {'cz':>4} {'s_mod':>6} {'s_P1':>6} {'s_rat':>6} | {'ratio i/d/aer':^23} | "
          f"{'P_opt K=1 i/d/aer':^26} | {'P_opt K=1024 i/d/aer':^23}")
    for r in summ:
        print(f"  {r['level']:3} {r['arm']:>8} {r['cz']:4d} {r['s_model']:6.3f} {r['s_eff_P1']:6.3f} "
              f"{r['s_eff_ratio']:6.3f} | "
              f"{r['ideal_ratio']:.4f} {r['dep_ratio']:.4f} {r['aer_ratio']:.4f} | "
              f"{r['ideal_P1']:.5f} {r['dep_P1']:.5f} {r['aer_P1']:.5f} | "
              f"{r['ideal_P1024']:.4f} {r['dep_P1024']:.4f} {r['aer_P1024']:.4f}")

    have = [r for r in rows if "aer_P1" in r]
    if have:
        err = lambda a, b: np.array([r[a] - r[b] for r in have])  # noqa: E731
        rel = np.array([(r["dep_P1"] - r["aer_P1"]) / r["aer_P1"] for r in have if r["aer_P1"] > 0])
        print("\n(c) depolarising model minus Aer, over all", len(have), "(level, arm, scenario) points:")
        for lab, a, b in (("ratio", "dep_ratio", "aer_ratio"), ("P_opt K=1", "dep_P1", "aer_P1"),
                          ("P_opt K=1024", "dep_P1024", "aer_P1024")):
            d = err(a, b)
            print(f"  {lab:>13}: mean {d.mean():+.4f}, mean |.| {np.abs(d).mean():.4f}, max |.| {np.abs(d).max():.4f}")
        print(f"  P_opt K=1 relative error (model - Aer) / Aer: median {np.median(rel):+.1%}, "
              f"range [{rel.min():+.1%}, {rel.max():+.1%}]")
        for level in H.LEVELS:
            pts = [r for r in have if r["level"] == f"L{level}"]
            if pts:
                sp = [r["s_eff_P1"] for r in pts if r["arm"] not in ("F",)]  # F: P1 ~ u, ratio unstable
                print(f"  L{level}: s_model {np.mean([r['s_model'] for r in pts]):.3f} | s_eff from Aer P_opt "
                      f"(median over arms except F) {np.median(sp):.3f} | s_eff from Aer ratio "
                      f"{np.mean([r['s_eff'] for r in pts]):.3f}")

    print(f"\n(d) detectability threshold s*_X: smallest s with s |P_X - P_E| >= 3 sqrt(var_X + var_E), per-shot "
          f"P_opt, N = {N_DETECT} shots per circuit, binomial variances at the noisy P(s) = s P + (1 - s) u.")
    print("    Per scenario (3 representative scenarios); 'never' = not detectable even at s = 1; sign = X vs E.")
    for r in summ:
        if r["arm"] != "E":
            ss = json.loads(r["s_detect_per_scenario"])
            sg = json.loads(r["sign_vs_E_per_scenario"])
            cells = ", ".join(f"{'never' if v is None else f'{v:.3f}'} ({g})" for v, g in zip(ss, sg))
            med = r["s_detect_median"]
            verdict = ("detectable on device" if med <= r["s_model"] else "NOT detectable on device (median)")
            print(f"  {r['level']} {r['arm']:>8}: median {'never' if not np.isfinite(med) else f'{med:.3f}'} | "
                  f"{cells} | device s_model {r['s_model']:.3f}: {verdict}")
    H.write_csv(H.OUT / "noise_summary.csv", summ)

    print("\n(e) band share: logistic LS fit of P_opt on log10(overlap0 / m_e05), all arms x levels x scenarios")
    bs = []
    for K_, ki, ka in ((1024, "ideal_P1024", "aer_P1024"), (1, "ideal_P1", "aer_P1")):
        pts = [r for r in rows if ka in r]
        x = np.log10([r["overlap0"] / r["m_e05"] for r in pts])
        r2i, bi = logistic_r2(x, np.array([r[ki] for r in pts]))
        r2n, bn = logistic_r2(x, np.array([r[ka] for r in pts]))
        r2d, _ = logistic_r2(x, np.array([r[ki.replace("ideal", "dep")] for r in pts]))
        bs.append(dict(K=K_, points=len(pts), R2_ideal=r2i, R2_noisy_aer=r2n, R2_depolarising=r2d,
                       coef_ideal=json.dumps(bi), coef_noisy=json.dumps(bn)))
        print(f"  K={K_:4d}: {len(pts)} points; R^2 ideal {r2i:.3f} | Aer-noisy {r2n:.3f} | depolarising model {r2d:.3f}")
    for level in H.LEVELS:
        pts = [r for r in rows if "aer_P1" in r and r["level"] == f"L{level}"]
        if len(pts) > 3:
            x = np.log10([r["overlap0"] / r["m_e05"] for r in pts])
            r2i, _ = logistic_r2(x, np.array([r["ideal_P1"] for r in pts]))
            r2n, _ = logistic_r2(x, np.array([r["aer_P1"] for r in pts]))
            bs.append(dict(K=f"1 (L{level} only)", points=len(pts), R2_ideal=r2i, R2_noisy_aer=r2n,
                           R2_depolarising=float("nan"), coef_ideal="", coef_noisy=""))
            print(f"  K=1, L{level} only: {len(pts)} points; R^2 ideal {r2i:.3f} | Aer-noisy {r2n:.3f}")
    H.write_csv(H.OUT / "bandshare_noise.csv", bs)
    sat = np.mean([r["ideal_P1024"] > 0.999 for r in rows])
    print(f"  note: {sat:.0%} of points have ideal best-of-1024 > 0.999 (saturated)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-aer", action="store_true")
    ap.add_argument("--l2-seeds", type=int, default=1)
    args = ap.parse_args()
    backend = H.fake_backend()
    print(f"backend: {backend.name} ({type(backend).__name__})")
    settings = best_transpile_settings()
    if not args.no_aer:
        run_aer(backend, settings, args.l2_seeds)
    analyse(backend, settings)


if __name__ == "__main__":
    main()
