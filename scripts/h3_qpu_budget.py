"""QPU-time budget for the planned hardware run (estimate only, no QPU calls).

Plan: L0 and L1 x arms A, C-milp, D, F x 3 representative scenarios, 4096
shots per circuit, plus readout-calibration circuits, on a Heron device.

Timing model (IBM "quantum seconds" are dominated by the shot loop and a
per-job overhead):
    per shot  = rep_delay + circuit duration + measurement
                nominal:      the backend's default rep_delay (250 us) + the
                              scheduled duration of the transpiled circuit
                              (h1's best settings) + measure
                CONSERVATIVE: 1.0 ms per shot, flat (~4x nominal; covers
                              reset, longer rep_delay, compile-time and
                              classical latency)
    per job   = 10 s overhead (conservative); circuits of one level are
                submitted as ONE Sampler job (one PUB per circuit)
    readout calibration: 2 circuits (all |0>, all |1>) per distinct
                physical layout, 4096 shots each. Layouts are read off the
                transpiled circuits; fixing one initial_layout per level
                (recommended) makes it 2 per level.
Budget: 8 minutes. If the conservative total exceeds it, cut scenarios first
(3 -> 2 -> 1), then shots (4096 -> 2048 -> 1024).

    python scripts/h3_qpu_budget.py  -> results/hardware/qpu_budget.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402

PLAN_LEVELS, PLAN_ARMS, SHOTS = (0, 1), ("A", "C-milp", "D", "F"), 4096
CONSERVATIVE_SHOT_S, JOB_OVERHEAD_S, BUDGET_S = 1.0e-3, 10.0, 8 * 60
CAL_PER_LAYOUT = 2


def circuits(backend):
    """[(level, arm, scenario, duration_s, layout)] for the plan, transpiled with h1's best settings."""
    import csv

    from qiskit.transpiler import generate_preset_pass_manager

    from qguc.hardware.build import to_qiskit

    with (H.OUT / "transpile.csv").open() as f:
        best = {(int(r["level"][1:]), r["arm"]): r for r in csv.DictReader(f)}
    angles, out = H.load_angles(), []
    for level in PLAN_LEVELS:
        for scen in H.scenarios(level):
            pb = H.problem(level, scen)
            for arm in PLAN_ARMS:
                st, rec = best[(level, arm)], angles[(level, arm, scen)]
                tq = generate_preset_pass_manager(optimization_level=int(st["best_opt_level"]), backend=backend,
                                                  seed_transpiler=int(st["best_seed"])).run(
                    to_qiskit(pb, arm, rec["gammas"], rec["betas"], c=rec["c"]))
                layout = tuple(tq.layout.final_index_layout())
                out.append((level, arm, scen, tq.estimate_duration(backend.target, unit="s"), layout))
    return out


def total(circs, n_scen, shots, per_shot, rep_delay, measure_s):
    """Seconds for the plan restricted to the first n_scen scenarios per level."""
    keep = [c for c in circs if H.scenarios(c[0]).index(c[2]) < n_scen]
    layouts = {(c[0], c[4]) for c in keep}
    n_cal = CAL_PER_LAYOUT * len(layouts)
    if per_shot is None:  # nominal: per-circuit duration
        shot_s = sum(shots * (rep_delay + d + measure_s) for *_, d, _ in keep)
        shot_s += n_cal * shots * (rep_delay + measure_s)
    else:
        shot_s = (len(keep) + n_cal) * shots * per_shot
    jobs = len({c[0] for c in keep})
    return dict(circuits=len(keep), cal_circuits=n_cal, distinct_layouts=len(layouts), jobs=jobs,
                shots=shots, shot_s=shot_s, overhead_s=jobs * JOB_OVERHEAD_S, total_s=shot_s + jobs * JOB_OVERHEAD_S)


def main():
    backend = H.fake_backend()
    rep_delay = float(backend.configuration().default_rep_delay)
    measure_s = max(p.duration for p in backend.target["measure"].values() if p is not None and p.duration)
    circs = circuits(backend)
    print(f"backend {backend.name}: default rep_delay {rep_delay * 1e6:.0f} us, measure {measure_s * 1e6:.2f} us; "
          f"circuit durations {min(c[3] for c in circs) * 1e6:.1f}-{max(c[3] for c in circs) * 1e6:.1f} us")
    rows = []
    for label, per_shot in (("nominal", None), ("conservative", CONSERVATIVE_SHOT_S)):
        r = total(circs, 3, SHOTS, per_shot, rep_delay, measure_s)
        rows.append(dict(model=label, scenarios=3, **r))
        print(f"  {label:>12}: {r['circuits']} circuits + {r['cal_circuits']} readout-cal ({r['distinct_layouts']} "
              f"layouts) x {SHOTS} shots in {r['jobs']} jobs: shots {r['shot_s']:.0f} s + overhead "
              f"{r['overhead_s']:.0f} s = {r['total_s']:.0f} s ({r['total_s'] / 60:.2f} min)")
    # sensitivity: every circuit its own job, fixed-layout calibration not possible
    worst = total(circs, 3, SHOTS, CONSERVATIVE_SHOT_S, rep_delay, measure_s)
    n_jobs = worst["circuits"] + worst["cal_circuits"]
    worst.update(jobs=n_jobs, overhead_s=n_jobs * JOB_OVERHEAD_S, total_s=worst["shot_s"] + n_jobs * JOB_OVERHEAD_S)
    rows.append(dict(model="conservative, one job per circuit", scenarios=3, **worst))
    print(f"  sensitivity, one job per circuit: {worst['total_s']:.0f} s ({worst['total_s'] / 60:.2f} min)")

    cons = rows[1]
    if cons["total_s"] <= BUDGET_S:
        print(f"\nconservative total {cons['total_s']:.0f} s <= {BUDGET_S} s budget: FITS "
              f"({BUDGET_S - cons['total_s']:.0f} s headroom); no cut needed.")
    else:
        print(f"\nconservative total {cons['total_s']:.0f} s exceeds {BUDGET_S} s; cutting scenarios first, then shots:")
        for n_scen, shots in ((2, SHOTS), (1, SHOTS), (1, 2048), (1, 1024)):
            r = total(circs, n_scen, shots, CONSERVATIVE_SHOT_S, rep_delay, measure_s)
            rows.append(dict(model=f"cut: {n_scen} scenarios, {shots} shots", scenarios=n_scen, **r))
            print(f"  {n_scen} scenario(s), {shots} shots: {r['total_s']:.0f} s")
            if r["total_s"] <= BUDGET_S:
                print("  -> fits")
                break
    H.write_csv(H.OUT / "qpu_budget.csv", rows)


if __name__ == "__main__":
    main()
