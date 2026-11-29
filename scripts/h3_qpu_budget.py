"""QPU-time budget for the planned hardware run (estimate only, no QPU calls).

Plan (scripts/h_plan.py): L0 and L1 x arms A, B, C-milp, C-oracle, D, E, F x
3 dose-span scenarios = 42 circuits at 4096 shots, plus one tensored readout
calibration pair (all |0>, all |1>) per level on the frozen layout = 4
circuits; one SamplerV2 job per level (2 jobs).

Timing model:
  CONSERVATIVE (the budget):  1.0 ms per shot flat (~4x nominal) + 10 s per job
  nominal (for reference):    per shot = rep_delay (backend default, 250 us)
                              + scheduled circuit duration on the frozen layout
                              + measurement, + 10 s per job
Budget: 8 min (h5 additionally refuses to submit above 300 s conservative).
If the conservative total exceeded it: cut scenarios first, then shots.

    python scripts/h3_qpu_budget.py [--backend ibm_kingston]   -> results/hardware/qpu_budget.csv
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402

BUDGET_S, H5_LIMIT_S = 8 * 60, 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ibm_kingston")
    args = ap.parse_args()
    size = P.plan_size()
    rows = [dict(model="conservative (budget)", **size, total_s=size["conservative_qpu_s"])]
    print(f"plan: {size['main_circuits']} circuits ({len(P.PLAN_LEVELS)} levels x {len(P.PLAN_ARMS)} arms x "
          f"{len(P.plan_scenario_ids())} scenarios) + {size['cal_circuits']} readout-calibration circuits, "
          f"{size['shots']} shots each, {size['jobs']} jobs")
    print(f"  conservative (1 ms/shot + 10 s/job): {size['conservative_qpu_s']:.0f} s "
          f"({size['conservative_qpu_s'] / 60:.2f} min)")

    fl = H.OUT / f"frozen_layout_{args.backend}.json"
    if fl.exists():
        from qiskit_ibm_runtime import QiskitRuntimeService

        backend = QiskitRuntimeService().backend(args.backend)
        rep = json.loads(fl.read_text())
        rep_delay = float(backend.configuration().default_rep_delay)
        meas = max(p.duration for p in backend.target["measure"].values() if p is not None and p.duration)
        shot_s = 0.0
        for level in P.PLAN_LEVELS:
            fr = rep["levels"][str(level)]
            for scen in P.plan_scenario_ids():
                for arm in P.PLAN_ARMS:
                    tq = P.transpile_frozen(P.logical_circuit(level, arm, scen), backend, fr)
                    shot_s += P.SHOTS * (rep_delay + tq.estimate_duration(backend.target, unit="s") + meas)
            shot_s += 2 * P.SHOTS * (rep_delay + meas)
        nominal = shot_s + size["jobs"] * P.JOB_OVERHEAD_S
        rows.append(dict(model=f"nominal ({backend.name} frozen layout)", **size, total_s=nominal))
        print(f"  nominal on {backend.name} (rep_delay {rep_delay * 1e6:.0f} us + circuit + measure, 10 s/job): "
              f"{nominal:.0f} s")
    else:
        print(f"  (nominal skipped: {fl.name} missing; run scripts/h3b_frozen_layout.py)")

    cons = size["conservative_qpu_s"]
    if cons <= BUDGET_S:
        print(f"conservative {cons:.0f} s <= {BUDGET_S} s budget: FITS ({BUDGET_S - cons:.0f} s headroom); "
              f"{'also' if cons <= H5_LIMIT_S else 'but NOT'} under h5's {H5_LIMIT_S} s submission limit")
    else:
        print("conservative total exceeds the budget; cuts (scenarios first, then shots):")
        n_s = len(P.plan_scenario_ids())
        n_per = len(P.PLAN_LEVELS) * len(P.PLAN_ARMS)
        for k, shots in [(k, P.SHOTS) for k in range(n_s - 1, 0, -1)] + [(1, 2048), (1, 1024)]:
            t = P.conservative_qpu_seconds(n_per * k + size["cal_circuits"], shots, size["jobs"])
            rows.append(dict(model=f"cut: {k} scenarios, {shots} shots", main_circuits=n_per * k,
                             cal_circuits=size["cal_circuits"], jobs=size["jobs"], shots=shots,
                             conservative_qpu_s=t, total_s=t))
            print(f"  {k} scenario(s), {shots} shots: {t:.0f} s")
            if t <= BUDGET_S:
                break
    H.write_csv(H.OUT / "qpu_budget.csv", rows)


if __name__ == "__main__":
    main()
