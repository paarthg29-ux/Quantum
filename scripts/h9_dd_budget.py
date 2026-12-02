"""QPU-time budget for hardware run 2 (reads account usage only; submits nothing).

Account: QiskitRuntimeService().usage() -> used / limit / remaining QPU seconds in the current usage window
(on this plan a rolling 28-day window, so run 1's ~54 s stay counted until ~2026-12-27).

Estimates for run 2 (h9_dd_plan: 4 jobs = (kingston, fez) x (L0, L1), each 42 main + 2 calibration = 44
circuits x 4096 shots):
  SCALED (binding): run 1's measured charge per circuit (27 s per 23-circuit job, from the job metadata in
                    results/hardware/exploratory/a1_calibration.json) x circuits per job.
  CONSERVATIVE (reported): 1 ms per shot + 10 s per job (h_plan.conservative_qpu_seconds).
The binding estimate must fit within remaining - 60 s reserve; if not, drop fez L1 first, then fez entirely.
The scaled estimate is binding because it is measured on the same kind of circuits (same shots, same
circuit lengths +/- the DD pulses) and the conservative rule over-predicted run 1 by 3.9x (208 s vs 54 s);
h11 additionally re-checks the live remaining quota before every job.

    python scripts/h9_dd_budget.py     -> results/hardware/run2/budget_dd.json
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402
import h9_dd_plan as D  # noqa: E402

RESERVE_S = 60.0
BUDGET = D.RUN2 / "budget_dd.json"
RUN1_USAGE = H.OUT / "exploratory" / "a1_calibration.json"


def run1_per_circuit_s() -> dict:
    """Run 1's measured QPU charge per circuit (each run-1 job had 21 main + 2 calibration circuits)."""
    jobs = json.loads(RUN1_USAGE.read_text())["jobs"]
    per_job = len(P.PLAN_ARMS) * len(P.plan_scenario_ids()) + 2
    charges = [float(j["usage"]["qpu_charge_time_seconds"]) for j in jobs.values()]
    return dict(job_charges_s=charges, circuits_per_job=per_job, total_s=sum(charges),
                per_circuit_s=sum(charges) / (per_job * len(charges)))


def jobs_planned() -> list[tuple]:
    n_main = len(P.PLAN_ARMS) * len(P.plan_scenario_ids()) * len(D.CONDITIONS)
    return [(dev, lv, n_main + 2) for dev in D.DEVICES for lv in P.PLAN_LEVELS]


def estimate(jobs, per_circuit_s) -> dict:
    n = sum(j[2] for j in jobs)
    return dict(jobs=[f"{d}:L{lv}" for d, lv, _ in jobs], circuits=n, shots=P.SHOTS,
                scaled_s=n * per_circuit_s, conservative_s=P.conservative_qpu_seconds(n, P.SHOTS, len(jobs)),
                per_job_scaled_s={f"{d}:L{lv}": c * per_circuit_s for d, lv, c in jobs})


def decide(available_s, per_circuit_s, key="scaled_s") -> tuple:
    """(estimate, dropped) after the pre-specified drop order: fez L1, then fez entirely."""
    jobs = jobs_planned()
    steps = [([], jobs),
             (["ibm_fez:L1"], [j for j in jobs if not (j[0] == "ibm_fez" and j[1] == 1)]),
             (["ibm_fez:L0", "ibm_fez:L1"], [j for j in jobs if j[0] != "ibm_fez"])]
    for dropped, js in steps:
        e = estimate(js, per_circuit_s)
        if e[key] <= available_s:
            return e, dropped
    return None, "everything: even kingston alone does not fit"


def account_usage() -> dict:
    from qiskit_ibm_runtime import QiskitRuntimeService

    u = QiskitRuntimeService().usage()
    keep = ("usage_consumed_seconds", "usage_limit_seconds", "usage_remaining_seconds", "usage_period",
            "usage_limit_reached")
    return {k: u.get(k) for k in keep}


def main():
    usage = account_usage()
    r1 = run1_per_circuit_s()
    remaining = float(usage["usage_remaining_seconds"])
    available = remaining - RESERVE_S
    full = estimate(jobs_planned(), r1["per_circuit_s"])
    chosen, dropped = decide(available, r1["per_circuit_s"])
    cons, cons_dropped = decide(available, r1["per_circuit_s"], key="conservative_s")
    doc = dict(queried_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), account=usage,
               run1=r1, reserve_s=RESERVE_S, available_s=available, binding_estimate="scaled_s",
               binding_reason="run-1 measured charge per circuit; conservative rule reported, not binding "
                              "(it over-predicted run 1: 208 s predicted vs 54 s charged)",
               full_plan=full, dropped=dropped, chosen=chosen,
               if_conservative_were_binding=dict(dropped=cons_dropped, estimate=cons),
               live_guard="h11 re-queries usage before each job and refuses a job if remaining - (scaled estimates of "
                          "jobs already submitted in that invocation) - (this job's scaled estimate) < reserve")
    D.RUN2.mkdir(parents=True, exist_ok=True)
    BUDGET.write_text(json.dumps(doc, indent=1, default=str))
    p = usage["usage_period"] or {}
    print(f"account: used {usage['usage_consumed_seconds']} s of {usage['usage_limit_seconds']} s; remaining "
          f"{remaining:.0f} s (window {p.get('start_time')} .. {p.get('end_time')}); reserve {RESERVE_S:.0f} s -> "
          f"available {available:.0f} s")
    print(f"run 1 charged {r1['job_charges_s']} s for {r1['circuits_per_job']}-circuit jobs -> "
          f"{r1['per_circuit_s']:.3f} s per circuit")
    print(f"full plan: {len(full['jobs'])} jobs, {full['circuits']} circuits x {P.SHOTS} shots: scaled "
          f"{full['scaled_s']:.0f} s, conservative {full['conservative_s']:.0f} s")
    if chosen is None:
        print(f"DOES NOT FIT: dropped {dropped}")
    else:
        print(f"binding (scaled): {'fits' if not dropped else 'fits after dropping ' + ', '.join(dropped)}: "
              f"{chosen['scaled_s']:.0f} s <= {available:.0f} s; jobs {chosen['jobs']}")
    print(f"(if the conservative rule were binding: dropped {cons_dropped or 'nothing'}"
          + (f", {cons['conservative_s']:.0f} s" if cons else "") + ")")
    print(f"-> {BUDGET.relative_to(H.ROOT)}")


if __name__ == "__main__":
    main()
