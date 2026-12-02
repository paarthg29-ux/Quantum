"""SIMULATION: end-to-end dry run of run 2's submit (h11) and retrieve (h12) on Aer. Submits nothing.

h11.build rebuilds every pre-registered job on the live targets (reads calibration only) with all of its
circuit checks; the git/push check is skipped (the dry run may precede the push). Each job is then run on
AerSimulator.from_backend(FakeKingston / FakeFez) (gate errors, readout errors, thermal relaxation on
delays), 4096 shots. DD-on circuits run as built (their DD delays get thermal relaxation); DD-off circuits
get explicit ALAP idle delays first (h9_dd_plan.pad_idle, simulation only), so idle decay is modelled in both
conditions. Fake job records and raw counts go to results/hardware/run2/aer_dry_run/ (never to run2/jobs.jsonl
or run2/raw/), and h12's full analysis runs there.

Aer's thermal relaxation is Markovian: X-X DD cannot refocus it, so this dry run tests the PIPELINE (and
what the plan would print), not the DD hypothesis; it is expected to show no DD benefit.

    python scripts/h13_dd_aer_dryrun.py                 # simulate + analyse
    python scripts/h13_dd_aer_dryrun.py --analyse-only  # re-run h12 on the stored simulated counts
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h9_dd_plan as D  # noqa: E402
import h11_submit_dd as h11  # noqa: E402
import h12_retrieve_dd as h12  # noqa: E402

OUT = D.RUN2 / "aer_dry_run"
FAKES = {"ibm_kingston": "FakeKingston", "ibm_fez": "FakeFez"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--jobs", nargs="+")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("preregistration_dd.json", "analysis_plan_dd.json"):
        shutil.copyfile(D.RUN2 / f, OUT / f)
    if not args.analyse_only:
        import qiskit_ibm_runtime.fake_provider as fp
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime import QiskitRuntimeService

        pre = json.loads((OUT / "preregistration_dd.json").read_text())
        jobs = args.jobs or [j["job"] for j in pre["jobs"]]
        print(f"SIMULATION (Aer, fake-backend noise): estimated {h11.budget_check(pre, jobs):.0f} QPU s would be "
              f"within the pre-registered {pre['budget']['available_s']:.0f} s")
        svc = QiskitRuntimeService()
        backends = {n: svc.backend(n) for n in {j.split(':')[0] for j in jobs}}
        t0 = time.perf_counter()
        built = h11.build(backends, pre, jobs)
        print(f"h11.build: {len(built)} jobs rebuilt, every check passed ({time.perf_counter() - t0:.0f} s)")
        (OUT / "raw").mkdir(exist_ok=True)
        recs = []
        for job, (pubs, man) in built.items():
            name, L = job.split(":")
            target = D.pinned_target(backends[name], pre["devices"][name]["pinned_calibration_utc"])
            sim_pubs = [D.pad_idle(c, target) if m.get("condition") == "off" else c for c, m in zip(pubs, man)]
            sim = AerSimulator.from_backend(getattr(fp, FAKES[name])())
            t = time.perf_counter()
            res = sim.run(sim_pubs, shots=pre["design"]["shots"], seed_simulator=11).result()
            jid = f"aer-dd-{name}-{L}"
            rec = dict(job_id=jid, job=job, device=name, backend=f"aer:{FAKES[name]}", level=int(L[1:]),
                       simulation=True, pubs=man)
            recs.append(rec)
            doc = dict(job=rec, pubs=[dict(**m, counts=res.get_counts(i)) for i, m in enumerate(man)])
            (OUT / "raw" / f"{jid}.json").write_text(json.dumps(doc))
            print(f"  {job}: {len(pubs)} circuits simulated in {time.perf_counter() - t:.0f} s", flush=True)
        (OUT / "jobs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    print("\n##### SIMULATION: Aer with FakeKingston / FakeFez noise, NOT hardware #####")
    h12.DIR = OUT
    h12.main()


if __name__ == "__main__":
    main()
