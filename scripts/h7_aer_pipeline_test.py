"""Offline end-to-end test of the hardware pipeline: Aer (FakeKingston noise) in place of the QPU.

Builds the 46 pre-registered ISA circuits with h5_submit.build (all of its checks, against the live
ibm_kingston target: reads calibration only, submits nothing), runs them on AerSimulator.from_backend
(FakeKingston) with 4096 shots, writes fake job records and raw counts in h6's format, then runs the
h6 analysis on them. Everything goes to results/hardware/aer_pipeline_test/, never to the real
jobs.jsonl / raw/.

    python scripts/h7_aer_pipeline_test.py                # simulate + analyse (needs the live target)
    python scripts/h7_aer_pipeline_test.py --analyse-only # re-run h6 on the stored simulated counts

If IBM has recalibrated since the pre-registration, h5.build may refuse (different CZ count); the
stored counts are then the record of the test.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import h_common as H  # noqa: E402

REAL_OUT = H.OUT
OUT = REAL_OUT / "aer_pipeline_test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("preregistration.json", "analysis_plan.json"):
        shutil.copyfile(REAL_OUT / f, OUT / f)
    H.OUT = OUT  # every h5/h6 path now points at the test directory
    import h5_submit as h5  # noqa: E402
    import h6_retrieve as h6  # noqa: E402

    if not args.analyse_only:
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime import QiskitRuntimeService

        pre = json.loads((OUT / "preregistration.json").read_text())
        live = QiskitRuntimeService().backend(pre["backend"])
        built = h5.build(live, pre)
        sim = AerSimulator.from_backend(H.fake_backend())
        (OUT / "raw").mkdir(exist_ok=True)
        with (OUT / "jobs.jsonl").open("w") as f:
            for level, (pubs, man) in built.items():
                jid = f"aer-test-L{level}"
                t = time.perf_counter()
                res = sim.run(pubs, shots=pre["plan"]["shots"], seed_simulator=11).result()
                rec = dict(job_id=jid, backend="aer:" + live.name, level=level, pubs=man)
                f.write(json.dumps(rec) + "\n")
                doc = dict(job=rec, pubs=[dict(**m, counts=res.get_counts(i)) for i, m in enumerate(man)])
                (OUT / "raw" / f"{jid}.json").write_text(json.dumps(doc))
                print(f"L{level}: {len(pubs)} circuits simulated in {time.perf_counter() - t:.0f} s")
    h6.main()


if __name__ == "__main__":
    main()
