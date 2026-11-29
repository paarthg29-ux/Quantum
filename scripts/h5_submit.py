"""Submit the pre-registered hardware run. SUBMITS QPU JOBS: requires --confirm.

Reads everything from results/hardware/preregistration.json (backend, frozen
layouts, opt level / seed, angles, c, expected CZ counts and measured qubits),
rebuilds the ISA circuits on the frozen layout and submits ONE SamplerV2 job
per level in job mode (no session): the 21 plan circuits of the level then
the two tensored readout-calibration circuits (all |0>, all |1>) on the
level's measured qubits, shots = 4096, default options. No twirling and no
dynamical decoupling unless --dd, so raw results are interpretable.

Refuses to run unless ALL of:
  * --confirm is given;
  * preregistration.json is tracked by git and unchanged since its last commit;
  * the predicted (conservative) QPU seconds are <= 300;
  * every rebuilt circuit has the pre-registered CZ count and measured qubits
    (i.e. it is the circuit the predictions are about);
  * the backend is the pre-registered one (--backend may only repeat it).
Each job id is appended to results/hardware/jobs.jsonl IMMEDIATELY after
submission, with backend, level, UTC timestamp, git hash and the PUB manifest.

    python scripts/h5_submit.py --confirm            # submit both levels
    python scripts/h5_submit.py                      # dry run: build + check, no submission
"""

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402

PREREG = H.OUT / "preregistration.json"
JOBS = H.OUT / "jobs.jsonl"
MAX_QPU_S = 300.0


def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=H.ROOT, capture_output=True, text=True, check=check)


def check_prereg_committed():
    rel = str(PREREG.relative_to(H.ROOT)).replace("\\", "/")
    if not PREREG.exists():
        raise SystemExit(f"refusing: {rel} does not exist (run scripts/h4_preregister.py)")
    if git("ls-files", "--error-unmatch", rel, check=False).returncode != 0:
        raise SystemExit(f"refusing: {rel} is not tracked by git (commit the pre-registration first)")
    if git("diff", "--quiet", "HEAD", "--", rel, check=False).returncode != 0:
        raise SystemExit(f"refusing: {rel} has uncommitted changes")
    return git("log", "-1", "--format=%H", "--", rel).stdout.strip()


def build(backend, pre):
    """{level: (pubs, manifest)}; raises if any circuit differs from the pre-registration."""
    from qguc.hardware.build import to_qiskit

    out = {}
    for lvl_key, man in pre["manifest"].items():
        level = int(lvl_key[1:])
        frozen = dict(initial_layout=man["initial_layout"], opt_level=man["opt_level"], seed=man["seed"])
        pubs, manifest = [], []
        for c in man["circuits"]:
            pb = P.plan_problem(level, c["scenario"])
            if [int(g) for g in pb.ev.ground] != c["ground"]:
                raise SystemExit(f"refusing: L{level} s{c['scenario']} ground state differs from the pre-registration")
            tq = P.transpile_frozen(to_qiskit(pb, c["arm"], c["gammas"], c["betas"], c=c["c"]), backend, frozen)
            cz, mq = H.two_qubit_ops(tq), P.measured_qubits(tq)
            if cz != c["expected_cz"] or mq != c["expected_measured"]:
                raise SystemExit(f"refusing: L{level} {c['arm']} s{c['scenario']} transpiles to CZ {cz}, measured {mq}; "
                                 f"pre-registered CZ {c['expected_cz']}, measured {c['expected_measured']}")
            pubs.append(tq)
            manifest.append(dict(kind="main", arm=c["arm"], scenario=c["scenario"], measured=mq, n=len(mq)))
        cal_q = man["calibration_qubits"]
        for kind, tq in zip(("cal0", "cal1"), P.calibration_circuits(backend, cal_q)):
            pubs.append(tq)
            manifest.append(dict(kind=kind, measured=cal_q, n=len(cal_q)))
        out[level] = (pubs, manifest)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="actually submit (otherwise: dry run)")
    ap.add_argument("--dd", action="store_true", help="enable dynamical decoupling (off by default)")
    ap.add_argument("--backend", help="must equal the pre-registered backend")
    ap.add_argument("--levels", nargs="+", type=int, help="subset of plan levels (default: all)")
    args = ap.parse_args()

    prereg_commit = check_prereg_committed()
    pre = json.loads(PREREG.read_text())
    if args.backend and args.backend != pre["backend"]:
        raise SystemExit(f"refusing: pre-registered backend is {pre['backend']}, not {args.backend}")
    n_circ = sum(len(m["circuits"]) + 2 for m in pre["manifest"].values())
    qpu_s = P.conservative_qpu_seconds(n_circ, pre["plan"]["shots"], len(pre["manifest"]))
    if qpu_s > MAX_QPU_S:
        raise SystemExit(f"refusing: predicted {qpu_s:.0f} QPU seconds > {MAX_QPU_S:.0f}")
    print(f"pre-registration commit {prereg_commit[:12]} ({pre['created_utc']}); backend {pre['backend']}; "
          f"{n_circ} circuits x {pre['plan']['shots']} shots; predicted <= {qpu_s:.0f} QPU s (conservative)")

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    backend = QiskitRuntimeService().backend(pre["backend"])
    built = build(backend, pre)
    for level, (pubs, _) in built.items():
        print(f"  L{level}: {len(pubs)} ISA circuits built; all match the pre-registered CZ counts and layout")
    if not args.confirm:
        print("dry run only: nothing submitted. Re-run with --confirm to submit.")
        return

    head = git("rev-parse", "HEAD").stdout.strip()
    dirty = git("diff", "--name-only", "HEAD", "--", "scripts", "qguc").stdout.split()  # tracked files only
    sampler = SamplerV2(mode=backend)  # job mode: no session
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    sampler.options.dynamical_decoupling.enable = bool(args.dd)
    for level, (pubs, manifest) in built.items():
        if args.levels and level not in args.levels:
            continue
        job = sampler.run(pubs, shots=pre["plan"]["shots"])
        rec = dict(job_id=job.job_id(), backend=backend.name, level=level,
                   submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   git_hash=head, git_dirty_files=dirty, prereg_commit=prereg_commit, shots=pre["plan"]["shots"],
                   dd=bool(args.dd), twirling=False, pubs=manifest)
        with JOBS.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  submitted L{level}: job {rec['job_id']} -> {JOBS.relative_to(H.ROOT)}", flush=True)


if __name__ == "__main__":
    main()
