"""Submit hardware run 2 (DD test). SUBMITS QPU JOBS: requires --confirm. Without it: build + every check, no job.

Reads results/hardware/run2/preregistration_dd.json, rebuilds every circuit exactly as h10 did
(h9_dd_plan.design on each device's PINNED calibration target with the RECORDED frozen layouts), and submits
ONE SamplerV2 job per (device, level) in job mode (no session), in the pre-registered order: kingston L0,
kingston L1, fez L0, fez L1 (only the jobs the pre-registered budget kept). Sampler options: dynamical
decoupling OFF, gate and measurement twirling OFF (DD is explicit in the DD-on circuits). 4096 shots.

Refuses unless ALL of:
  (i)   every rebuilt circuit matches the pre-registration exactly: gate counts and instruction-stream SHA-256
        (pins gates, physical qubits, angles, DD placement and delays), measured qubits, ground states,
        job order, calibration qubits; the live target supports every instruction; the live instruction
        durations of every timed instruction equal the pinned ones (so the DD timing is what runs);
        DD-on still equals DD-off on the ideal simulator (h9 identity check, 1e-10);
  (ii)  preregistration_dd.json and analysis_plan_dd.json are tracked, unchanged since their last commit, and
        that commit is on origin (git branch -r --contains <commit> is non-empty);
  (iii) the estimated QPU seconds (run-1 scaled, as pre-registered) of the jobs to submit are within the
        pre-registered available budget; and before EACH job, live remaining quota - (scaled estimates of the
        jobs already submitted by this invocation) - (this job's estimate) >= the 60 s reserve;
  (iv)  no job for the same (device, level) is already in results/hardware/run2/jobs.jsonl.
Each job id is appended to results/hardware/run2/jobs.jsonl IMMEDIATELY after submission (device, level,
submit time UTC, git hash, pre-registration commit, sampler options, PUB manifest in order).

    python scripts/h11_submit_dd.py                    # dry run: rebuild + all checks, nothing submitted
    python scripts/h11_submit_dd.py --confirm          # submit every pre-registered job
    python scripts/h11_submit_dd.py --confirm --jobs ibm_kingston:L0 ibm_kingston:L1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402
import h9_dd_budget as B  # noqa: E402
import h9_dd_plan as D  # noqa: E402

PREREG = D.RUN2 / "preregistration_dd.json"
PLAN = D.RUN2 / "analysis_plan_dd.json"
JOBS = D.RUN2 / "jobs.jsonl"


def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=H.ROOT, capture_output=True, text=True, check=check)


def check_committed_and_pushed() -> dict:
    """(ii): both files tracked, clean, and their last commit present on a remote-tracking branch."""
    out = {}
    git("fetch", "--quiet", "origin", check=False)  # refresh remote-tracking refs (read-only)
    for path in (PREREG, PLAN):
        rel = str(path.relative_to(H.ROOT)).replace("\\", "/")
        if not path.exists():
            raise SystemExit(f"refusing: {rel} does not exist (run scripts/h10_preregister_dd.py)")
        if git("ls-files", "--error-unmatch", rel, check=False).returncode != 0:
            raise SystemExit(f"refusing: {rel} is not committed")
        if git("diff", "--quiet", "HEAD", "--", rel, check=False).returncode != 0:
            raise SystemExit(f"refusing: {rel} has uncommitted changes")
        commit = git("log", "-1", "--format=%H", "--", rel).stdout.strip()
        remotes = git("branch", "-r", "--contains", commit, check=False).stdout.split()
        if not remotes:
            raise SystemExit(f"refusing: commit {commit} ({rel}) is not on origin; push it first")
        out[rel] = dict(commit=commit, on=remotes)
    return out


def build(backends: dict, pre: dict, jobs: list[str]) -> dict:
    """(i): {job: (pubs, manifest)}; raises SystemExit on any difference from the pre-registration."""
    devs = sorted({j.split(":")[0] for j in jobs}, key=D.DEVICES.index)
    pins = {n: pre["devices"][n]["pinned_calibration_utc"] for n in devs}
    frozen = {n: {int(L[1:]): dict(initial_layout=v["initial_layout"], opt_level=v["opt_level"], seed=v["seed"])
                  for L, v in pre["devices"][n]["levels"].items()} for n in devs}
    design = D.design({n: backends[n] for n in devs}, pins=pins, frozen_given=frozen, verbose=False)
    pj = {j["job"]: j for j in pre["jobs"]}
    out = {}
    for job in jobs:
        name, L = job.split(":")
        level = int(L[1:])
        reg, dev = pj[job], design[name]
        lv = dev["levels"][level]
        built = dev["_built"][level]
        if lv["order"] != reg["order"]:
            raise SystemExit(f"refusing: {job} circuit order differs from the pre-registration")
        if lv["measured_union"] != reg["calibration_qubits"]:
            raise SystemExit(f"refusing: {job} calibration qubits {lv['measured_union']} != {reg['calibration_qubits']}")
        pre_dur = pre["devices"][name]["levels"][L]["durations_s"]
        if lv["durations_s"] != pre_dur:
            raise SystemExit(f"refusing: {job} pinned instruction durations differ from the pre-registration")
        live = backends[name].target
        for k, d in pre_dur.items():
            op, qs = k.split("|")
            p = live[op].get(tuple(int(q) for q in qs.split(","))) if op in live.operation_names else None
            if p is None or p.duration != d:
                raise SystemExit(f"refusing: {job} live duration of {k} is {None if p is None else p.duration}, "
                                 f"pre-registered {d} (the DD timing would differ)")
        for c in reg["circuits"]:
            b = built[(c["arm"], c["scenario"])]
            fp = b[f"fingerprint_{c['condition']}"]
            if fp != c["fingerprint"] or b["measured"] != c["measured"]:
                raise SystemExit(f"refusing: {job} {c['key']} rebuilds to {fp['count_ops']} / {fp['sha256'][:12]}, "
                                 f"measured {b['measured']}; pre-registered {c['fingerprint']['count_ops']} / "
                                 f"{c['fingerprint']['sha256'][:12]}, measured {c['measured']}")
            if [int(g) for g in P.plan_problem(level, c["scenario"]).ev.ground] != c["ground"]:
                raise SystemExit(f"refusing: {job} {c['key']} ground state differs from the pre-registration")
        pubs, manifest = D.job_pubs(backends[name], level, built, reg["calibration_qubits"])
        if [m["key"] for m in manifest[:-2]] != reg["order"]:
            raise SystemExit(f"refusing: {job} PUB order differs from the pre-registration")
        out[job] = (pubs, manifest)
    return out


def budget_check(pre: dict, jobs: list[str]) -> float:
    """(iii), static part: scaled estimate of the jobs to submit <= the pre-registered available budget."""
    b = pre["budget"]
    pj = {j["job"]: j for j in pre["jobs"]}
    est = sum(pj[j]["n_circuits"] * b["per_circuit_s"] for j in jobs)
    if est > b["available_s"]:
        raise SystemExit(f"refusing: estimated {est:.0f} QPU s > pre-registered available {b['available_s']:.0f} s")
    return est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="actually submit (otherwise: dry run)")
    ap.add_argument("--jobs", nargs="+", help="subset of pre-registered jobs, e.g. ibm_kingston:L0")
    args = ap.parse_args()

    commits = check_committed_and_pushed()
    pre = json.loads(PREREG.read_text())
    registered = [j["job"] for j in pre["jobs"]]
    jobs = args.jobs or registered
    unknown = [j for j in jobs if j not in registered]
    if unknown:
        raise SystemExit(f"refusing: {unknown} not pre-registered (pre-registered: {registered})")
    jobs = [j for j in registered if j in jobs]  # keep the pre-registered order
    done = {f"{r['device']}:L{r['level']}" for r in map(json.loads, JOBS.read_text().splitlines())} if JOBS.exists() else set()
    if set(jobs) & done:
        raise SystemExit(f"refusing: already submitted {sorted(set(jobs) & done)} (see {JOBS.relative_to(H.ROOT)})")
    est = budget_check(pre, jobs)
    prereg_commit = commits[str(PREREG.relative_to(H.ROOT)).replace("\\", "/")]["commit"]
    print(f"pre-registration {prereg_commit} ({pre['created_utc']}) on {commits[next(iter(commits))]['on']}; "
          f"jobs {jobs}; estimated {est:.0f} QPU s (run-1 scaled) <= available {pre['budget']['available_s']:.0f} s")

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    svc = QiskitRuntimeService()
    backends = {n: svc.backend(n) for n in {j.split(':')[0] for j in jobs}}
    built = build(backends, pre, jobs)
    for job, (pubs, _) in built.items():
        print(f"  {job}: {len(pubs)} ISA circuits rebuilt; all match the pre-registration (fingerprints, layout, DD "
              f"placement, order, durations)")
    if not args.confirm:
        print("dry run only: nothing submitted. Re-run with --confirm to submit.")
        return

    head = git("rev-parse", "HEAD").stdout.strip()
    dirty = git("diff", "--name-only", "HEAD", "--", "scripts", "qguc").stdout.split()
    per_job = {j["job"]: j["scaled_estimate_s"] for j in pre["jobs"]}
    pending = 0.0
    for job in jobs:
        name, L = job.split(":")
        remaining = float(svc.usage()["usage_remaining_seconds"])
        if remaining - pending - per_job[job] < pre["budget"]["reserve_s"]:
            raise SystemExit(f"refusing {job} (and later jobs): live remaining {remaining:.0f} s - pending "
                             f"{pending:.0f} s - this job {per_job[job]:.0f} s < reserve {pre['budget']['reserve_s']:.0f} s")
        pubs, manifest = built[job]
        sampler = SamplerV2(mode=backends[name])  # job mode: no session
        sampler.options.dynamical_decoupling.enable = False
        sampler.options.twirling.enable_gates = False
        sampler.options.twirling.enable_measure = False
        j = sampler.run(pubs, shots=pre["design"]["shots"])
        rec = dict(job_id=j.job_id(), job=job, device=name, backend=name, level=int(L[1:]),
                   submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   git_hash=head, git_dirty_files=dirty, prereg_commit=prereg_commit, shots=pre["design"]["shots"],
                   sampler_options=dict(dynamical_decoupling=False, twirling_gates=False, twirling_measure=False),
                   remaining_quota_before_s=remaining, pubs=manifest)
        JOBS.parent.mkdir(parents=True, exist_ok=True)
        with JOBS.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        pending += per_job[job]
        print(f"  submitted {job}: job {rec['job_id']} -> {JOBS.relative_to(H.ROOT)}", flush=True)


if __name__ == "__main__":
    main()
