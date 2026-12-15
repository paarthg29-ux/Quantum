"""Benchmark step 1: QAOA arms on the 22 held-out Kazarlis scenarios (20 qubits).

Refuses to start unless results/benchmark10/preregistration.json is COMMITTED and
unmodified, and every file it hashes is unchanged.

Design (the Haryana L2 design of scripts/s8_eps_main.py, at 3 seeds):
    sweep:  arms C-milp, D, F x eps in EPS x seeds 0-2, p = 1, plus arm A at p = 1
    main:   arms A, C-milp, D, E, F; eps = 0.1; seeds 0-2; p in {1, 2, 3}
(B and C-oracle are not part of this experiment.) Same optimiser (COBYLA, the
default OptimiserSettings: rhobeg 0.5, cap 200 evaluations per parameter, patience
50 evaluations without +1e-4 in ratio), the same initial parameters from (seed, p)
for every arm, exact sampling metrics. Each (scenario, seed, p) job runs every
(arm, eps) it needs in one worker, so comparisons are paired. complex64 state
vectors, as for the 22-qubit L4 runs. Operating point: results/benchmark10/
operating_point.json. C-milp: models/benchmark10/gnn_milp_kazarlis10.pt.

Resumable store results/benchmark10/runs.jsonl keyed by (arm, eps, scenario, seed, p).

    python scripts/b1_run.py            # run / resume
    python scripts/b1_run.py --plan     # task counts only
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "benchmark10"
STORE = OUT / "runs.jsonl"
PREREG = OUT / "preregistration.json"
OP_FILE = OUT / "operating_point.json"
MODEL = ROOT / "models" / "benchmark10" / "gnn_milp_kazarlis10.pt"
SWEEP_ARMS = ("C-milp", "D", "F")
MAIN_ARMS = ("A", "C-milp", "D", "E", "F")
EPS = (0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5)
MAIN_EPS, SEEDS, MAIN_P, SWEEP_P = 0.1, (0, 1, 2), (1, 2, 3), 1
G_TARGETS = (0.9, 0.95, 0.99)
WORKERS = 14
THREAD_ENV = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
_PROBLEMS, _ARMS = {}, {}


def held_scenarios():
    from qguc.benchmarks import kazarlis10 as K

    return [i.meta["scenario"] for i in K.scenarios("held")]


def tasks():
    S = held_scenarios()
    t = {(a, e, s, sd, SWEEP_P) for a in SWEEP_ARMS for e in EPS for s in S for sd in SEEDS}
    t |= {(a, MAIN_EPS, s, sd, p) for a in MAIN_ARMS for s in S for sd in SEEDS for p in MAIN_P}
    return t


def operating_point():
    from qguc.config import OperatingPoint

    op = json.loads(OP_FILE.read_text())
    return OperatingPoint("kazarlis10", float(op["lambda_demand"]), float(op["demand_bias_mw"]), 0.0, 2)


def get_problem(scenario):
    from qguc.benchmarks import kazarlis10 as K
    from qguc.qaoa import make_problem

    if scenario not in _PROBLEMS:
        inst = K.make_window(scenario // 2, scenario % 2)
        pb = make_problem(inst, operating_point())
        pb.table
        _PROBLEMS[scenario] = pb
    return _PROBLEMS[scenario]


def c_gnn_benchmark(problem, seed, eps):
    """C-milp's c from the benchmark GCN; charged time = features + forward pass."""
    from qguc.arms import CVector
    from qguc.gnn import WarmStartModel

    if "model" not in _ARMS:
        import torch

        torch.set_num_threads(1)
        _ARMS["model"] = WarmStartModel.load(MODEL)
        _ARMS["model"].predict(problem.instance)
    t0 = time.perf_counter()
    c = _ARMS["model"].predict_flat(problem.instance)
    return CVector(c, time.perf_counter() - t0, dict(gnn="milp-kazarlis10"))


def arm(name):
    from qguc.arms import ARMS, Arm

    if name == "C-milp":
        return Arm("C-milp", "GNN (MILP labels, trained on the benchmark) + warm mixer", c_gnn_benchmark)
    return ARMS[name]


def job(args):
    scenario, seed, p, combos = args
    os.environ.update(THREAD_ENV)
    import numpy as np

    from qguc.arms import run_arm

    pb = get_problem(scenario)
    out = []
    for a, eps in combos:
        r = run_arm(arm(a), pb, p, seed, eps=eps, dtype=np.complex64)
        inst = pb.instance
        rec = dict(arm=a, eps=eps, scenario=scenario, seed=seed, p=p, window=inst.meta["window"],
                   jitter=inst.meta["jitter"], peak=inst.meta["peak_mw"], n_ground=len(pb.ev.ground),
                   r_unif=pb.uniform_ratio, n_evals=r.n_evals, max_evals=r.max_evals, cap_hit=r.cap_hit,
                   early=r.early_stopped, overlap0=r.overlap0, n_pinned=r.extra["n_pinned"],
                   n_pinned_wrong=r.extra["n_pinned_wrong"], g_state0=r.g_state0, g_init=r.g_init,
                   g_final=r.g_final, ratio=r.best_ratio, **{f"to_{t}": r.evals_to_g(t) for t in G_TARGETS},
                   wall_s=r.wall_s, source_s=r.source_s, total_s=r.total_wall_s)
        for K_, m in r.sampling.items():
            rec.update({f"{k}_K{K_}": v for k, v in m.items()})
        out.append(rec)
    return out


def load():
    if not STORE.exists():
        return []
    out = []
    for line in STORE.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_preregistration():
    if not PREREG.exists():
        sys.exit("no preregistration.json: pre-register (scripts/b0_preregister.py), commit and push first")
    rel = PREREG.relative_to(ROOT).as_posix()
    commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", rel], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
    if not commit or dirty:
        sys.exit(f"{rel} is not committed or has local changes; commit it alone and push before running")
    pre = json.loads(PREREG.read_text())
    for rel_f, h in pre["frozen_files_sha256"].items():
        if sha256(ROOT / rel_f) != h:
            sys.exit(f"{rel_f} changed since pre-registration")
    return commit


def main():
    import psutil

    todo = tasks()
    done = {(r["arm"], r["eps"], r["scenario"], r["seed"], r["p"]) for r in load()}
    left = todo - done
    groups = {}
    for a, e, s, sd, p in sorted(left):
        groups.setdefault((s, sd, p), []).append((a, e))
    jobs = sorted(((s, sd, p, c) for (s, sd, p), c in groups.items()), key=lambda j: (j[2], j[0], j[1]))
    print(f"{len(todo)} runs in total ({len(done & todo)} done, {len(left)} left) in {len(jobs)} jobs; "
          f"{WORKERS} workers", flush=True)
    if "--plan" in sys.argv or not jobs:
        return
    commit = check_preregistration()
    print(f"pre-registration committed in {commit}; all frozen files unchanged", flush=True)
    lock = STORE.with_suffix(".lock")
    if lock.exists():
        try:
            other = int(lock.read_text().strip())
        except ValueError:
            other = -1
        if other != os.getpid() and psutil.pid_exists(other):
            sys.exit(f"another runner (pid {other}) is using {STORE.name}")
    lock.write_text(str(os.getpid()))
    t0 = time.time()
    try:
        with ProcessPoolExecutor(WORKERS) as pool, STORE.open("a") as fh:
            futs = {pool.submit(job, j): j for j in jobs}
            for k, f in enumerate(as_completed(futs), 1):
                for rec in f.result():
                    fh.write(json.dumps(rec, default=float) + "\n")
                fh.flush()
                el = time.time() - t0
                print(f"  {k}/{len(jobs)} jobs, {el:.0f} s (eta {el / k * (len(jobs) - k) / 60:.0f} min)", flush=True)
    finally:
        lock.unlink(missing_ok=True)
    log = OUT / "run_log.json"
    hist = json.loads(log.read_text()) if log.exists() else []
    hist.append(dict(started=t0, finished=time.time(), wall_s=time.time() - t0, jobs=len(jobs), workers=WORKERS,
                     prereg_commit=commit))
    log.write_text(json.dumps(hist, indent=1))


if __name__ == "__main__":
    main()
