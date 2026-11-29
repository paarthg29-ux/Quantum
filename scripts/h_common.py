"""Shared setup for the hardware-validation scripts (h0..h3) and their test.

Scenarios: the benchmark scenario seed (9001, as s7_arms_full), a pool of 30
per level, of which three REPRESENTATIVE loads are used: the scenarios at
peak-demand rank 3, 15 and 27 of 30 (~10th / 50th / 90th percentile).
make_scenario_set draws the same uniform peak positions for every level, so
these are the same relative load points at L0, L1 and L2.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "hardware"
ANGLES = OUT / "angles.jsonl"

LEVELS = (0, 1, 2)
ARMS = ("A", "B", "C-milp", "C-oracle", "D", "D-dem", "E", "F")
N_HOURS, EPS, P = 2, 0.1, 1
SEEDS = (0, 1, 2)
SCEN_SEED, POOL, RANKS = 9001, 30, (3, 15, 27)
PREFERRED_BACKENDS = ("FakeKingston", "FakeFez", "FakeMarrakesh")  # the user's Heron devices


@lru_cache(maxsize=None)
def scenarios(level: int) -> tuple:
    from qguc import make_scenario_set

    pool = make_scenario_set(POOL, n_hours=N_HOURS, seed=SCEN_SEED, refinement_level=level)
    order = np.argsort([i.meta["peak_mw"] for i in pool], kind="stable")
    return tuple(int(order[r]) for r in RANKS)


@lru_cache(maxsize=None)
def problem(level: int, scenario: int):
    from qguc import make_scenario_set
    from qguc.qaoa import make_problem

    inst = make_scenario_set(POOL, n_hours=N_HOURS, seed=SCEN_SEED, refinement_level=level)[scenario]
    pb = make_problem(inst)
    pb.table  # noqa: B018  (build the per-state table once)
    return pb


def band_features(problem, psi0) -> dict:
    """overlap0 = |<ground|psi_0>|^2 and m_e05 = mass of psi_0 on states within 5%
    of (E_max - E_min) of the ground energy (the band-share ingredients of s8_mass)."""
    from qguc.fastsim import probabilities

    ev = problem.ev
    pr = probabilities(psi0)
    width = ev.e_max - ev.e_min
    return dict(overlap0=float(pr[ev.ground].sum()), m_e05=float(pr[ev.E - ev.e_min <= 0.05 * width].sum()))


def load_angles() -> dict:
    """{(level, arm, scenario): record} from results/hardware/angles.jsonl."""
    if not ANGLES.exists():
        raise FileNotFoundError(f"{ANGLES} missing: run scripts/h0_optimise_angles.py first")
    out = {}
    for line in ANGLES.read_text().splitlines():
        r = json.loads(line)
        out[(r["level"], r["arm"], r["scenario"])] = r
    return out


def fake_backend():
    """The fake backend matching one of the user's Heron devices, else the newest Heron/Eagle available."""
    import qiskit_ibm_runtime.fake_provider as fp

    for name in PREFERRED_BACKENDS + ("FakeTorino", "FakeSherbrooke", "FakeBrisbane"):
        if hasattr(fp, name):
            return getattr(fp, name)()
    raise RuntimeError("no Heron/Eagle fake backend in qiskit_ibm_runtime.fake_provider")


def two_qubit_ops(qc) -> int:
    return sum(1 for ins in qc.data if ins.operation.num_qubits == 2)


def two_qubit_depth(qc) -> int:
    return qc.depth(filter_function=lambda ins: ins.operation.num_qubits == 2)


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
