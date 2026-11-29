"""The hardware run plan: scenarios, angles, frozen layouts, ISA circuits, budget.

Shared by h3 (budget), h3b (frozen layout report), h4 (pre-registration),
h5 (submission) and h6 (retrieval), so the plan cannot drift between them.

Scenarios: dose-response span. Pool: 100 scenarios of the benchmark seed
9001 per level. For each scenario the wrong pins of D (LP relaxation) and F
(merit order) are counted (qguc.arms.frozen_bits, tau = 0.1, eps = 0.1).
Categories, using D's wrong pins as the dose (the paper's), F as secondary:
    tied  D = 0           (the LP ties the learned start: "at most one, the LP is as good")
    mid   D and F in 1..2
    high  D >= 3 and F >= 3
In each category the scenario with the lowest pool index that falls in the
SAME category at every plan level is chosen (so L0 and L1 run the same
demand profiles), preferring C-milp with 0 wrong pins and a unique ground
state.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

import h_common as H

PLAN_LEVELS = (0, 1)
PLAN_ARMS = ("A", "B", "C-milp", "C-oracle", "D", "E", "F")
PLAN_POOL = 100
SHOTS = 4096
CENSUS = H.OUT / "plan_census.json"
PLAN_ANGLES = H.OUT / "angles_plan.jsonl"
CATEGORIES = ("tied", "mid", "high")
LAYOUT_OPT_LEVELS, LAYOUT_SEEDS = (1, 2, 3), tuple(range(10))
CONSERVATIVE_SHOT_S, JOB_OVERHEAD_S = 1.0e-3, 10.0


@lru_cache(maxsize=None)
def plan_problem(level: int, scenario: int):
    from qguc import make_scenario_set
    from qguc.qaoa import make_problem

    inst = make_scenario_set(PLAN_POOL, n_hours=H.N_HOURS, seed=H.SCEN_SEED, refinement_level=level)[scenario]
    pb = make_problem(inst)
    pb.table  # noqa: B018
    return pb


def census() -> dict:
    """{level: [{scenario, D, F, C-milp, n_ground}]}; cached in results/hardware/plan_census.json."""
    if CENSUS.exists():
        return {int(k): v for k, v in json.loads(CENSUS.read_text()).items()}
    from qguc.arms import ARMS, frozen_bits

    out = {}
    for level in PLAN_LEVELS:
        rows = []
        for k in range(PLAN_POOL):
            pb = plan_problem(level, k)
            w = {a: frozen_bits(pb, ARMS[a].c_source(pb, 0, H.EPS).c)[1] for a in ("D", "F", "C-milp")}
            rows.append(dict(scenario=k, n_ground=len(pb.ev.ground), **w))
        out[level] = rows
    CENSUS.write_text(json.dumps(out, indent=0))
    return out


def category(r) -> str | None:
    if r["D"] == 0:
        return "tied"
    if 1 <= r["D"] <= 2 and 1 <= r["F"] <= 2:
        return "mid"
    if r["D"] >= 3 and r["F"] >= 3:
        return "high"
    return None


def plan_scenarios() -> dict:
    """{category: {scenario, per-level wrong pins, reason}}."""
    cen = census()
    by = {lv: {r["scenario"]: r for r in rows} for lv, rows in cen.items()}
    chosen = {}
    for cat in CATEGORIES:
        cands = [k for k in range(PLAN_POOL) if all(category(by[lv][k]) == cat for lv in PLAN_LEVELS)]
        if not cands:
            raise RuntimeError(f"no scenario is '{cat}' at every plan level")
        pref = [k for k in cands if all(by[lv][k]["C-milp"] == 0 and by[lv][k]["n_ground"] == 1 for lv in PLAN_LEVELS)]
        k = (pref or cands)[0]
        chosen[cat] = dict(scenario=k, candidates=len(cands), preferred=bool(pref),
                           wrong_pins={f"L{lv}": {a: by[lv][k][a] for a in ("D", "F", "C-milp")} for lv in PLAN_LEVELS},
                           n_ground={f"L{lv}": by[lv][k]["n_ground"] for lv in PLAN_LEVELS})
    return chosen


def plan_scenario_ids() -> tuple:
    return tuple(v["scenario"] for v in plan_scenarios().values())


def plan_angles() -> dict:
    """{(level, arm, scenario): record}; optimised once (production optimiser, best of seeds 0-2)."""
    if not PLAN_ANGLES.exists():
        from qguc.arms import ARMS, run_arm
        from qguc.fastsim import uniform_state
        from qguc.warmstart import warm_initial_state

        lines = []
        for level in PLAN_LEVELS:
            for scen in plan_scenario_ids():
                pb = plan_problem(level, scen)
                for arm in PLAN_ARMS:
                    best = max((run_arm(arm, pb, H.P, s, eps=H.EPS) for s in H.SEEDS), key=lambda r: r.best_ratio)
                    c = best.extra.get("c")
                    psi0 = warm_initial_state(c) if ARMS[arm].warm_state else uniform_state(pb.n)
                    lines.append(json.dumps(dict(
                        level=level, n=pb.n, scenario=scen, arm=arm, seed=best.seed, eps=H.EPS, p=H.P,
                        gammas=best.gammas.tolist(), betas=best.betas.tolist(),
                        c=None if c is None else np.asarray(c).tolist(), ratio=best.best_ratio,
                        r_unif=pb.uniform_ratio, ground=[int(g) for g in pb.ev.ground],
                        p_opt_K1=best.sampling[1]["p_ground"], p_opt_K1024=best.sampling[1024]["p_ground"],
                        n_pinned_wrong=best.extra.get("n_pinned_wrong"), **H.band_features(pb, psi0))))
                    print(f"  plan angles L{level} s{scen:02d} {arm:>8}: P1 {json.loads(lines[-1])['p_opt_K1']:.4f}",
                          flush=True)
        PLAN_ANGLES.write_text("\n".join(lines) + "\n")
    return {(r["level"], r["arm"], r["scenario"]): r for r in map(json.loads, PLAN_ANGLES.read_text().splitlines())}


def logical_circuit(level, arm, scen, rec=None):
    from qguc.hardware.build import to_qiskit

    rec = rec or plan_angles()[(level, arm, scen)]
    return to_qiskit(plan_problem(level, scen), arm, rec["gammas"], rec["betas"], c=rec["c"])


# ---- frozen layouts -----------------------------------------------------------------


def freeze_layout(backend, level) -> dict:
    """Best-of-seeds transpile of arm C-milp (tied scenario) on ``backend``; its
    initial physical qubits become the level's frozen layout."""
    from qiskit.transpiler import generate_preset_pass_manager

    qc = logical_circuit(level, "C-milp", plan_scenario_ids()[0])
    trials = []
    for lvl in LAYOUT_OPT_LEVELS:
        for s in LAYOUT_SEEDS:
            tq = generate_preset_pass_manager(optimization_level=lvl, backend=backend, seed_transpiler=s).run(qc)
            trials.append((H.two_qubit_ops(tq), H.two_qubit_depth(tq), tq.depth(), lvl, s, tq))
    cz, czd, depth, lvl, s, tq = min(trials, key=lambda t: t[:3])
    return dict(level=level, backend=backend.name, opt_level=lvl, seed=s, cz=cz, cz_depth=czd, depth=depth,
                initial_layout=[int(q) for q in tq.layout.initial_index_layout(filter_ancillas=True)])


def transpile_frozen(qc, backend, frozen):
    from qiskit.transpiler import generate_preset_pass_manager

    pm = generate_preset_pass_manager(optimization_level=frozen["opt_level"], backend=backend,
                                      seed_transpiler=frozen["seed"], initial_layout=frozen["initial_layout"])
    tq = pm.run(qc)
    got = [int(q) for q in tq.layout.initial_index_layout(filter_ancillas=True)]
    if got != frozen["initial_layout"]:
        raise RuntimeError(f"transpiler moved the frozen layout: {got} != {frozen['initial_layout']}")
    return tq


def measured_qubits(tq) -> list[int]:
    """Physical qubit holding virtual qubit j at measurement time (after routing)."""
    return [int(q) for q in tq.layout.final_index_layout(filter_ancillas=True)]


def calibration_circuits(backend, qubits):
    """Tensored readout calibration on physical ``qubits``: all-|0> and all-|1> prep,
    clbit i <-> qubits[i]. No 2q gates, so the layout is exact (no routing)."""
    from qiskit import QuantumCircuit
    from qiskit.transpiler import generate_preset_pass_manager

    m = len(qubits)
    c0, c1 = QuantumCircuit(m, name="cal0"), QuantumCircuit(m, name="cal1")
    c1.x(range(m))
    c0.measure_all()
    c1.measure_all()
    pm = generate_preset_pass_manager(optimization_level=0, backend=backend, initial_layout=list(qubits))
    out = [pm.run(c) for c in (c0, c1)]
    for c in out:
        if measured_qubits(c) != list(qubits):
            raise RuntimeError("calibration circuit was routed off its qubits")
    return out


def conservative_qpu_seconds(n_circuits: int, shots: int, n_jobs: int) -> float:
    """1 ms per shot (flat, ~4x nominal rep_delay + circuit) + 10 s per job."""
    return n_circuits * shots * CONSERVATIVE_SHOT_S + n_jobs * JOB_OVERHEAD_S


def plan_size() -> dict:
    n_main = len(PLAN_LEVELS) * len(PLAN_ARMS) * len(plan_scenario_ids())
    n_cal = 2 * len(PLAN_LEVELS)  # one tensored all-0 / all-1 pair per level (frozen layout)
    jobs = len(PLAN_LEVELS)
    return dict(main_circuits=n_main, cal_circuits=n_cal, jobs=jobs, shots=SHOTS,
                conservative_qpu_s=conservative_qpu_seconds(n_main + n_cal, SHOTS, jobs))
