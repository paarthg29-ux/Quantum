"""Transpile dry-run of the p = 1 circuits on a fake IBM Heron backend (no account, no QPU).

For L0 (10q), L1 (12q), L2 (16q) and every arm, the circuit at the stored
optimised angles of the median-load scenario is transpiled at
optimization_level 1, 2, 3 with transpiler seeds 0..4; the best (fewest 2q
gates, then lowest 2q depth, then lowest depth) is kept.

Columns
  rzz_logical     RZZ gates in the logical circuit (= couplings J_ij != 0)
  cz              2q gates after transpilation (Heron native: CZ)
  cz_depth        depth counting 2q gates only
  depth           total depth
  cz_all_to_all   2q gates of the same circuit, same optimisation level and
                  basis, with NO coupling map (what the gates alone cost)
  swap_extra_2q   cz - cz_all_to_all: the 2q gates added by routing (SWAPs)
  duration_us     scheduled duration estimate from the backend's gate times

Also: how the RZZ count splits into demand-penalty couplings (two blocks in
the same hour) and start-up couplings (one block, consecutive hours).

    python scripts/h1_transpile_dryrun.py
      -> results/hardware/transpile.csv, transpile_all.csv, rzz_split.csv
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402

OPT_LEVELS, T_SEEDS = (1, 2, 3), tuple(range(5))


def scenario_for_table(level):
    return H.scenarios(level)[1]  # the median-load representative


def transpile_best(qc, backend, opt_levels=OPT_LEVELS, seeds=T_SEEDS):
    """(best transpiled circuit, its (opt_level, seed), every trial's stats)."""
    from qiskit.transpiler import generate_preset_pass_manager

    trials = []
    for lvl in opt_levels:
        for s in seeds:
            pm = generate_preset_pass_manager(optimization_level=lvl, backend=backend, seed_transpiler=s)
            t0 = time.perf_counter()
            tq = pm.run(qc)
            trials.append(dict(opt_level=lvl, seed=s, cz=H.two_qubit_ops(tq), cz_depth=H.two_qubit_depth(tq),
                               depth=tq.depth(), transpile_s=time.perf_counter() - t0, circuit=tq))
    best = min(trials, key=lambda t: (t["cz"], t["cz_depth"], t["depth"]))
    return best["circuit"], (best["opt_level"], best["seed"]), trials


def all_to_all_2q(qc, backend, opt_level):
    from qiskit.transpiler import generate_preset_pass_manager

    basis = [op for op in backend.target.operation_names if op not in ("measure_2", "if_else", "delay", "reset")]
    return min(H.two_qubit_ops(generate_preset_pass_manager(optimization_level=opt_level, basis_gates=basis,
                                                            seed_transpiler=s).run(qc)) for s in T_SEEDS)


def main():
    from qguc.hardware.build import coupling_kind, couplings, to_qiskit

    backend = H.fake_backend()
    print(f"backend: {backend.name} ({type(backend).__name__}), {backend.num_qubits} qubits, "
          f"2q basis: {[o for o in backend.target.operation_names if backend.target.operation_from_name(o).num_qubits == 2]}")
    angles = H.load_angles()
    rows, all_rows, split = [], [], []
    for level in H.LEVELS:
        scen = scenario_for_table(level)
        pb = H.problem(level, scen)
        kinds = [coupling_kind(pb.instance, i, j) for i, j, _ in couplings(pb)]
        split.append(dict(level=f"L{level}", n=pb.n, blocks=pb.instance.n_plants, hours=pb.instance.n_hours,
                          rzz_total=len(kinds), rzz_demand_within_hour=kinds.count("demand"),
                          rzz_startup_across_hours=kinds.count("startup"), rzz_other=kinds.count("other")))
        for arm in H.ARMS:
            rec = angles[(level, arm, scen)]
            qc = to_qiskit(pb, arm, rec["gammas"], rec["betas"], c=rec["c"])
            t0 = time.perf_counter()
            tq, (lvl, seed), trials = transpile_best(qc, backend)
            a2a = all_to_all_2q(qc, backend, lvl)
            row = dict(level=f"L{level}", n=pb.n, arm=arm, scenario=scen,
                       rzz_logical=sum(1 for i in qc.data if i.operation.name == "rzz"),
                       cz=H.two_qubit_ops(tq), cz_depth=H.two_qubit_depth(tq), depth=tq.depth(),
                       cz_all_to_all=a2a, swap_extra_2q=H.two_qubit_ops(tq) - a2a,
                       duration_us=round(tq.estimate_duration(backend.target, unit="s") * 1e6, 2),
                       best_opt_level=lvl, best_seed=seed,
                       cz_worst_trial=max(t["cz"] for t in trials))
            rows.append(row)
            all_rows += [dict(level=f"L{level}", arm=arm, **{k: v for k, v in t.items() if k != "circuit"})
                         for t in trials]
            print(f"L{level} {arm:>8}: rzz {row['rzz_logical']:3d} | cz {row['cz']:4d} (a2a {a2a:3d}, "
                  f"+{row['swap_extra_2q']} routing) | cz depth {row['cz_depth']:3d} | depth {row['depth']:4d} | "
                  f"{row['duration_us']:.1f} us | best opt {lvl} seed {seed} | worst trial cz "
                  f"{row['cz_worst_trial']} | {time.perf_counter() - t0:.0f} s", flush=True)
    H.write_csv(H.OUT / "transpile.csv", rows)
    H.write_csv(H.OUT / "transpile_all.csv", all_rows)
    H.write_csv(H.OUT / "rzz_split.csv", split)
    print("\nRZZ split:")
    for s in split:
        print(f"  {s['level']} ({s['blocks']} blocks x {s['hours']} h): {s['rzz_total']} = "
              f"{s['rzz_demand_within_hour']} demand (within hour) + {s['rzz_startup_across_hours']} start-up "
              f"(across hours)")
    print(f"backend used: {backend.name}")


if __name__ == "__main__":
    main()
