"""Frozen layout per level on a live IBM backend (reads calibration only, no jobs).

For each plan level: best-of-seeds transpile of arm C-milp (optimization_level
1-3 x seeds 0-9, scored on CZ count, CZ depth, depth) on the LIVE target; its
initial physical qubits are frozen. Every plan arm x scenario is then
transpiled with that initial_layout (same opt level and seed) and its CZ
count, CZ depth and measured physical qubits are reported. Readout
calibration is then one tensored all-0 / all-1 pair per level on the union of
measured qubits.

    python scripts/h3b_frozen_layout.py [--backend ibm_kingston]
      -> results/hardware/frozen_layout_<backend>.json, frozen_layout_<backend>.csv
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402


def frozen_report(backend, verbose=True) -> dict:
    out = dict(backend=backend.name, levels={})
    rows = []
    for level in P.PLAN_LEVELS:
        fr = P.freeze_layout(backend, level)
        circs, measured = {}, set()
        for scen in P.plan_scenario_ids():
            for arm in P.PLAN_ARMS:
                tq = P.transpile_frozen(P.logical_circuit(level, arm, scen), backend, fr)
                mq = P.measured_qubits(tq)
                measured.update(mq)
                circs[f"{arm}|{scen}"] = dict(cz=H.two_qubit_ops(tq), cz_depth=H.two_qubit_depth(tq),
                                              depth=tq.depth(), measured=mq)
                rows.append(dict(backend=backend.name, level=f"L{level}", arm=arm, scenario=scen,
                                 cz=H.two_qubit_ops(tq), cz_depth=H.two_qubit_depth(tq), depth=tq.depth(),
                                 measured=json.dumps(mq)))
        fr.update(circuits=circs, measured_union=sorted(measured),
                  cz_per_arm={a: sorted({circs[f'{a}|{s}']['cz'] for s in P.plan_scenario_ids()}) for a in P.PLAN_ARMS})
        out["levels"][level] = fr
        if verbose:
            print(f"{backend.name} L{level}: frozen initial_layout {fr['initial_layout']} (opt {fr['opt_level']}, "
                  f"seed {fr['seed']}; C-milp best CZ {fr['cz']}, CZ depth {fr['cz_depth']})")
            print(f"   CZ per arm (over 3 scenarios): " + ", ".join(f"{a} {v}" for a, v in fr["cz_per_arm"].items()))
            same = len({tuple(c["measured"]) for c in circs.values()}) == 1
            print(f"   measured qubits: {'identical for all 21 circuits' if same else 'differ between circuits'}; "
                  f"union of {len(measured)} qubits {sorted(measured)}")
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ibm_kingston")
    args = ap.parse_args()
    from qiskit_ibm_runtime import QiskitRuntimeService

    backend = QiskitRuntimeService().backend(args.backend)
    rep, rows = frozen_report(backend)
    (H.OUT / f"frozen_layout_{backend.name}.json").write_text(json.dumps(rep, indent=1))
    H.write_csv(H.OUT / f"frozen_layout_{backend.name}.csv", rows)


if __name__ == "__main__":
    main()
