"""Record the Qiskit-vs-fastsim equivalence check as a results file (no QPU calls).

Recomputes exactly the cases of tests/test_hardware_build.py::test_qiskit_statevector_matches_fastsim
(L0, L1 x 8 arms x 3 representative scenarios, stored optimised angles) and writes, per case, the
worst |P_qiskit - P_fastsim| over all basis states:

    python scripts/h1b_equivalence.py      -> results/hardware/equivalence.csv
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import h_common as H  # noqa: E402
import test_hardware_build as T  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

from qguc.hardware.build import to_qiskit  # noqa: E402


def main():
    rows = []
    for level, arm, scen in T.CASES:
        pb = H.problem(level, scen)
        rec = T._angles(level, arm, scen)
        qc = to_qiskit(pb, arm, rec["gammas"], rec["betas"], eps=H.EPS, seed=rec["seed"], measure=False)
        d = float(np.abs(Statevector(qc).probabilities() - T.reference_probs(pb, arm, rec)).max())
        rows.append(dict(level=f"L{level}", n=pb.n, arm=arm, scenario=scen, max_abs_dP=d, tol=T.TOL))
    H.write_csv(H.OUT / "equivalence.csv", rows)
    worst = max(r["max_abs_dP"] for r in rows)
    print(f"{len(rows)} cases; worst max |dP| = {worst:.2e} (tolerance {T.TOL:.0e}) -> results/hardware/equivalence.csv")


if __name__ == "__main__":
    main()
