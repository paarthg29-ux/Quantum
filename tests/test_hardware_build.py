"""Bug barrier for the hardware study: the Qiskit circuit of qguc.hardware.build
must reproduce qguc.fastsim's QAOA output distribution to 1e-10.

Angles: results/hardware/angles.jsonl (scripts/h0_optimise_angles.py: the
production optimiser's best-of-3-seeds p = 1 angles at the three
representative scenarios). If that file is absent the angles are re-optimised
here with the same call, so the test never silently loses its inputs.

Required by the study: L0 and L1 x arms A, C-milp, D, F. Arms B (warm state +
X mixer), C-oracle, D-dem and E are included as well because they exercise
the remaining state/mixer combinations at no extra cost.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import h_common as H  # noqa: E402

from qguc.arms import ARMS  # noqa: E402
from qguc.fastsim import QAOASimulator, XMixer, probabilities  # noqa: E402
from qguc.hardware.build import (  # noqa: E402
    bitstring_to_index,
    counts_to_probs,
    coupling_kind,
    couplings,
    decode_counts,
    our_bitstring,
    to_qiskit,
)
from qguc.warmstart import WarmStartMixer, warm_initial_state  # noqa: E402

TOL = 1e-10
REQUIRED_ARMS = ("A", "C-milp", "D", "F")
EXTRA_ARMS = ("B", "C-oracle", "D-dem", "E")


def _angles(level, arm, scen):
    if H.ANGLES.exists():
        r = H.load_angles().get((level, arm, scen))
        if r is not None:
            return r
    from qguc.arms import run_arm

    run = max((run_arm(arm, H.problem(level, scen), H.P, s, eps=H.EPS) for s in H.SEEDS),
              key=lambda r: r.best_ratio)
    c = run.extra.get("c")
    return dict(gammas=run.gammas.tolist(), betas=run.betas.tolist(), seed=run.seed,
                c=None if c is None else np.asarray(c).tolist())


def reference_probs(pb, arm, rec):
    spec = ARMS[arm]
    c = None if rec["c"] is None else np.asarray(rec["c"])
    psi0 = warm_initial_state(c) if spec.warm_state else None
    mixer = WarmStartMixer(c) if spec.warm_mixer else XMixer(pb.n)
    sim = QAOASimulator(pb.ev.E, initial_state=psi0, mixer=mixer)
    return probabilities(sim.state(rec["gammas"], rec["betas"]))


CASES = [(lv, arm, s) for lv in (0, 1) for arm in REQUIRED_ARMS + EXTRA_ARMS for s in H.scenarios(lv)]


@pytest.mark.parametrize("level, arm, scen", CASES, ids=[f"L{lv}-{a}-s{s}" for lv, a, s in CASES])
def test_qiskit_statevector_matches_fastsim(level, arm, scen):
    pb = H.problem(level, scen)
    rec = _angles(level, arm, scen)
    qc = to_qiskit(pb, arm, rec["gammas"], rec["betas"], eps=H.EPS, seed=rec["seed"], measure=False)
    p_qiskit = Statevector(qc).probabilities()  # little-endian index == our state number
    p_ref = reference_probs(pb, arm, rec)
    d = float(np.abs(p_qiskit - p_ref).max())
    assert d < TOL, f"L{level} {arm} s{scen}: max |P_qiskit - P_fastsim| = {d:.3e} >= {TOL}"


@pytest.mark.parametrize("level, arm", [(0, "D"), (1, "E")])
def test_rebuilt_c_equals_stored_c(level, arm):
    """to_qiskit without an explicit c rebuilds the arm's c exactly as run_arm did."""
    scen = H.scenarios(level)[0]
    pb, rec = H.problem(level, scen), _angles(level, arm, scen)
    a = Statevector(to_qiskit(pb, arm, rec["gammas"], rec["betas"], seed=rec["seed"], measure=False))
    b = Statevector(to_qiskit(pb, arm, rec["gammas"], rec["betas"], c=rec["c"], measure=False))
    assert abs(abs(a.inner(b)) - 1) < 1e-12


def test_decode_counts_bit_order():
    """X on qubit 0 only: Qiskit prints '...001' (qubit 0 rightmost); ours is
    variable 0 first, '100...'; state number 1."""
    n = 4
    qc = QuantumCircuit(n)
    qc.x(0)
    qc.x(2)
    qc.measure_all()
    from qiskit.primitives import StatevectorSampler

    counts = StatevectorSampler(seed=1).run([qc], shots=10).result()[0].data.meas.get_counts()
    assert counts == {"0101": 10}
    assert decode_counts(counts, n) == {"1010": 1.0}
    assert bitstring_to_index("1010") == 0b0101 == 5
    assert our_bitstring(5, n) == "1010"
    assert counts_to_probs(counts, n)[5] == 1.0
    assert decode_counts({"01 10": 3, "0110": 1}, 4) == {"0110": 1.0}  # register spaces ignored


def test_sampled_counts_decode_to_fastsim_distribution():
    level, arm = 0, "C-milp"
    scen = H.scenarios(level)[0]
    pb, rec = H.problem(level, scen), _angles(level, arm, scen)
    qc = to_qiskit(pb, arm, rec["gammas"], rec["betas"], c=rec["c"])
    from qiskit.primitives import StatevectorSampler

    shots = 200_000
    counts = StatevectorSampler(seed=7).run([qc], shots=shots).result()[0].data.meas.get_counts()
    p_emp, p_ref = counts_to_probs(counts, pb.n), reference_probs(pb, arm, rec)
    assert np.abs(p_emp - p_ref).max() < 5 * np.sqrt(p_ref.max() / shots)  # ~5 sigma


@pytest.mark.parametrize("level", (0, 1, 2))
def test_coupling_split(level):
    """Demand penalty couples every pair of blocks within an hour; start-up couples
    each block to itself in the next hour; nothing else."""
    pb = H.problem(level, H.scenarios(level)[0])
    N, T = pb.instance.n_plants, pb.instance.n_hours
    kinds = [coupling_kind(pb.instance, i, j) for i, j, _ in couplings(pb)]
    assert kinds.count("demand") == T * N * (N - 1) // 2
    assert kinds.count("startup") == N * (T - 1)
    assert "other" not in kinds
