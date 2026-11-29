"""Qiskit circuits that reproduce qguc's p-layer QAOA exactly.

Conventions (checked against qguc.fastsim by tests/test_hardware_build.py)
--------------------------------------------------------------------------
* Our basis state k has x_j = (k >> j) & 1. Qiskit is little-endian: qubit j
  is bit j of the statevector index. So variable j (``instance.var_index``
  flat index j) is put on Qiskit qubit j, and the Qiskit Statevector index IS
  our state number k, with no permutation. The only place the order flips
  is the printed counts key, where Qiskit writes qubit 0 RIGHTMOST: see
  :func:`decode_counts`.
* Cost layer. H_C is the normalised Ising Hamiltonian of ``problem.ev.ising``
  (max|h, J| = 1; E[k] = sum h_j z_j + sum_{i<j} J_ij z_i z_j, z = 1 - 2x,
  the Z eigenvalue). It has no constant term, so
      exp(-i gamma H_C) = prod_j RZ(2 gamma h_j)_j  prod_{i<j} RZZ(2 gamma J_ij)_{ij}
  exactly (RZ(l) = exp(-i l Z / 2), RZZ(l) = exp(-i l ZZ / 2)), with no global
  phase left over. The terms commute; RZZs are emitted in a greedy edge
  colouring (layers of disjoint pairs) so the logical 2q depth is small.
* X mixer: exp(-i beta X) = RX(2 beta) on every qubit.
* Warm mixer (qguc.warmstart): H_M = -(cos t Z + sin t X) = -RY(t) Z RY(-t), so
      exp(-i beta H_M) = RY(t) RZ(-2 beta) RY(-t),
  which as a circuit is RY(-t), then RZ(-2 beta), then RY(t).
* Initial state: H on every qubit (arm A), or RY(t_j)|0>, t_j = 2 asin(sqrt(c_j)),
  for a warm state, with c regularised exactly as qguc.arms.run_arm does.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from qguc.arms import ARMS
from qguc.warmstart import regularise, thetas_from_c

COUPLING_TOL = 1e-12  # |J_ij| below this is treated as an absent coupling


def arm_c(problem, arm: str, eps: float, seed: int = 0):
    """The regularised warm-start vector of ``arm`` (None for arm A), exactly as
    qguc.arms.run_arm builds it (``seed`` matters only for arm E)."""
    spec = ARMS[arm]
    if spec.c_source is None:
        return None
    return regularise(spec.c_source(problem, seed, eps).c, eps)


def couplings(problem) -> list[tuple[int, int, float]]:
    """Non-zero (i, j, J_ij), i < j, of the normalised Ising model."""
    J = problem.ev.ising.J
    n = J.shape[0]
    return [(i, j, float(J[i, j])) for i in range(n) for j in range(i + 1, n) if abs(J[i, j]) > COUPLING_TOL]


def coupling_kind(instance, i: int, j: int) -> str:
    """'demand' (two blocks in the same hour: demand penalty) or 'startup'
    (the same block in consecutive hours: start-up cost)."""
    N = instance.n_plants
    (pi, ti), (pj, tj) = (i % N, i // N), (j % N, j // N)
    if ti == tj:
        return "demand"
    if pi == pj and abs(ti - tj) == 1:
        return "startup"
    return "other"


def _colour_layers(edges):
    """Greedy edge colouring: list of layers, each a list of qubit-disjoint edges."""
    layers: list[list] = []
    busy: list[set] = []
    for e in edges:
        i, j = e[0], e[1]
        for layer, used in zip(layers, busy):
            if i not in used and j not in used:
                layer.append(e)
                used.update((i, j))
                break
        else:
            layers.append([e])
            busy.append({i, j})
    return layers


def to_qiskit(problem, arm: str, gammas, betas, eps: float = 0.1, seed: int = 0, c=None,
              measure: bool = True) -> QuantumCircuit:
    """The QAOA circuit of ``arm`` at angles (gammas, betas), on n qubits.

    ``c`` (regularised) overrides the arm's warm-start source, e.g. to use a
    stored vector; otherwise it is rebuilt with :func:`arm_c`. ``measure``
    appends ``measure_all`` (omit it to take a Statevector).
    """
    spec = ARMS[arm]
    gammas, betas = np.atleast_1d(np.asarray(gammas, float)), np.atleast_1d(np.asarray(betas, float))
    if gammas.shape != betas.shape:
        raise ValueError("gammas and betas must have the same length p")
    n = problem.n
    h = problem.ev.ising.h
    if spec.c_source is not None and c is None:
        c = arm_c(problem, arm, eps, seed)
    thetas = None if c is None else thetas_from_c(np.asarray(c, float))

    qc = QuantumCircuit(n, name=f"qaoa_{arm}_p{len(gammas)}")
    if spec.warm_state:
        for j in range(n):
            qc.ry(float(thetas[j]), j)
    else:
        qc.h(range(n))
    layers = _colour_layers(couplings(problem))
    for gamma, beta in zip(gammas, betas):
        for j in range(n):
            if abs(h[j]) > COUPLING_TOL:
                qc.rz(2.0 * gamma * float(h[j]), j)
        for layer in layers:
            for i, j, Jij in layer:
                qc.rzz(2.0 * gamma * Jij, i, j)
        if spec.warm_mixer:
            for j in range(n):
                qc.ry(-float(thetas[j]), j)
                qc.rz(-2.0 * beta, j)
                qc.ry(float(thetas[j]), j)
        else:
            qc.rx(2.0 * beta, range(n))
    if measure:
        qc.measure_all()
    return qc


# ---- bit order ----------------------------------------------------------------


def our_bitstring(k: int, n: int) -> str:
    """Our state k written as 'x_0 x_1 ... x_{n-1}' (variable order, left to right)."""
    return "".join(str((k >> j) & 1) for j in range(n))


def decode_counts(counts: dict, n: int) -> dict[str, float]:
    """Qiskit counts -> {our bitstring: probability}.

    THE one place the bit order is converted. A Qiskit key prints qubit 0
    RIGHTMOST ('q_{n-1} ... q_1 q_0'), possibly with spaces between classical
    registers; qubit j = variable j, so our bitstring 'x_0 ... x_{n-1}' is the
    key reversed. Probabilities are counts / total shots.
    """
    total = sum(counts.values())
    out: dict[str, float] = {}
    for key, v in counts.items():
        bits = key.replace(" ", "")
        if len(bits) != n:
            raise ValueError(f"counts key {key!r} has {len(bits)} bits, expected {n}")
        ours = bits[::-1]
        out[ours] = out.get(ours, 0.0) + v / total
    return out


def bitstring_to_index(bits: str) -> int:
    """Our bitstring 'x_0 ... x_{n-1}' -> state number k = sum x_j 2^j."""
    return sum(1 << j for j, b in enumerate(bits) if b == "1")


def counts_to_probs(counts: dict, n: int) -> np.ndarray:
    """Qiskit counts -> length-2^n probability vector in our state numbering."""
    p = np.zeros(1 << n)
    for bits, v in decode_counts(counts, n).items():
        p[bitstring_to_index(bits)] += v
    return p
