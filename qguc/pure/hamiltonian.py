"""Diagonal of the cost Hamiltonian from a QUBO given as plain lists.

The QUBO arrives as an upper-triangular nested list ``Q`` (n x n, entries
below the diagonal are 0) and a float ``offset``, as produced by
qguc.pure.adapter. Because the cost Hamiltonian is diagonal in the
computational basis, everything QAOA needs from it is one real number per
basis state: E[k], the energy of bit vector x = bits(k, n).
"""

import math  # noqa: F401  (available to the hand-written implementation)

from . import statevector as sv  # noqa: F401  (sv.bits gives x for index k)


def energy_vector(Q, offset, n):
    """All 2^n QUBO energies, as a list of floats indexed by basis state k.

    STUB: to be written by hand.

    Arguments
    ---------
    Q      : n x n nested list of floats, upper triangular (Q[i][j] = 0 for i > j).
    offset : float constant.
    n      : number of variables (= qubits).

    Mathematics it must satisfy
    ---------------------------
    For every k in 0 .. 2^n - 1, with x = bits(k, n), i.e. x_i = (k >> i) & 1,

        E[k] = offset + sum_i Q[i][i] x_i + sum_{i<j} Q[i][j] x_i x_j

    (x_i^2 = x_i for binary x, which is why the diagonal is linear). Only the
    entries with i <= j are read. The returned list has length 2^n and plain
    Python floats.

    Units: whatever units Q and offset are in. adapter.qubo_lists returns
    them already rescaled so that E is the normalised Ising energy of
    qguc.fastsim.energy_vector (max|h, J| = 1), which keeps gamma O(1/sigma).

    Checked by tests/test_pure.py
    -----------------------------
    * agreement with qguc.fastsim.ising_energy_vector(h, J) for random h, J
      (converted with adapter.ising_to_qubo_lists), n = 4 .. 12, to 1e-12;
    * the injected fault "reversed bit order" is detected.

    Cost: 2^n states x O(n^2) terms. At n = 16 this is ~9e6 multiply-adds,
    a few seconds in CPython; it is computed once per instance.
    """
    raise NotImplementedError("qguc.pure.hamiltonian.energy_vector is a stub: implement it by hand")
