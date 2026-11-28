"""Statevectors as plain Python lists, and the single-qubit gates.

Representation
--------------
A state on n qubits is a ``list`` of 2^n Python ``complex`` numbers. Basis
state k corresponds to the bit vector

    x_j = (k >> j) & 1,        j = 0 .. n-1,

so x_0 is the LEAST significant bit and qubit j is QUBO variable j. This is
the numbering of qguc.exact and qguc.fastsim, so a 2^n energy list indexed by
k means the same thing in both implementations. Z|0> = +|0>, Z|1> = -|1>.

A gate is a 2x2 nested list ``[[u00, u01], [u10, u11]]`` acting on the
column (amplitude of |0>, amplitude of |1>) of one qubit.

Only ``math`` is imported. ``cmath`` is deliberately not used: a phase
e^{-i a} is written ``complex(math.cos(a), -math.sin(a))``.
"""

import math

_S = 1.0 / math.sqrt(2.0)

H = [[complex(_S), complex(_S)], [complex(_S), complex(-_S)]]
X = [[0j, 1 + 0j], [1 + 0j, 0j]]
Z = [[1 + 0j, 0j], [0j, -1 + 0j]]


# ---- basis bookkeeping -----------------------------------------------------


def bits(k, n):
    """Bit vector of basis state k: ``[x_0, ..., x_{n-1}]``, x_j = (k >> j) & 1."""
    return [(k >> j) & 1 for j in range(n)]


def index_of(x):
    """Inverse of :func:`bits`: k = sum_j x_j 2^j."""
    k = 0
    for j, b in enumerate(x):
        if b:
            k |= 1 << j
    return k


def n_qubits(size):
    """n such that size == 2^n; raises ValueError otherwise."""
    n = size.bit_length() - 1
    if size < 1 or size != 1 << n:
        raise ValueError("length %d is not a power of two" % size)
    return n


# ---- states ------------------------------------------------------------------


def zero_state(n):
    """|0...0>: amplitude 1 on k = 0."""
    psi = [0j] * (1 << n)
    psi[0] = 1 + 0j
    return psi


def plus_state(n):
    """|+>^n: every amplitude 2^(-n/2)."""
    return [complex(2.0 ** (-n / 2.0))] * (1 << n)


def regularise(c, eps=0.1):
    """c_i -> min(max(c_i, eps), 1 - eps). At c_i in {0, 1} the warm mixer is
    diagonal and can never flip qubit i, so this is a correctness requirement
    (same rule as qguc.warmstart.regularise)."""
    if not 0.0 <= eps <= 0.5:
        raise ValueError("eps must be in [0, 0.5]")
    return [min(max(float(ci), eps), 1.0 - eps) for ci in c]


def thetas_from_c(c):
    """theta_i = 2 asin(sqrt(c_i)), so RY(theta_i)|0> has P(|1>) = c_i."""
    return [2.0 * math.asin(math.sqrt(ci)) for ci in c]


def warm_state(c):
    """prod_j RY(theta_j)|0>, theta_j = 2 asin(sqrt(c_j)), for an already
    regularised c (length n).

    Qubit j has amplitudes (cos(theta_j / 2), sin(theta_j / 2)) =
    (sqrt(1 - c_j), sqrt(c_j)), so amplitude k is the product over j of the
    one selected by bit j of k. Built qubit by qubit: adding qubit j as the
    new highest bit doubles the list as [a0 * psi, a1 * psi].
    """
    psi = [1 + 0j]
    for th in thetas_from_c(c):
        a0, a1 = math.cos(th / 2.0), math.sin(th / 2.0)
        psi = [a0 * v for v in psi] + [a1 * v for v in psi]
    return psi


# ---- vector utilities ---------------------------------------------------------


def inner(phi, psi):
    """<phi|psi> = sum_k conj(phi_k) psi_k."""
    re = math.fsum(a.real * b.real + a.imag * b.imag for a, b in zip(phi, psi))
    im = math.fsum(a.real * b.imag - a.imag * b.real for a, b in zip(phi, psi))
    return complex(re, im)


def norm(psi):
    """sqrt(sum_k |psi_k|^2), accumulated with math.fsum."""
    return math.sqrt(math.fsum(z.real * z.real + z.imag * z.imag for z in psi))


# ---- gates ------------------------------------------------------------------------


def ry(theta):
    """RY(theta) = exp(-i theta Y / 2) = [[cos t/2, -sin t/2], [sin t/2, cos t/2]]."""
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    return [[complex(c), complex(-s)], [complex(s), complex(c)]]


def rx(theta):
    """RX(theta) = exp(-i theta X / 2) = [[cos t/2, -i sin t/2], [-i sin t/2, cos t/2]]."""
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    return [[complex(c), complex(0.0, -s)], [complex(0.0, -s), complex(c)]]


def apply_gate(psi, U, q):
    """Apply the 2x2 gate ``U`` to qubit ``q`` of ``psi`` IN PLACE; return ``psi``.

    STUB: to be written by hand.

    Arguments
    ---------
    psi : list of 2^n complex, basis k <-> x_j = (k >> j) & 1 (module docstring).
    U   : [[u00, u01], [u10, u11]], acting on (amp of |0>, amp of |1>) of qubit q.
    q   : 0 <= q < n.

    Mathematics it must satisfy
    ---------------------------
    The 2^n amplitudes split into 2^(n-1) disjoint PAIRS (k0, k1) whose
    indices differ ONLY in bit q:

        bit q of k0 is 0,        k1 = k0 + 2^q.

    With stride s = 2^q these are exactly, for every block start
    b = 0, 2s, 4s, ... < 2^n and every offset r = 0 .. s-1,

        k0 = b + r,              k1 = b + r + s.

    Each pair is one 2-vector acted on by U:

        a0, a1     = psi[k0], psi[k1]          # read BOTH first ...
        psi[k0]    = u00 a0 + u01 a1           # ... then write both
        psi[k1]    = u10 a0 + u11 a1

    Both amplitudes must be read before either is written: computing
    psi[k1] from the already-overwritten psi[k0] is a different (wrong,
    non-unitary) map. Every pair is visited exactly once; nothing outside
    the pair is touched. The result equals (I (x) ... (x) U (x) ... (x) I) psi
    with U in tensor slot q counted from the least significant bit.

    Checked by tests/test_pure.py
    -----------------------------
    * agreement with qguc.fastsim.apply_single_qubit for random NON-symmetric
      unitaries, random states, every q, n = 1 .. 10, to 1e-12;
    * literal cases: H|0> = (|0> + |1>)/sqrt2; X on qubit 1 of |00> gives
      index 2; X on qubit 0 gives index 1; Z on qubit 1 of index 2 gives -1;
    * norm 1 is preserved for unitary U;
    * the injected faults "transposed U", "reversed qubit order (q -> n-1-q)"
      and "write psi[k0] before reading it for psi[k1]" are all detected.
    """
    raise NotImplementedError("qguc.pure.statevector.apply_gate is a stub: implement it by hand")
