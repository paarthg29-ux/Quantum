"""QAOA layers on a list statevector.

    |psi(gamma, beta)> = prod_{l=1..p} [ M(beta_l) exp(-i gamma_l H_C) ] |psi_0>

* Cold start: |psi_0> = |+>^n and M(beta) = prod_j exp(-i beta X_j).
* Warm start (Egger, Marecek & Woerner, Quantum 5, 479, 2021): for a
  regularised c, |psi_0> = prod_j RY(theta_j)|0> with theta_j =
  2 asin(sqrt(c_j)), and M(beta) = prod_j exp(-i beta H_M^(j)) with
  H_M^(j) = -(cos theta_j Z + sin theta_j X), whose GROUND state is exactly
  RY(theta_j)|0>.

H_C is diagonal, so the cost layer is an elementwise phase. The mixer is a
product of single-qubit gates, so it is n calls of statevector.apply_gate.

Same conventions as qguc.fastsim + qguc.warmstart, which this package is
checked against in tests/test_pure.py. Calls go through module attributes
(``sv.apply_gate``, ``apply_cost_layer``) so a test can monkeypatch them.
"""

import math

from . import measure
from . import statevector as sv


def apply_cost_layer(psi, E, gamma):
    """Apply exp(-i gamma H_C) to ``psi`` IN PLACE; return ``psi``.

    STUB: to be written by hand.

    Arguments
    ---------
    psi   : list of 2^n complex.
    E     : list of 2^n floats, E[k] = eigenvalue of H_C on basis state k
            (hamiltonian.energy_vector).
    gamma : float.

    Mathematics it must satisfy
    ---------------------------
    H_C is diagonal with entries E[k], so its exponential is diagonal too:

        psi[k] *= exp(-i gamma E[k])        for every k,

    with exp(-i a) = cos(a) - i sin(a). Use math.cos / math.sin
    (``complex(math.cos(a), -math.sin(a))``): cmath is not permitted in this
    package. The SIGN matters: exp(+i gamma E) is the circuit at -gamma and
    changes <H_C>.

    Checked by tests/test_pure.py
    -----------------------------
    * full-circuit agreement with qguc.fastsim.QAOASimulator, to 1e-12;
    * norm stays 1;
    * the injected fault "flipped phase sign" is detected.
    """
    raise NotImplementedError("qguc.pure.circuit.apply_cost_layer is a stub: implement it by hand")


def x_mixer_gate(beta):
    """exp(-i beta X) = cos(beta) I - i sin(beta) X = RX(2 beta)."""
    c, s = math.cos(beta), math.sin(beta)
    return [[complex(c), complex(0.0, -s)], [complex(0.0, -s), complex(c)]]


def warm_mixer_gate(beta, theta):
    """The 2x2 warm-start mixer unitary exp(-i beta H_M) for one qubit.

    STUB: to be written by hand.

    Arguments
    ---------
    beta  : float, the layer's mixer angle.
    theta : float, this qubit's warm angle, theta = 2 asin(sqrt(c)) for a
            regularised c (statevector.thetas_from_c).

    Mathematics it must satisfy
    ---------------------------
        U = exp(-i beta H_M),        H_M = -(cos(theta) Z + sin(theta) X)

    returned as [[u00, u01], [u10, u11]]. In terms of c: cos theta = 1 - 2c,
    sin theta = 2 sqrt(c (1 - c)), so H_M = [[2c-1, -2 sqrt(c(1-c))],
    [-2 sqrt(c(1-c)), 1-2c]] (qguc.warmstart.mixer_hamiltonians). Useful
    fact: (cos theta Z + sin theta X)^2 = I, so the exponential has a closed
    form in cos(beta), sin(beta) with no series or eigendecomposition.

    Properties (all tested)
    -----------------------
    * U is unitary for every (beta, theta);
    * RY(theta)|0> is the ground state of H_M (eigenvalue -1), so
      U RY(theta)|0> = e^{+i beta} RY(theta)|0>: the warm start is a fixed
      point up to phase;
    * theta = pi/2 (c = 1/2): H_M = -X, U = exp(+i beta X) =
      x_mixer_gate(-beta);
    * agreement with qguc.warmstart.WarmStartMixer(c).unitaries(beta) entry
      by entry to 1e-12 (exp(-i beta H_M) is one specific matrix, so there is
      no phase freedom at the gate level);
    * the injected fault "beta -> -beta" is detected.
    """
    raise NotImplementedError("qguc.pure.circuit.warm_mixer_gate is a stub: implement it by hand")


def apply_mixer(psi, gates):
    """Apply ``gates[q]`` to qubit q for q = 0 .. n-1, in place; return ``psi``.
    The single-qubit gates act on different qubits, so they commute and the
    order does not matter."""
    if len(gates) != sv.n_qubits(len(psi)):
        raise ValueError("%d gates for a %d-qubit state" % (len(gates), sv.n_qubits(len(psi))))
    for q, U in enumerate(gates):
        sv.apply_gate(psi, U, q)
    return psi


def mixer_gates(beta, n, thetas=None):
    """The n per-qubit mixer gates of one layer: X mixer if ``thetas`` is None,
    else the warm mixer with angle thetas[j] on qubit j."""
    if thetas is None:
        U = x_mixer_gate(beta)
        return [U] * n
    return [warm_mixer_gate(beta, th) for th in thetas]


def qaoa_state(E, gammas, betas, c=None):
    """|psi(gamma, beta)> as a new list.

    E      : 2^n energies (hamiltonian.energy_vector).
    gammas, betas : sequences of length p.
    c      : None for a cold start (|+>^n, X mixer); otherwise a REGULARISED
             warm-start vector of length n (statevector.regularise), which
             selects the warm initial state AND the warm mixer.
    """
    if len(gammas) != len(betas):
        raise ValueError("gammas and betas must have the same length p")
    n = sv.n_qubits(len(E))
    if c is None:
        thetas, psi = None, sv.plus_state(n)
    else:
        if len(c) != n:
            raise ValueError("c has length %d, state has %d qubits" % (len(c), n))
        thetas, psi = sv.thetas_from_c(c), sv.warm_state(c)
    for gamma, beta in zip(gammas, betas):
        apply_cost_layer(psi, E, gamma)
        apply_mixer(psi, mixer_gates(beta, n, thetas))
    return psi


def qaoa_objective(E, p, c=None):
    """f(params) = <psi|H_C|psi> with params = [gamma_1..gamma_p, beta_1..beta_p],
    the function an optimiser minimises."""

    def f(params):
        if len(params) != 2 * p:
            raise ValueError("expected %d parameters, got %d" % (2 * p, len(params)))
        psi = qaoa_state(E, params[:p], params[p:], c)
        return measure.expectation(psi, E)

    return f
