"""Glue between the numpy pipeline and qguc.pure. NOT part of the reference
implementation: it may use numpy and qguc, and nothing in qguc.pure imports it.

Its only job is to hand the pure package plain Python data: an
upper-triangular list-of-lists Q, a float offset, and lists of floats.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from qguc.config import FROZEN, OperatingPoint
from qguc.exact import solve_lp_relaxation
from qguc.ising import normalise, qubo_to_ising
from qguc.qubo import QUBO, build_qubo


def _lists(Q: np.ndarray) -> list[list[float]]:
    return [[float(v) for v in row] for row in np.triu(np.asarray(Q, float))]


def qubo_lists(qubo: QUBO, normalised: bool = True) -> tuple[list[list[float]], float, int]:
    """(Q, offset, n) as plain lists/floats.

    normalised=True rescales to the units of qguc.fastsim.energy_vector:
    with the normalised Ising model (E_phys = const + scale * E_norm),
    Q / scale and (offset - const) / scale give E_norm exactly, so gamma has
    the same meaning in both implementations. normalised=False returns the
    physical QUBO (INR).
    """
    Q, offset = np.asarray(qubo.Q, float), float(qubo.offset)
    if normalised:
        ising = normalise(qubo_to_ising(qubo))
        Q, offset = Q / ising.scale, (offset - ising.const) / ising.scale
    return _lists(Q), float(offset), int(qubo.n_vars)


def ising_to_qubo_lists(h, J) -> tuple[list[list[float]], float, int]:
    """QUBO lists whose energies equal the Ising energy
    E(z) = sum_i h_i z_i + sum_{i<j} J_ij z_i z_j with z = 1 - 2x
    (qguc.fastsim.ising_energy_vector). Substituting z = 1 - 2x:

        offset  = sum_i h_i + sum_{i<j} J_ij
        Q[i][i] = -2 h_i - 2 sum_{j != i} J_ij
        Q[i][j] = 4 J_ij  (i < j)
    """
    h = np.asarray(h, float)
    J = np.triu(np.asarray(J, float), 1)
    row = J.sum(axis=1) + J.sum(axis=0)
    Q = 4.0 * J + np.diag(-2.0 * h - 2.0 * row)
    return _lists(Q), float(h.sum() + J.sum()), len(h)


@dataclasses.dataclass
class PureInstance:
    """Everything the pure package needs about one UC instance, as plain data."""

    Q: list
    offset: float
    n: int
    c_lp: list  # LP-relaxation warm start (arm D), NOT regularised
    plant_names: list
    capacity_mw: list
    demand_mw: list
    n_plants: int
    n_hours: int
    label: str

    def var_index(self, i: int, t: int) -> int:
        """Flat index of x[i, t] (the layout of UCInstance.var_index)."""
        return t * self.n_plants + i


def instance_lists(instance, point: OperatingPoint = FROZEN) -> PureInstance:
    """Apply ``point`` (demand bias, penalty weights), build the QUBO, and
    convert it plus the LP-relaxation c (target = QUBO's D_t + bias) to lists."""
    inst = instance
    if instance.demand_bias_mw != point.demand_bias_mw:
        inst = dataclasses.replace(instance, demand_bias_mw=point.demand_bias_mw)
    qubo = build_qubo(inst, point.lambda_demand, lambda_switch=point.lambda_switch)
    Q, offset, n = qubo_lists(qubo)
    lp = solve_lp_relaxation(inst, target="qubo")
    for i in range(inst.n_plants):  # guard: the flat layout below is what decoding assumes
        for t in range(inst.n_hours):
            assert int(inst.var_index(i, t)) == t * inst.n_plants + i
    return PureInstance(
        Q=Q, offset=offset, n=n, c_lp=[float(v) for v in lp.x],
        plant_names=[p.name for p in inst.plants], capacity_mw=[float(v) for v in inst.capacity],
        demand_mw=[float(v) for v in inst.demand_mw], n_plants=inst.n_plants, n_hours=inst.n_hours,
        label=inst.label,
    )
