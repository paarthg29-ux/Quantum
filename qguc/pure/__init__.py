"""Dependency-free reference implementation of the QAOA statevector simulator.

Imports only ``math`` and ``random`` (enforced by tests/test_pure.py). The
numpy path in qguc.fastsim is the production code; this package is the
hand-written reference it is verified against. See README.md.

``adapter`` (numpy glue that turns a built QUBO into plain lists) is NOT
imported here, so importing this package never loads numpy by itself.
"""

from . import circuit, exact, hamiltonian, measure, optimise, statevector

__all__ = ["circuit", "exact", "hamiltonian", "measure", "optimise", "statevector"]
