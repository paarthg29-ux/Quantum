# qguc.pure — dependency-free reference simulator

## What it is

A second implementation of the QAOA statevector simulator, written in plain
Python. The modules here import only `math` and `random`: no numpy, scipy,
torch, pennylane or anything from `qguc/`. `tests/test_pure.py` enforces this
with an AST scan of every file and with a runtime import in which those
libraries are blocked. The pure modules import no third-party libraries; importing them via the qguc package still loads numpy through qguc/__init__.py, which the no-library AST test does not cover.

| module | contents |
|---|---|
| `statevector.py` | list-of-complex states (`x_j = (k >> j) & 1`), `zero_state`, `plus_state`, `warm_state`, `bits`, `index_of`, `norm`, `inner`, gates `H X Z ry rx`, **`apply_gate`** |
| `hamiltonian.py` | **`energy_vector(Q, offset, n)`**: diagonal of H_C from a QUBO given as lists |
| `circuit.py` | **`apply_cost_layer`**, `x_mixer_gate`, **`warm_mixer_gate`**, `apply_mixer`, `qaoa_state`, `qaoa_objective` |
| `measure.py` | `probabilities`, `expectation`, `sample`, `prob_best_of_k_is_optimal` |
| `optimise.py` | **`nelder_mead`** |
| `exact.py` | `brute_force`, `approximation_ratio` |
| `adapter.py` | glue, **not** part of the implementation: may use numpy; turns a built QUBO / UC instance into plain lists |

The five functions in **bold** are written by hand. Each docstring states the
exact mathematics it must satisfy, so the files also serve as the spec.

## Why it exists

`qguc.fastsim` is the production path. It is vectorised numpy: strided
reshapes, grouped Kronecker products and BLAS matmuls, which make it about
40× faster but hard to read as physics. This package is the opposite: every
amplitude update is one visible line. That makes it the hand-written
**reference implementation**, and the numpy simulator is a **verified
performance port** of it. Neither replaces the other.

## Agreement (paragraph for the report)

> The numpy simulator used for all experiments is a performance port of a
> separate reference implementation written by hand in plain Python
> (`qguc/pure`, standard-library `math` and `random` only; an AST check in the
> test suite enforces this). The two were compared on random Ising
> Hamiltonians for n = 4–12 qubits and p = 1–3 layers, from both cold and
> warm starts. The statevectors agree up to global phase
> (|⟨ψ_ref|ψ_pure⟩| = 1, and entry by entry after the global phase is
> removed). ⟨H_C⟩, the measurement probabilities and the exact best-of-K
> success probabilities (K = 1, 128, 1024) agree too. All are held to an
> absolute tolerance of 10⁻¹²; the largest deviation observed was
> 2×10⁻¹³ (best-of-1024) and ≤2×10⁻¹⁴ for every other quantity. The
> equivalence tests fail for each of ten deliberately injected faults,
> among them a transposed gate, reversed qubit order, a flipped phase sign
> and an overwrite-before-read in the gate update.

The deviation figures were measured with throwaway versions of the five
hand-written functions. **Re-measure them once your own versions are in**
(re-run `tests/test_pure.py`; the margins are printed only on failure). Each
bound is asserted at 1e-12.

## Speed

On one L2 instance (16 qubits), p = 1, CPython 3.14, one energy evaluation
(state build + ⟨H_C⟩) takes about **0.45 s**. The numpy path takes
**0.011 s** on the same instance. At 10 qubits (L0) the pure version takes
0.005 s. `scripts/p1_pure_demo.py` prints the timing for your build.
