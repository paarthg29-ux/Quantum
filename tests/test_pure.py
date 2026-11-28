"""Tests for qguc.pure, the dependency-free reference simulator.

1. No-library check: every module of qguc/pure except adapter.py imports
   only ``math`` and ``random`` (static AST scan + a runtime import with
   numpy/scipy/torch/pennylane/qguc blocked).
2. Equivalence with the vectorised production path (qguc.fastsim,
   qguc.warmstart, qguc.sampling) to 1e-12.
3. Hand-checkable cases, unitarity, norm after every layer.
4. Sanity limits of the warm start.
5. Injected faults: each broken variant must make the equivalence suite fail.

Five functions are stubs to be written by hand (statevector.apply_gate,
hamiltonian.energy_vector, circuit.apply_cost_layer, circuit.warm_mixer_gate,
optimise.nelder_mead). Every test that needs one of them SKIPS with a message
naming it while it still raises NotImplementedError, so the suite stays green
until they are filled in.

Statevector comparison. A QAOA state is compared up to global phase:
|<psi_ref|psi_pure>| must be 1 to 1e-12. That number is only SECOND order
in the error (|delta| moves it by ~|delta|^2 / 2, so 1e-12 there certifies
~1e-6 in amplitude), so each state is also compared entry by entry AFTER
removing the global phase <psi_ref|psi_pure> / |<psi_ref|psi_pure>|, which is
first order and is held to the same 1e-12.

Why a gate-level check exists. Both QAOA mixers are SYMMETRIC 2x2 matrices
(u01 = u10), and the cold mixer is the same gate on every qubit. A
transposed gate is therefore invisible to every QAOA-level comparison, and
a reversed qubit order is invisible to every cold-start one.
check_gate_equivalence applies random non-symmetric unitaries to random
states so both faults are caught; test_transposed_gate_invisible_to_qaoa_checks
documents the blind spot.
"""

import ast
import math
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from qguc import fastsim, metrics, sampling, warmstart
from qguc.exact import index_to_bits
from qguc.pure import adapter, circuit, hamiltonian, measure, optimise
from qguc.pure import exact as pexact
from qguc.pure import statevector as sv

TOL = 1e-12
ROOT = Path(__file__).resolve().parents[1]
PURE_DIR = ROOT / "qguc" / "pure"
ALLOWED = {"math", "random"}
EXPECTED_MODULES = {"__init__", "statevector", "hamiltonian", "circuit", "measure", "optimise", "exact"}


# ---- stub status -------------------------------------------------------------


def _is_stub(fn) -> bool:
    try:
        fn()
    except NotImplementedError:
        return True
    except Exception:  # implemented but wrong: let the real tests report it
        return False
    return False


STUBS = {
    "apply_gate": ("qguc.pure.statevector.apply_gate", lambda: sv.apply_gate([1 + 0j, 0j], sv.X, 0)),
    "energy_vector": ("qguc.pure.hamiltonian.energy_vector", lambda: hamiltonian.energy_vector([[0.0]], 0.0, 1)),
    "apply_cost_layer": ("qguc.pure.circuit.apply_cost_layer",
                         lambda: circuit.apply_cost_layer([1 + 0j, 0j], [0.0, 0.0], 0.1)),
    "warm_mixer_gate": ("qguc.pure.circuit.warm_mixer_gate", lambda: circuit.warm_mixer_gate(0.1, 0.3)),
    "nelder_mead": ("qguc.pure.optimise.nelder_mead",
                    lambda: optimise.nelder_mead(lambda x: x[0] ** 2, [1.0], max_evals=5)),
}
PENDING = frozenset(name for name, (_, probe) in STUBS.items() if _is_stub(probe))
SIM = ("apply_gate", "energy_vector", "apply_cost_layer", "warm_mixer_gate")  # all a QAOA circuit needs


def require(*names):
    missing = [STUBS[n][0] for n in names if n in PENDING]
    if missing:
        pytest.skip("waiting for the hand-written " + ", ".join(missing)
                    + " (still raises NotImplementedError)")


# ---- helpers -------------------------------------------------------------------


def as_np(psi):
    return np.array(psi, dtype=np.complex128)


def to_list(a):
    return [complex(v) for v in np.asarray(a).ravel()]


def gate_list(U):
    U = np.asarray(U, dtype=np.complex128)
    return [[complex(U[0, 0]), complex(U[0, 1])], [complex(U[1, 0]), complex(U[1, 1])]]


def random_state(n, rng):
    v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    return v / np.linalg.norm(v)


def random_unitary(rng):
    """Haar-ish random 2x2 unitary; generically NOT symmetric."""
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Qm, R = np.linalg.qr(Z)
    U = Qm * (np.diag(R) / np.abs(np.diag(R)))
    assert abs(U[0, 1] - U[1, 0]) > 1e-3
    return U


def random_ising(n, rng):
    return rng.uniform(-1, 1, n), np.triu(rng.uniform(-1, 1, (n, n)), 1)


def max_dev(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=np.complex128) - np.asarray(b, dtype=np.complex128))))


def check_state(ref, pure, label):
    """Agreement up to global phase (see module docstring)."""
    pure = as_np(pure)
    assert pure.shape == ref.shape, f"{label}: state length {pure.shape[0]}, expected {ref.shape[0]}"
    ov = np.vdot(ref, pure)
    assert abs(abs(ov) - 1.0) <= TOL, f"{label}: |<psi_ref|psi_pure>| = {abs(ov):.16f}, not 1 to {TOL}"
    dev = float(np.max(np.abs(pure - (ov / abs(ov)) * ref)))
    assert dev <= TOL, f"{label}: max |psi_pure - e^(i phi) psi_ref| = {dev:.3e} > {TOL}"


def pure_ug_u(U):
    """U^dagger U in pure Python."""
    return [[sum(U[k][i].conjugate() * U[k][j] for k in range(2)) for j in range(2)] for i in range(2)]


# ---- equivalence checks (also the target of the fault-injection tests) ----------


def check_warm_state(n, seed=0):
    rng = np.random.default_rng([11, n, seed])
    c = rng.uniform(0.1, 0.9, n)
    ref = warmstart.warm_initial_state(c)
    got = sv.warm_state([float(v) for v in c])
    d = max_dev(got, ref)  # product state from a given c: no phase freedom
    assert d <= TOL, f"warm_state n={n}: max deviation {d:.3e} > {TOL}"


def check_measurements(n, seed=0):
    rng = np.random.default_rng([12, n, seed])
    psi = random_state(n, rng)
    E = rng.normal(size=1 << n)
    psi_l, E_l = to_list(psi), [float(e) for e in E]
    P_ref = fastsim.probabilities(psi)
    d = max_dev(measure.probabilities(psi_l), P_ref)
    assert d <= TOL, f"probabilities n={n}: max deviation {d:.3e}"
    d = abs(measure.expectation(psi_l, E_l) - fastsim.expectation(psi, E))
    assert d <= TOL, f"expectation n={n}: deviation {d:.3e}"
    check_best_of_k(measure.probabilities(psi_l), E_l, P_ref, E, f"random state n={n}")


def check_best_of_k(P, E, P_ref, E_ref, label):
    e_min, e_max, ground = pexact.brute_force(E)
    order = np.argsort(E_ref, kind="stable")
    tol = 1e-12 * max(abs(E_ref.min()), abs(E_ref.max()), 1.0)
    ref_ground = np.flatnonzero(E_ref <= E_ref.min() + tol)
    assert sorted(ground) == sorted(ref_ground.tolist()), f"{label}: ground set {ground} != {ref_ground}"
    assert e_min == pytest.approx(E_ref.min(), abs=TOL) and e_max == pytest.approx(E_ref.max(), abs=TOL)
    for K in sampling.KS:
        ref = float(sampling.best_of_k_weights(P_ref[order], K)[: len(ref_ground)].sum())
        got = measure.prob_best_of_k_is_optimal(P, ground, K)
        assert abs(got - ref) <= TOL, f"{label}: P(best of {K} optimal) = {got!r}, reference {ref!r}"


def check_gate_equivalence(n, seed=0):
    rng = np.random.default_rng([13, n, seed])
    psi = random_state(n, rng)
    for q in range(n):
        U = random_unitary(rng)
        ref = fastsim.apply_single_qubit(psi, q, U)
        buf = to_list(psi)
        sv.apply_gate(buf, gate_list(U), q)
        d = max_dev(buf, ref)  # a given matrix on a given state: no phase freedom
        assert d <= TOL, f"apply_gate n={n} q={q}: max deviation {d:.3e} > {TOL}"


def check_energy_vector(n, seed=0):
    rng = np.random.default_rng([14, n, seed])
    h, J = random_ising(n, rng)
    ref = fastsim.ising_energy_vector(h, J)
    Q, offset, nn = adapter.ising_to_qubo_lists(h, J)
    E = hamiltonian.energy_vector(Q, offset, nn)
    assert len(E) == 1 << n, f"energy_vector n={n}: length {len(E)}, expected {1 << n}"
    d = max_dev(E, ref)
    assert d <= TOL, f"energy_vector n={n}: max deviation {d:.3e} > {TOL}"


def check_warm_mixer_gate(seed=0):
    rng = np.random.default_rng([15, seed])
    c = rng.uniform(0.1, 0.9, 6)
    thetas = sv.thetas_from_c([float(v) for v in c])
    mixer = warmstart.WarmStartMixer(c)
    for beta in rng.uniform(-np.pi, np.pi, 5):
        ref = mixer.unitaries(beta)
        for j, th in enumerate(thetas):
            d = max_dev(circuit.warm_mixer_gate(float(beta), th), ref[j])
            assert d <= TOL, f"warm_mixer_gate beta={beta:.3f} theta={th:.3f}: deviation {d:.3e}"


def qaoa_case(n, p, warm, seed=0):
    rng = np.random.default_rng([16, n, p, int(warm), seed])
    h, J = random_ising(n, rng)
    gammas, betas = rng.uniform(-np.pi, np.pi, p), rng.uniform(-np.pi / 2, np.pi / 2, p)
    c = rng.uniform(0.1, 0.9, n) if warm else None
    return h, J, gammas, betas, c


def check_qaoa_equivalence(n, p, warm, seed=0):
    h, J, gammas, betas, c = qaoa_case(n, p, warm, seed)
    label = f"QAOA n={n} p={p} {'warm' if warm else 'cold'}"
    E_ref = fastsim.ising_energy_vector(h, J)
    if warm:
        sim = fastsim.QAOASimulator(E_ref, initial_state=warmstart.warm_initial_state(c),
                                    mixer=warmstart.WarmStartMixer(c))
    else:
        sim = fastsim.QAOASimulator(E_ref)
    ref = sim.state(gammas, betas)

    Q, offset, _ = adapter.ising_to_qubo_lists(h, J)
    E = hamiltonian.energy_vector(Q, offset, n)
    c_l = None if c is None else [float(v) for v in c]
    psi = circuit.qaoa_state(E, [float(g) for g in gammas], [float(b) for b in betas], c=c_l)
    check_state(ref, psi, label)

    e_ref = fastsim.expectation(ref, E_ref)
    e = measure.expectation(psi, E)
    assert abs(e - e_ref) <= TOL, f"{label}: <H_C> = {e!r}, reference {e_ref!r} (|diff| {abs(e - e_ref):.3e})"
    f = circuit.qaoa_objective(E, p, c_l)
    e_obj = f([float(v) for v in gammas] + [float(v) for v in betas])
    assert abs(e_obj - e_ref) <= TOL, f"{label}: qaoa_objective {e_obj!r}, reference {e_ref!r}"

    P_ref = fastsim.probabilities(ref)
    P = measure.probabilities(psi)
    d = max_dev(P, P_ref)
    assert d <= TOL, f"{label}: probabilities max deviation {d:.3e}"
    check_best_of_k(P, E, P_ref, E_ref, label)


def equivalence_suite():
    """Every equivalence check whose functions exist, on a small set of cases."""
    for n in (1, 3, 6):
        check_warm_state(n)
    for n in (2, 5):
        check_measurements(n)
    if "apply_gate" not in PENDING:
        for n in (1, 3, 5):
            check_gate_equivalence(n)
    if "energy_vector" not in PENDING:
        for n in (4, 6):
            check_energy_vector(n)
    if "warm_mixer_gate" not in PENDING:
        check_warm_mixer_gate()
    if not PENDING.intersection(SIM):
        qaoa_checks()


def qaoa_checks():
    for n in (4, 5):
        for p in (1, 2):
            for warm in (False, True):
                check_qaoa_equivalence(n, p, warm)


# =================================================================================
# 1. NO-LIBRARY CHECK
# =================================================================================

PURE_FILES = sorted(p for p in PURE_DIR.glob("*.py") if p.name != "adapter.py")


def forbidden_imports(path: Path) -> list[str]:
    """Every import in ``path`` that is not math/random or a sibling module of
    qguc/pure (relative, one level, never adapter), with its line number."""
    siblings = {p.stem for p in PURE_FILES} - {"__init__"}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED:
                    bad.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            dots = "." * node.level
            names = ", ".join(a.name for a in node.names)
            if node.level == 0:
                if (node.module or "").split(".")[0] not in ALLOWED:
                    bad.append(f"line {node.lineno}: from {node.module} import {names}")
            else:
                targets = [node.module] if node.module else [a.name for a in node.names]
                if node.level != 1 or any(t.split(".")[0] not in siblings for t in targets):
                    bad.append(f"line {node.lineno}: from {dots}{node.module or ''} import {names} "
                               f"(relative imports may only reach {sorted(siblings)})")
        elif isinstance(node, ast.Name) and node.id in ("__import__", "exec", "eval"):
            bad.append(f"line {node.lineno}: use of {node.id} (dynamic import / code execution)")
        elif isinstance(node, ast.Attribute) and node.attr == "import_module":
            bad.append(f"line {node.lineno}: use of .import_module (dynamic import)")
    return bad


def test_pure_package_has_the_expected_modules():
    """Guards the scan below against passing vacuously on a renamed or empty folder."""
    assert {p.stem for p in PURE_FILES} >= EXPECTED_MODULES, (
        f"qguc/pure is missing {sorted(EXPECTED_MODULES - {p.stem for p in PURE_FILES})}")


@pytest.mark.parametrize("path", PURE_FILES, ids=lambda p: p.name)
def test_no_library_imports(path):
    bad = forbidden_imports(path)
    assert not bad, (f"qguc/pure/{path.name} must import only {sorted(ALLOWED)} from the standard library "
                     f"(plus sibling modules of qguc/pure), but has:\n  " + "\n  ".join(bad))


def test_scanner_rejects_forbidden_imports(tmp_path):
    """The scanner itself must be able to fail."""
    f = tmp_path / "bad.py"
    f.write_text("import math\nimport numpy as np\nfrom scipy import linalg\nfrom qguc import fastsim\n"
                 "from . import adapter\nimport cmath\nx = __import__('torch')\n", encoding="utf-8")
    bad = forbidden_imports(f)
    for needle in ("import numpy", "from scipy", "from qguc", "adapter", "import cmath", "__import__"):
        assert any(needle in b for b in bad), f"scanner missed {needle!r}: {bad}"
    assert not any("import math" in b for b in bad)


def test_runtime_import_with_libraries_blocked():
    """Import the package as a top-level package (bypassing qguc/__init__, which
    loads numpy) in a fresh interpreter where numpy, scipy, torch, pennylane and
    qguc cannot be imported, and run a small computation."""
    code = textwrap.dedent(f"""
        import sys
        BLOCK = {{"numpy", "scipy", "torch", "pennylane", "qguc"}}
        class Blocker:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in BLOCK:
                    raise ImportError("blocked: " + name)
                return None
        sys.meta_path.insert(0, Blocker())
        sys.path.insert(0, {str(PURE_DIR.parent)!r})
        import pure
        from pure import circuit, exact, hamiltonian, measure, optimise, statevector
        psi = statevector.warm_state([0.2, 0.5, 0.7])
        assert abs(statevector.norm(psi) - 1) < 1e-12
        assert abs(sum(measure.probabilities(psi)) - 1) < 1e-12
        loaded = sorted(m for m in sys.modules if m.split(".")[0] in BLOCK)
        assert not loaded, loaded
        print("ok")
    """)
    res = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert res.returncode == 0 and res.stdout.strip() == "ok", (
        f"qguc/pure cannot be imported without the blocked libraries:\n{res.stderr}")


# =================================================================================
# 2. EQUIVALENCE WITH THE VECTORISED IMPLEMENTATION
# =================================================================================

NS = tuple(range(4, 13))
PS = (1, 2, 3)


@pytest.mark.parametrize("warm", (False, True), ids=("cold", "warm"))
@pytest.mark.parametrize("p", PS)
@pytest.mark.parametrize("n", NS)
def test_qaoa_matches_vectorised(n, p, warm):
    """State up to global phase, <H_C>, probabilities, exact best-of-K: all 1e-12."""
    require(*SIM)
    check_qaoa_equivalence(n, p, warm)


@pytest.mark.parametrize("n", NS)
def test_energy_vector_matches_vectorised(n):
    require("energy_vector")
    check_energy_vector(n)


@pytest.mark.parametrize("n", range(1, 11))
def test_apply_gate_matches_vectorised(n):
    require("apply_gate")
    check_gate_equivalence(n)


def test_warm_mixer_gate_matches_vectorised():
    require("warm_mixer_gate")
    for seed in range(4):
        check_warm_mixer_gate(seed)


@pytest.mark.parametrize("n", range(1, 13))
def test_warm_state_matches_vectorised(n):
    check_warm_state(n)


@pytest.mark.parametrize("n", NS)
def test_measurements_match_vectorised(n):
    """probabilities, expectation and exact best-of-K on random states (no stubs needed)."""
    check_measurements(n)


@pytest.mark.parametrize("n", (3, 8, 12))
def test_brute_force_and_ratio_match_vectorised(n):
    rng = np.random.default_rng([17, n])
    E = rng.normal(size=1 << n)
    e_min, e_max, ground = pexact.brute_force([float(e) for e in E])
    assert ground == [int(np.argmin(E))] and e_min == E.min() and e_max == E.max()
    for e in rng.normal(size=10):
        assert abs(pexact.approximation_ratio(float(e), e_min, e_max)
                   - float(metrics.approximation_ratio(e, e_min, e_max))) <= TOL
    assert pexact.approximation_ratio(3.0, 3.0, 3.0) == 1.0


def test_brute_force_reports_degenerate_ground_states_in_order():
    assert pexact.brute_force([2.0, -1.0, 0.5, -1.0, 7.0]) == (-1.0, 7.0, [1, 3])


@pytest.mark.parametrize("n", (1, 4, 9))
def test_bits_and_index_of_match_vectorised(n):
    for k in range(1 << n):
        assert sv.bits(k, n) == index_to_bits(k, n).tolist()
        assert sv.index_of(sv.bits(k, n)) == k


def test_apply_gate_in_place_and_returns_psi():
    require("apply_gate")
    buf = sv.zero_state(2)
    out = sv.apply_gate(buf, sv.X, 1)
    assert out is buf, "apply_gate must modify psi in place and return the same list"


# =================================================================================
# 3. HAND-CHECKABLE CASES
# =================================================================================

S = 1.0 / math.sqrt(2.0)


def assert_vec(got, expected, tol=1e-15):
    assert len(got) == len(expected)
    for k, (g, e) in enumerate(zip(got, expected)):
        assert abs(g - e) <= tol, f"amplitude {k}: got {g}, expected {e}\n  got      {got}\n  expected {expected}"


def test_gate_literals():
    assert_vec(sum(sv.H, []), [S, S, S, -S])
    assert_vec(sum(sv.X, []), [0, 1, 1, 0])
    assert_vec(sum(sv.Z, []), [1, 0, 0, -1])
    assert_vec(sum(sv.ry(math.pi / 2), []), [S, -S, S, S])
    assert_vec(sum(sv.rx(math.pi), []), [0, -1j, -1j, 0])
    assert_vec(sum(circuit.x_mixer_gate(math.pi / 2), []), [0, -1j, -1j, 0])


def test_simple_states():
    assert sv.zero_state(2) == [1, 0, 0, 0]
    assert_vec(sv.plus_state(2), [0.5] * 4)
    assert_vec(sv.warm_state([1.0, 0.0]), [0, 1, 0, 0])  # x_0 = 1, x_1 = 0 -> k = 1
    assert sv.norm([3 + 4j, 0j]) == 5.0
    assert sv.inner([1j, 0j], [1j, 0j]) == 1


@pytest.mark.parametrize("U, start, expected", [
    (sv.H, [1, 0], [S, S]),
    (sv.H, [0, 1], [S, -S]),
    (sv.X, [1, 0], [0, 1]),
    (sv.X, [0, 1], [1, 0]),
    (sv.Z, [1, 0], [1, 0]),
    (sv.Z, [0, 1], [0, -1]),
    (sv.ry(math.pi / 2), [1, 0], [S, S]),
    (sv.ry(math.pi), [1, 0], [0, 1]),
], ids=("H|0>", "H|1>", "X|0>", "X|1>", "Z|0>", "Z|1>", "RY(pi/2)|0>", "RY(pi)|0>"))
def test_one_qubit_hand_cases(U, start, expected):
    require("apply_gate")
    assert_vec(sv.apply_gate([complex(a) for a in start], U, 0), expected)


def test_two_qubit_hand_cases():
    """Index k = x_0 + 2 x_1: |x_1 x_0> = |00>, |01>, |10>, |11> at k = 0, 1, 2, 3."""
    require("apply_gate")
    z = sv.zero_state
    assert_vec(sv.apply_gate(z(2), sv.X, 0), [0, 1, 0, 0])
    assert_vec(sv.apply_gate(z(2), sv.X, 1), [0, 0, 1, 0])
    assert_vec(sv.apply_gate(z(2), sv.H, 0), [S, S, 0, 0])
    assert_vec(sv.apply_gate(z(2), sv.H, 1), [S, 0, S, 0])
    assert_vec(sv.apply_gate(z(2), sv.ry(math.pi / 2), 1), [S, 0, S, 0])
    assert_vec(sv.apply_gate(sv.apply_gate(z(2), sv.H, 0), sv.H, 1), [0.5] * 4)
    assert_vec(sv.apply_gate([0, 0, 1 + 0j, 0], sv.Z, 1), [0, 0, -1, 0])
    assert_vec(sv.apply_gate([0, 0, 1 + 0j, 0], sv.Z, 0), [0, 0, 1, 0])
    assert_vec(sv.apply_gate([0, 0, 1 + 0j, 0], sv.X, 0), [0, 0, 0, 1])


CONSTRUCTORS = [
    ("H", (), lambda r: sv.H),
    ("X", (), lambda r: sv.X),
    ("Z", (), lambda r: sv.Z),
    ("ry", (), lambda r: sv.ry(r.uniform(-2 * math.pi, 2 * math.pi))),
    ("rx", (), lambda r: sv.rx(r.uniform(-2 * math.pi, 2 * math.pi))),
    ("x_mixer_gate", (), lambda r: circuit.x_mixer_gate(r.uniform(-math.pi, math.pi))),
    ("warm_mixer_gate", ("warm_mixer_gate",),
     lambda r: circuit.warm_mixer_gate(r.uniform(-math.pi, math.pi), r.uniform(0, math.pi))),
]


@pytest.mark.parametrize("name, needs, make", CONSTRUCTORS, ids=[c[0] for c in CONSTRUCTORS])
def test_unitarity(name, needs, make):
    require(*needs)
    rng = random.Random(0)
    for _ in range(25):
        M = pure_ug_u(make(rng))
        for i in range(2):
            for j in range(2):
                assert abs(M[i][j] - (1.0 if i == j else 0.0)) <= TOL, f"{name}: U^dagger U = {M}"


@pytest.mark.parametrize("warm", (False, True), ids=("cold", "warm"))
def test_norm_is_one_after_every_layer(warm):
    require(*SIM)
    n, p = 8, 3
    h, J, gammas, betas, c = qaoa_case(n, p, warm, seed=5)
    Q, offset, _ = adapter.ising_to_qubo_lists(h, J)
    E = hamiltonian.energy_vector(Q, offset, n)
    thetas = None if c is None else sv.thetas_from_c([float(v) for v in c])
    psi = sv.plus_state(n) if c is None else sv.warm_state([float(v) for v in c])
    assert abs(sv.norm(psi) - 1) <= TOL
    for layer, (g, b) in enumerate(zip(gammas, betas), 1):
        circuit.apply_cost_layer(psi, E, float(g))
        assert abs(sv.norm(psi) - 1) <= TOL, f"norm {sv.norm(psi)!r} after cost layer {layer}"
        circuit.apply_mixer(psi, circuit.mixer_gates(float(b), n, thetas))
        assert abs(sv.norm(psi) - 1) <= TOL, f"norm {sv.norm(psi)!r} after mixer layer {layer}"


def test_sample_follows_the_distribution():
    psi = [complex(math.sqrt(p)) for p in (0.1, 0.0, 0.6, 0.3)]
    shots = measure.sample(psi, 40000, random.Random(1))
    assert set(shots) <= {0, 2, 3}  # zero-probability state never drawn
    for k, p in ((0, 0.1), (2, 0.6), (3, 0.3)):
        assert abs(shots.count(k) / 40000 - p) < 0.01
    assert measure.sample(psi, 50, random.Random(7)) == measure.sample(psi, 50, random.Random(7))


# =================================================================================
# 4. SANITY LIMITS
# =================================================================================


def test_warm_mixer_at_half_pi_is_x_mixer_with_beta_reversed():
    require("warm_mixer_gate")
    for beta in np.linspace(-math.pi, math.pi, 13):
        d = max_dev(circuit.warm_mixer_gate(float(beta), math.pi / 2), circuit.x_mixer_gate(float(-beta)))
        assert d <= TOL, f"beta={beta}: warm_mixer_gate(beta, pi/2) differs from x_mixer_gate(-beta) by {d:.3e}"


@pytest.mark.parametrize("n", range(1, 11))
def test_warm_state_at_half_is_plus_state(n):
    assert max_dev(sv.warm_state([0.5] * n), sv.plus_state(n)) <= TOL
    assert sv.regularise([0.0, 1.0, 0.3], eps=0.5) == [0.5, 0.5, 0.5]  # the eps = 1/2 limit


def test_warm_start_is_fixed_point_of_its_mixer():
    """RY(theta)|0> is the ground state of H_M: U RY(theta)|0> = e^{i beta} RY(theta)|0>."""
    require("warm_mixer_gate")
    rng = random.Random(3)
    for _ in range(20):
        beta, th = rng.uniform(-math.pi, math.pi), rng.uniform(0, math.pi)
        U, R = circuit.warm_mixer_gate(beta, th), sv.ry(th)
        v = [R[0][0], R[1][0]]
        Uv = [U[0][0] * v[0] + U[0][1] * v[1], U[1][0] * v[0] + U[1][1] * v[1]]
        ph = complex(math.cos(beta), math.sin(beta))
        assert max(abs(Uv[i] - ph * v[i]) for i in range(2)) <= TOL


@pytest.mark.parametrize("warm", (False, True), ids=("cold", "warm"))
def test_zero_angles_return_the_initial_state(warm):
    require(*SIM)
    c = [0.2, 0.7, 0.4] if warm else None
    E = [float(k) for k in range(8)]
    psi = circuit.qaoa_state(E, [0.0, 0.0], [0.0, 0.0], c=c)
    assert max_dev(psi, sv.warm_state(c) if warm else sv.plus_state(3)) <= TOL


# =================================================================================
# 4b. NELDER-MEAD
# =================================================================================


def test_nelder_mead_quadratic():
    require("nelder_mead")
    calls = []

    def f(x):
        calls.append(list(x))
        return (x[0] - 1.0) ** 2 + 3.0 * (x[1] + 0.5) ** 2 + 0.5 * x[0] * x[1]

    x, fx, n_evals = optimise.nelder_mead(f, [0.0, 0.0], step=0.5, max_evals=1000, xatol=1e-9, fatol=1e-12)
    # exact minimiser of the quadratic: gradient zero
    A, b = np.array([[2.0, 0.5], [0.5, 6.0]]), np.array([2.0, -3.0])
    assert np.allclose(x, np.linalg.solve(A, b), atol=1e-6)
    assert n_evals == len(calls) and fx == f(x)


def test_nelder_mead_rosenbrock():
    require("nelder_mead")
    rosen = lambda x: 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2  # noqa: E731
    x, fx, _ = optimise.nelder_mead(rosen, [-1.2, 1.0], step=0.5, max_evals=5000, xatol=1e-10, fatol=1e-14)
    assert abs(x[0] - 1) < 1e-4 and abs(x[1] - 1) < 1e-4 and fx < 1e-8


def test_nelder_mead_respects_budget():
    require("nelder_mead")
    for budget in (1, 2, 3, 7, 40):
        calls = [0]

        def f(x):
            calls[0] += 1
            return math.sin(3 * x[0]) + math.cos(2 * x[1]) + 0.1 * x[2] ** 2

        _, _, n_evals = optimise.nelder_mead(f, [0.3, -0.2, 1.0], max_evals=budget, xatol=0, fatol=0)
        assert calls[0] <= budget and n_evals == calls[0], f"budget {budget}: f called {calls[0]} times"


def test_nelder_mead_matches_scipy():
    require("nelder_mead")
    from scipy.optimize import minimize

    def f(x):
        return (x[0] - 0.3) ** 2 + 2 * (x[1] + 0.1) ** 2 + 0.4 * math.sin(x[0] * x[1]) + 0.1 * x[2] ** 4 + x[2] ** 2

    x0, step = [1.0, -0.8, 0.6], 0.25
    simplex = [x0] + [[x0[j] + (step if j == i else 0.0) for j in range(3)] for i in range(3)]
    ref = minimize(f, x0, method="Nelder-Mead", options=dict(
        initial_simplex=simplex, xatol=1e-8, fatol=1e-10, maxfev=10000, adaptive=False))
    x, fx, n_evals = optimise.nelder_mead(f, x0, step=step, max_evals=10000, xatol=1e-8, fatol=1e-10)
    assert np.allclose(x, ref.x, atol=1e-6) and abs(fx - ref.fun) < 1e-10
    assert abs(n_evals - ref.nfev) <= 0.1 * ref.nfev, f"{n_evals} evaluations vs scipy {ref.nfev}"


# =================================================================================
# 5. INJECTED FAULTS: the equivalence suite must FAIL for every broken variant
# =================================================================================


def _transpose(U):
    return [[U[0][0], U[1][0]], [U[0][1], U[1][1]]]


def fault_transposed_gate(mp):
    orig = sv.apply_gate
    mp.setattr(sv, "apply_gate", lambda psi, U, q: orig(psi, _transpose(U), q))


def fault_reversed_qubit_order(mp):
    orig = sv.apply_gate
    mp.setattr(sv, "apply_gate", lambda psi, U, q: orig(psi, U, sv.n_qubits(len(psi)) - 1 - q))


def fault_swapped_read_order(mp):
    def broken(psi, U, q):  # writes psi[k0], then reads the NEW psi[k0] for psi[k1]
        s = 1 << q
        for b in range(0, len(psi), 2 * s):
            for k0 in range(b, b + s):
                k1 = k0 + s
                psi[k0] = U[0][0] * psi[k0] + U[0][1] * psi[k1]
                psi[k1] = U[1][0] * psi[k0] + U[1][1] * psi[k1]
        return psi

    mp.setattr(sv, "apply_gate", broken)


def fault_flipped_phase_sign(mp):
    orig = circuit.apply_cost_layer
    mp.setattr(circuit, "apply_cost_layer", lambda psi, E, gamma: orig(psi, E, -gamma))


def fault_energy_reversed_bit_order(mp):
    orig = hamiltonian.energy_vector

    def broken(Q, offset, n):
        E = orig(Q, offset, n)
        return [E[sv.index_of(sv.bits(k, n)[::-1])] for k in range(len(E))]

    mp.setattr(hamiltonian, "energy_vector", broken)


def fault_warm_mixer_beta_sign(mp):
    orig = circuit.warm_mixer_gate
    mp.setattr(circuit, "warm_mixer_gate", lambda beta, theta: orig(-beta, theta))


def fault_x_mixer_beta_sign(mp):
    orig = circuit.x_mixer_gate
    mp.setattr(circuit, "x_mixer_gate", lambda beta: orig(-beta))


def fault_warm_state_reversed_qubit_order(mp):
    orig = sv.warm_state
    mp.setattr(sv, "warm_state", lambda c: orig(list(c)[::-1]))


def fault_probabilities_drop_imaginary(mp):
    mp.setattr(measure, "probabilities", lambda psi: [z.real * z.real for z in psi])


def fault_best_of_k_off_by_one(mp):
    orig = measure.prob_best_of_k_is_optimal
    mp.setattr(measure, "prob_best_of_k_is_optimal", lambda probs, ground, K: orig(probs, ground, K - 1))


FAULTS = [  # (fault, stubs that must be implemented for the fault to mean anything)
    (fault_transposed_gate, ("apply_gate",)),
    (fault_reversed_qubit_order, ("apply_gate",)),
    (fault_swapped_read_order, ("apply_gate",)),
    (fault_flipped_phase_sign, SIM),
    (fault_energy_reversed_bit_order, ("energy_vector",)),
    (fault_warm_mixer_beta_sign, ("warm_mixer_gate",)),
    (fault_x_mixer_beta_sign, SIM),
    (fault_warm_state_reversed_qubit_order, ()),
    (fault_probabilities_drop_imaginary, ()),
    (fault_best_of_k_off_by_one, ()),
]


@pytest.mark.parametrize("fault, needs", FAULTS, ids=[f.__name__[len("fault_"):] for f, _ in FAULTS])
def test_injected_fault_is_detected(fault, needs, monkeypatch):
    require(*needs)
    equivalence_suite()  # unpatched it must pass, or "it fails when broken" proves nothing
    fault(monkeypatch)
    with pytest.raises(AssertionError):
        equivalence_suite()


def test_transposed_gate_invisible_to_qaoa_checks(monkeypatch):
    """Both mixers are symmetric, so QAOA-level checks alone pass with a
    transposed gate; the gate-level check is what catches it."""
    require(*SIM)
    fault_transposed_gate(monkeypatch)
    qaoa_checks()  # passes
    with pytest.raises(AssertionError):
        check_gate_equivalence(3)
