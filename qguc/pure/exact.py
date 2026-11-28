"""Exact reference quantities from the full energy list."""


def brute_force(E, rtol=1e-12):
    """(e_min, e_max, ground) for an energy list E.

    ``ground`` lists every k with E[k] <= e_min + rtol * max(|e_min|, |e_max|, 1)
    (degenerate ground states, the tolerance rule of qguc.exact.brute_force),
    sorted by energy then by index.
    """
    e_min, e_max = min(E), max(E)
    tol = rtol * max(abs(e_min), abs(e_max), 1.0)
    ground = sorted((k for k, e in enumerate(E) if e <= e_min + tol), key=lambda k: (E[k], k))
    return e_min, e_max, ground


def approximation_ratio(energy, e_min, e_max):
    """r = (E_max - E) / (E_max - E_min): 1 at the ground state, 0 at the worst.
    Invariant under E -> a E + b (a > 0), so units do not matter."""
    width = e_max - e_min
    if width == 0:
        return 1.0
    return (e_max - energy) / width
