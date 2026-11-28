"""Measurement statistics of a list statevector, all exact (no Monte Carlo)
except :func:`sample`."""

import math
import random


def probabilities(psi):
    """|psi_k|^2 for every k (Born rule), as a list of floats."""
    return [z.real * z.real + z.imag * z.imag for z in psi]


def expectation(psi, E):
    """<psi|H_C|psi> = sum_k |psi_k|^2 E[k] for diagonal H_C (math.fsum)."""
    return math.fsum(p * e for p, e in zip(probabilities(psi), E))


def sample(psi, shots, rng=None):
    """``shots`` basis-state indices drawn independently from |psi|^2.

    Inverse-CDF sampling: u ~ U(0, total), return the first k with
    cdf[k] > u (binary search, written out: ``bisect`` is not used so the
    package imports only math and random). ``rng`` is a random.Random
    (seeded for reproducibility); default a fresh unseeded one.
    """
    rng = random.Random() if rng is None else rng
    cdf, acc = [], 0.0
    for p in probabilities(psi):
        acc += p
        cdf.append(acc)
    total, last = cdf[-1], len(cdf) - 1
    out = []
    for _ in range(shots):
        u = rng.random() * total
        lo, hi = 0, last
        while lo < hi:  # smallest k with cdf[k] > u
            mid = (lo + hi) // 2
            if cdf[mid] > u:
                hi = mid
            else:
                lo = mid + 1
        out.append(lo)
    return out


def prob_best_of_k_is_optimal(probs, ground, K):
    """P(the lowest-energy of K independent measurements is a ground state).

    The best of K samples is optimal iff at least one sample lands in the
    ground set G, so with T = P(one sample is NOT in G) = sum_{k not in G} p_k,

        P = 1 - T^K.

    This is the closed form of qguc.sampling.best_of_k_weights summed over
    the ground block: in energy order T_j^K - T_{j+1}^K telescopes to
    T_0^K - T_|G|^K = 1 - T^K. ``probs`` is normalised here (sum 1) the way
    the reference normalises its tail sums; ``ground`` is the list of ground
    indices from exact.brute_force.
    """
    G = set(ground)
    total = math.fsum(probs)
    tail = math.fsum(p for k, p in enumerate(probs) if k not in G) / total
    return 1.0 - tail ** K
