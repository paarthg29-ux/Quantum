"""Derivative-free minimisation for the QAOA angles."""

import math  # noqa: F401  (available to the hand-written implementation)


def nelder_mead(f, x0, step=0.25, max_evals=200, xatol=1e-4, fatol=1e-6):
    """Minimise ``f`` from ``x0`` by the Nelder-Mead simplex method.

    STUB: to be written by hand.

    Arguments
    ---------
    f         : callable, list of d floats -> float.
    x0        : list of d floats (d >= 1).
    step      : edge length of the initial simplex.
    max_evals : hard budget; f is called AT MOST this many times.
    xatol, fatol : convergence tolerances (below).

    Returns
    -------
    (x_best, f_best, n_evals): the best vertex as a list, f(x_best) (the
    value already computed for it, not a new call), and the number of calls
    of f made.

    Algorithm it must implement (standard, non-adaptive coefficients)
    -----------------------------------------------------------------
    reflection alpha = 1, expansion eta = 2, contraction rho = 0.5,
    shrink sigma = 0.5.

    0. Initial simplex: v_0 = x0, v_i = x0 + step * e_i for i = 1..d
       (e_i = i-th unit vector). Evaluate all d+1 vertices.
    Then repeat:
    1. ORDER so that f(v_0) <= f(v_1) <= ... <= f(v_d) (ties: keep the
       earlier vertex first). v_0 is best, v_d worst, v_{d-1} second worst.
    2. STOP if the budget is spent, or if both
           max_i |f(v_i) - f(v_0)| <= fatol   and
           max_i max_j |v_i[j] - v_0[j]| <= xatol.
    3. CENTROID of all vertices except the worst: c = (1/d) sum_{i<d} v_i.
    4. REFLECT: x_r = c + alpha (c - v_d).
         if f(v_0) <= f_r < f(v_{d-1}): v_d <- x_r, go to 1.
    5. EXPAND (f_r < f(v_0)): x_e = c + eta (x_r - c);
         v_d <- x_e if f_e < f_r else x_r, go to 1.
    6. CONTRACT (f_r >= f(v_{d-1})):
         outside, if f_r < f(v_d): x_c = c + rho (x_r - c); accept if f_c <= f_r
         inside,  otherwise:       x_c = c + rho (v_d - c); accept if f_c < f(v_d)
         accepted: v_d <- x_c, go to 1.
    7. SHRINK (contraction rejected): v_i <- v_0 + sigma (v_i - v_0) for
       i = 1..d, re-evaluate those d vertices, go to 1.

    This is the variant scipy.optimize.minimize(method="Nelder-Mead",
    adaptive=False) implements, so with the same initial simplex the two
    follow the same path on a smooth function (up to rounding).

    Checked by tests/test_pure.py
    -----------------------------
    * minimises a convex quadratic and Rosenbrock to tolerance;
    * agrees with scipy's Nelder-Mead from the same initial simplex;
    * never calls f more than max_evals times; f_best == f(x_best).
    """
    raise NotImplementedError("qguc.pure.optimise.nelder_mead is a stub: implement it by hand")
