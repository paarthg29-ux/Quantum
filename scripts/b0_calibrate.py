"""Benchmark step 0a: operating point for the Kazarlis 10-unit benchmark (20 qubits),
by the SAME rule as Haryana (scripts/s2_calibrate.py, frozen L2 point):
qguc.calibrate.select_operating_point(grid, plateau = 1) -- 100% adequacy of the
QUBO ground state on every selection scenario, the neighbouring lambda grid points
also fully adequate, then the smallest worst-case encoding gap, then the mean gap,
then the Ising dynamic range, then the smaller bias.

Selection set: the train + val windows (12 windows x 2 jitters = 24 scenarios).
Test set: the 22 held-out scenarios, evaluated ONCE at the selected cell, after
selection (reported, never used to choose). Frozen before any QAOA run.

Grids (the only deviation, forced by units): costs here are in $, not INR (about
200 times smaller per MWh), and the fleet is 1662 MW, not 4442 MW.
  lambda_D: the Haryana step (1/8 decade) on 10^-4 .. 10^3.5 $/MW^2 (61 points),
            a superset of the Haryana range 10^0 .. 10^3.5.
  bias B:   the Haryana grid in MW (0 .. 400) together with that grid scaled by the
            capacity ratio 1662 / 4442 = 0.374, rounded to 5 MW (17 values).

    python scripts/b0_calibrate.py
Writes results/benchmark10/operating_point.json and calibration.txt.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qguc.benchmarks import kazarlis10 as K  # noqa: E402
from qguc.calibrate import cross_check, select_operating_point, sweep_grid, sweep_grid_parallel  # noqa: E402

OUT = ROOT / "results" / "benchmark10"
WORKERS = 12
PLATEAU = 1
LAMBDAS = 10.0 ** np.arange(-4.0, 3.5 + 1e-9, 0.125)
HARYANA_BIASES = np.array([0, 25, 50, 75, 100, 150, 200, 250, 300, 400], float)
CAP_RATIO = sum(p.capacity_mw for p in K.plants()) / 4442.0
BIASES = np.unique(np.concatenate([HARYANA_BIASES, 5.0 * np.round(HARYANA_BIASES * CAP_RATIO / 5.0)]))


def pct(v):
    return "   -  " if np.isnan(v) else f"{100 * v:6.2f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    sel = K.scenarios("train") + K.scenarios("val")
    held = K.scenarios("held")
    say(f"Kazarlis 10-unit benchmark, T = {K.N_HOURS} -> {sel[0].n_vars} qubits; selection {len(sel)} scenarios "
        f"(train + val windows), test {len(held)} held-out scenarios")
    say(f"lambda_D: {len(LAMBDAS)} points, 10^{np.log10(LAMBDAS[0]):.3f} .. 10^{np.log10(LAMBDAS[-1]):.3f} $/MW^2 "
        f"(step 1/8 decade); biases (MW): {BIASES.tolist()}; plateau = {PLATEAU}")
    t0 = time.perf_counter()
    grid = sweep_grid_parallel(sel, LAMBDAS, BIASES, WORKERS)
    sweep_s = time.perf_counter() - t0
    bf = cross_check(sel, grid, 6, np.random.default_rng(0))
    say(f"sweep {sweep_s:.0f} s (enumeration {grid.enum_times.mean():.2f} s/scenario); MILP median "
        f"{1e3 * np.median(grid.milp_times):.0f} ms; cross-check: 6 random cells re-solved by full brute force "
        f"({bf:.1f} s each), all identical")
    say(f"  {'bias':>5} {'min lam 100%':>12} | best fully adequate cell: {'lam':>9} {'gap mean%':>9} "
        f"{'gap worst%':>10} {'=MILP%':>6} {'dynIsing':>9}")
    for b, bias in enumerate(grid.biases):
        full = np.flatnonzero(grid.adequacy_rate[b] == 1.0)
        if full.size == 0:
            say(f"  {bias:5.0f} {'none':>12} | (max adequacy over lambda {100 * grid.adequacy_rate[b].max():.0f}%)")
            continue
        li = min(full, key=lambda i: (grid.gap_worst[b, i], grid.gap_mean[b, i], grid.dyn_worst[b, i]))
        say(f"  {bias:5.0f} {grid.lambdas[full[0]]:12.3g} | {'':>26}{grid.lambdas[li]:9.4g} "
            f"{pct(grid.gap_mean[b, li]):>9} {pct(grid.gap_worst[b, li]):>10} "
            f"{100 * grid.match_rate[b, li]:6.0f} {grid.dyn_worst[b, li]:9.3g}")
    cell = select_operating_point(grid, plateau=PLATEAU)
    if cell is None:
        say("NO QUALIFYING CELL: the benchmark cannot be run at a fully adequate point; stop.")
        (OUT / "calibration.txt").write_text("\n".join(lines) + "\n")
        raise SystemExit(1)
    b, li = cell
    bias, lam = float(grid.biases[b]), float(grid.lambdas[li])
    say(f"\n  lambda sweep at the selected bias {bias:.0f} MW:")
    say(f"  {'lambda':>9} {'adeq%':>6} {'gap mean%':>9} {'gap worst%':>10} {'=MILP%':>6} {'dynIsing':>9} {'degen':>6}")
    for i, l in enumerate(grid.lambdas):
        say(f"  {l:9.4g} {100 * grid.adequacy_rate[b, i]:6.0f} {pct(grid.gap_mean[b, i]):>9} "
            f"{pct(grid.gap_worst[b, i]):>10} {100 * grid.match_rate[b, i]:6.0f} {grid.dyn_worst[b, i]:9.3g} "
            f"{grid.degeneracy[b, i].max():6d}")
    hg = sweep_grid(held, [lam], [bias])
    sel_stats = dict(adequacy=float(grid.adequacy_rate[b, li]), gap_mean=float(grid.gap_mean[b, li]),
                     gap_worst=float(grid.gap_worst[b, li]), match_milp=float(grid.match_rate[b, li]),
                     dyn_worst=float(grid.dyn_worst[b, li]))
    test_stats = dict(adequacy=float(hg.adequacy_rate[0, 0]), gap_mean=float(hg.gap_mean[0, 0]),
                      gap_worst=float(hg.gap_worst[0, 0]), match_milp=float(hg.match_rate[0, 0]),
                      dyn_worst=float(hg.dyn_worst[0, 0]))
    say(f"\nSELECTED (frozen rule, plateau = {PLATEAU}): lambda_D = {lam:.6g} $/MW^2 (= 10^{np.log10(lam):.3f}), "
        f"bias B = {bias:.0f} MW -> selection: adequacy {100 * sel_stats['adequacy']:.0f}%, gap mean "
        f"{100 * sel_stats['gap_mean']:.3f}%, worst {100 * sel_stats['gap_worst']:.3f}%, =MILP "
        f"{100 * sel_stats['match_milp']:.0f}%, dynIsing {sel_stats['dyn_worst']:.3g}")
    say(f"  TEST ({len(held)} held-out scenarios, once): adequacy {100 * test_stats['adequacy']:.0f}%, gap mean "
        f"{100 * test_stats['gap_mean']:.3f}%, worst {100 * test_stats['gap_worst']:.3f}%, =MILP "
        f"{100 * test_stats['match_milp']:.0f}%, dynIsing {test_stats['dyn_worst']:.3g}")
    (OUT / "calibration.txt").write_text("\n".join(lines) + "\n")
    (OUT / "operating_point.json").write_text(json.dumps(dict(
        model="kazarlis10", lambda_demand=lam, demand_bias_mw=bias, lambda_switch=0.0, calibrated_n_hours=K.N_HOURS,
        rule=f"qguc.calibrate.select_operating_point(grid, plateau={PLATEAU})",
        selection_set=dict(windows=sorted(K.TRAIN_WINDOWS + K.VAL_WINDOWS), n=len(sel)),
        test_set=dict(windows=list(K.HELD_WINDOWS), n=len(held)),
        lambda_grid=dict(log10_min=-4.0, log10_max=3.5, step_decades=0.125, n=len(LAMBDAS)),
        bias_grid_mw=BIASES.tolist(), selection=sel_stats, test=test_stats, sweep_s=sweep_s), indent=1))


if __name__ == "__main__":
    main()
