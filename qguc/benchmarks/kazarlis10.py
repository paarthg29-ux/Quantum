"""The standard 10-unit, 24-hour unit-commitment benchmark.

Original source
---------------
S. A. Kazarlis, A. G. Bakirtzis and V. Petridis, "A genetic algorithm
solution to the unit commitment problem", IEEE Trans. Power Systems 11(1),
83-92, 1996 (unit data and load profile in its Tables). The original paper
is behind the IEEE paywall and could NOT be read for this project; every
value below is therefore taken from published / public reproductions and
cross-checked between them.

Reproductions used for the cross-check
--------------------------------------
[R1] P. de Mars, "Reinforcement Learning and Tree Search Methods for the Unit
     Commitment Problem", PhD thesis, UCL, 2022, arXiv:2212.06001, Table 4.1
     ("Generator specifications for the 10 generator problem, from [Kazarlis
     et al.]"). Gives Pmin, Pmax, a, b, c, min up/down, initial status and the
     hot-start cost. Times are in 30-minute settlement periods there (min
     up/down and initial status are exactly twice the hourly values below).
     No cold-start cost / hours and no Kazarlis load profile (the thesis uses
     other demand data).
[R2] K. Alqunun, "A mixed integer programming based approach for unit
     commitment problem", Int. J. Advanced and Applied Sciences 5(9), 18-22,
     2018, Table 1 (unit data, all fields) and Table 2 (24-h load).
[R3] Public data files: github.com/pwdemars/UC_GA data/kazarlis_units.csv and
     data/kazarlis_demand.txt (code accompanying R1, same author, so not
     independent of R1), and github.com/grubdragon/MILP-UC Data/u10_units.csv
     and Data/u10_demand.csv (independent). (Both files label the constant
     and quadratic coefficients the other way round; the VALUES agree.)

Field-by-field agreement
------------------------
Pmax, Pmin, b, c, min up/down, initial status, hot-start cost: R1 = R2 = R3.
Cold-start cost and cold-start hours: R2 = R3 (absent from R1).
24-hour load: R2 = R3 (absent from R1).
Constant cost a: R1 = R3 for all ten units. R2 DISAGREES for two units:
    unit 2:  a = 917 in R2,  970 in R1 and both R3 files
    unit 10: a = 770 in R2,  670 in R1 and both R3 files
  We use 970 and 670 (three copies, one of them independent of R1, against
  one); the R2 values are reported as a discrepancy, not resolved against
  the original, which we could not read. Under the block mapping below the
  choice moves unit 2's full-load cost by 0.6% and unit 10's by 4.5%; it does
  not change the cost-per-MW order of units 1 and 2.
Initial-status convention: +h = on for h hours, -h = off for h hours.

Mapping to the fixed-block model (a DOCUMENTED ASSUMPTION, as for Haryana)
-------------------------------------------------------------------------
A committed unit runs at full output: block output = Pmax and
    hourly_cost = a + b * Pmax + c * Pmax^2,
entered through Plant(a = a + c * Pmax^2, b = b) so Plant.hourly_cost =
a + b*Pmax + c*Pmax^2 exactly. Start-up cost = HOT-start cost. Pmin, the
cold-start cost and hours, and min up/down times are not used (the fixed-
block QUBO has no economic dispatch and does not enforce min up/down; see
the paper's limitations). Hour -1 commitment = the benchmark's initial
status (units 1 and 2 on), the same for every window. Costs are in $ (the
Haryana fleet is in INR); the QUBO is unit-agnostic, but the calibration
grid must be scaled (scripts/b0_calibrate.py).

Scenarios
---------
T = 2 hours, 10 units -> 20 variables (qubits). Window w (w = 0..22) is
hours (w, w+1) of the 24-hour profile (0-based). Each window gets two demand
jitters j in {0, 1}: D_t <- D_t * (1 + u_t), u_t ~ U(-0.02, +0.02) i.i.d.,
rng = default_rng([JITTER_SEED, w, j]). Scenario index k = 2 w + j
(46 scenarios). Split BY WINDOW (no window in two sets):
    held-out  odd windows 1, 3, ..., 21                (11 windows, 22 scenarios)
    val       windows 6, 14, 20                         (3 windows,   6 scenarios)
    train     windows 0, 2, 4, 8, 10, 12, 16, 18, 22    (9 windows,  18 scenarios)
Adjacent windows share one hour of the profile (window w and w+1 both contain
hour w+1), so every held-out hour also occurs, with an independent jitter and
in a different pair, in a train or val window: the held-out set tests new
(hour, hour) pairs, not new load levels. Train covers 700-1500 MW (the
profile's full range), so no held-out window lies outside it.

GNN graph: the benchmark has no network data, so no topology is assumed:
every unit is its own bus with no lines (A = 0, A_hat = I) and the GCN acts
as a shared per-node network conditioned on the system-wide load features.
:func:`register_gnn_graph` adds the ten stations to qguc.gnn.GENERATOR_BUS at
run time (buses 101-110, which no IEEE 14-bus line touches); no module file
is changed.
"""

from __future__ import annotations

import numpy as np

from ..instance import Plant, UCInstance

#                   Pmax  Pmin     a       b        c    MU  MD  hot   cold  cold_h init
UNITS = (
    ("U1",  455, 150, 1000.0, 16.19, 0.00048, 8, 8, 4500, 9000, 5, +8),
    ("U2",  455, 150,  970.0, 17.26, 0.00031, 8, 8, 5000, 10000, 5, +8),
    ("U3",  130,  20,  700.0, 16.60, 0.00200, 5, 5, 550, 1100, 4, -5),
    ("U4",  130,  20,  680.0, 16.50, 0.00211, 5, 5, 560, 1120, 4, -5),
    ("U5",  162,  25,  450.0, 19.70, 0.00398, 6, 6, 900, 1800, 4, -6),
    ("U6",   80,  20,  370.0, 22.26, 0.00712, 3, 3, 170, 340, 2, -3),
    ("U7",   85,  25,  480.0, 27.74, 0.00079, 3, 3, 260, 520, 2, -3),
    ("U8",   55,  10,  660.0, 25.92, 0.00413, 1, 1, 30, 60, 0, -1),
    ("U9",   55,  10,  665.0, 27.27, 0.00222, 1, 1, 30, 60, 0, -1),
    ("U10",  55,  10,  670.0, 27.79, 0.00173, 1, 1, 30, 60, 0, -1),
)
FIELDS = ("name", "pmax", "pmin", "a", "b", "c", "min_up", "min_down", "hot_start", "cold_start",
          "cold_start_hours", "initial_status")

LOAD_24H = (700, 750, 850, 950, 1000, 1100, 1150, 1200, 1300, 1400, 1450, 1500,
            1400, 1300, 1200, 1050, 1000, 1100, 1200, 1400, 1300, 1100, 900, 800)

DISCREPANCIES = (
    dict(unit="U2", field="a", used=970.0, R1=970.0, R2=917.0, R3=970.0),
    dict(unit="U10", field="a", used=670.0, R1=670.0, R2=770.0, R3=670.0),
)

N_HOURS = 2
JITTER = 0.02
JITTER_SEED = 1996
N_JITTERS = 2
WINDOWS = tuple(range(len(LOAD_24H) - N_HOURS + 1))  # 0..22
HELD_WINDOWS = tuple(range(1, 22, 2))
VAL_WINDOWS = (6, 14, 20)
TRAIN_WINDOWS = tuple(w for w in WINDOWS if w not in HELD_WINDOWS and w not in VAL_WINDOWS)
GNN_BUS = {f"KAZ-{u[0]}": 101 + i for i, u in enumerate(UNITS)}


def unit_table() -> list[dict]:
    return [dict(zip(FIELDS, u)) for u in UNITS]


def plants() -> tuple[Plant, ...]:
    """The ten units as fixed blocks (output Pmax; hourly cost a + b Pmax + c Pmax^2; start-up = hot start)."""
    return tuple(Plant(name, f"KAZ-{name}", float(pmax), a + c * pmax ** 2, b, float(hot), "thermal")
                 for name, pmax, _pmin, a, b, c, _mu, _md, hot, _cold, _ch, _init in UNITS)


def initial_on() -> np.ndarray:
    return np.array([1 if u[11] > 0 else 0 for u in UNITS], int)


def split_of(window: int) -> str:
    return "held" if window in HELD_WINDOWS else "val" if window in VAL_WINDOWS else "train"


def make_window(window: int, jitter: int | None, demand_bias_mw: float = 0.0) -> UCInstance:
    """Window ``window`` (hours w, w+1); ``jitter`` None = the unjittered profile."""
    D = np.array(LOAD_24H[window: window + N_HOURS], float)
    if jitter is not None:
        D = D * (1.0 + np.random.default_rng([JITTER_SEED, window, jitter]).uniform(-JITTER, JITTER, N_HOURS))
    k = 2 * window + (jitter or 0)
    return UCInstance(plants=plants(), demand_mw=D, initial_on=initial_on(),
                      label=f"kaz10_w{window:02d}_j{jitter}", demand_bias_mw=demand_bias_mw,
                      meta=dict(scenario=k, set_seed=JITTER_SEED, window=window, jitter=jitter,
                                split=split_of(window), peak_mw=float(D.max()), generator="kazarlis10"))


def scenarios(split: str | None = None, demand_bias_mw: float = 0.0) -> list[UCInstance]:
    """All 46 scenarios in index order (k = 2 w + j), or those of one split."""
    out = [make_window(w, j, demand_bias_mw) for w in WINDOWS for j in range(N_JITTERS)]
    return out if split is None else [i for i in out if i.meta["split"] == split]


def register_gnn_graph() -> None:
    """Give each unit its own bus (no lines) in qguc.gnn's station map, at run time only."""
    from .. import gnn

    gnn.GENERATOR_BUS.update(GNN_BUS)
