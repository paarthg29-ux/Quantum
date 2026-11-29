# Hardware-validation study: preparation (simulation and transpilation only, no QPU calls)

Backend: **FakeKingston** (`qiskit_ibm_runtime` 0.52.1 fake provider; Heron r2, 156 qubits, native 2q gate CZ).
It matches `ibm_kingston`; FakeFez and FakeMarrakesh are also installed. Qiskit 2.6.2, Aer 0.18.4.
p = 1, ε = 0.1, frozen operating point. Three representative scenarios per level: benchmark seed 9001,
peak-load ranks 3 / 15 / 27 of 30 (≈ 10th / 50th / 90th percentile).

## Bug barrier: passed

`tests/test_hardware_build.py` builds the Qiskit circuit of `qguc/hardware/build.py` and compares its
`Statevector` probabilities with `qguc.fastsim`. It covers L0 and L1, arms A, C-milp, D, F (required) plus
B, C-oracle, D-dem and E, at the stored optimised angles, over 3 scenarios: 48 cases. The worst
max |ΔP| is **1.4 × 10⁻¹⁵**, against the 1 × 10⁻¹⁰ requirement. All 55 tests pass, including the bit-order
decoding (`decode_counts`), sampled-counts and coupling-split tests.

## Is the circuit runnable? (`transpile.csv`)

Best of optimization_level 1–3 × 5 transpiler seeds. The CZ count is identical for every arm at a given
level, because arms differ only in single-qubit gates. Total depth varies by about 10 across arms.

| level | n | RZZ (logical) | CZ, all-to-all | CZ on Heron | routing-added CZ | CZ depth | total depth | duration |
|---|---|---|---|---|---|---|---|---|
| L0 | 10 | 25 | 50 | 106 | +56 | 53 | 155–170 | ≈ 8 µs |
| L1 | 12 | 36 | 72 | 144–146 | +72–74 | 46 | 135–138 | ≈ 7 µs |
| L2 | 16 | 64 | 128 | 321 | +193 | 96 | 263–275 | ≈ 12 µs |

RZZ split (`rzz_split.csv`): L0 = 20 demand (within hour) + 5 start-up (across hours); L1 = 30 + 6;
L2 = 56 + 8. The within-hour demand penalty is a complete graph on the blocks, which heavy-hex cannot
embed. That is why routing more than doubles the 2q count (2.1× at L0, 2.5× at L2). Start-up couplings
are only N edges.

**Verdict.** At the median CZ error (1.8 × 10⁻³), the global fidelity is s = 0.75 at L0, 0.68 at L1 and
0.48 at L2. L0 and L1 are runnable with a clearly surviving signal. L2 keeps about half its signal under
this model, and the Aer simulation agrees (s from P_opt = 0.52).

## Noise prediction (`noise_summary.csv`, per-scenario `noise_runs.csv`)

(a) Global depolarising model: s = (1 − e₂)^N_CZ · (1 − e_ro)^n, with median e₂ = 1.83 × 10⁻³ and
e_ro = 9.52 × 10⁻³. (b) Aer `from_backend`, 8192 shots: seeds 0–2 at L0/L1 (exact density matrix);
**one seed at L2**, because 16-qubit trajectory simulation takes about 2 min per run. P_opt = probability
that a sample is an exact ground state. Values are means over the 3 scenarios.

| level | arm | P_opt K=1 ideal / model / Aer | best-of-1024 ideal / model / Aer | ratio ideal / model / Aer |
|---|---|---|---|---|
| L0 | A | 0.0132 / 0.0102 / 0.0108 | 0.986 / 0.974 / 0.985 | 0.944 / 0.898 / 0.932 |
| L0 | C-milp | 0.197 / 0.148 / 0.147 | 1.000 / 1.000 / 1.000 | 0.979 / 0.924 / 0.963 |
| L0 | D | 0.0214 / 0.0163 / 0.0204 | 1.000 / 1.000 / 1.000 | 0.981 / 0.925 / 0.967 |
| L0 | E | 0.0447 / 0.0337 / 0.0343 | 0.995 / 0.988 / 0.992 | 0.952 / 0.904 / 0.940 |
| L0 | F | 0.0028 / 0.0023 / 0.0032 | 0.710 / 0.721 / 0.832 | 0.974 / 0.920 / 0.963 |
| L1 | A | 0.0064 / 0.0045 / 0.0050 | 0.825 / 0.761 / 0.787 | 0.952 / 0.896 / 0.940 |
| L1 | C-milp | 0.149 / 0.102 / 0.103 | 1.000 / 1.000 / 1.000 | 0.981 / 0.916 / 0.968 |
| L1 | D | 0.0178 / 0.0122 / 0.0157 | 1.000 / 1.000 / 1.000 | 0.985 / 0.918 / 0.971 |
| L1 | E | 0.0166 / 0.0114 / 0.0120 | 0.531 / 0.520 / 0.528 | 0.952 / 0.896 / 0.941 |
| L1 | F | 0.0023 / 0.0017 / 0.0025 | 0.683 / 0.624 / 0.732 | 0.980 / 0.915 / 0.969 |
| L2 | A | 0.0071 / 0.0034 / 0.0038 | 0.549 / 0.457 / 0.509 | 0.974 / 0.887 / 0.960 |
| L2 | C-milp | 0.110 / 0.053 / 0.050 | 1.000 / 1.000 / 1.000 | 0.989 / 0.894 / 0.974 |
| L2 | D | 0.0184 / 0.0088 / 0.0107 | 1.000 / 1.000 / 1.000 | 0.990 / 0.894 / 0.975 |
| L2 | E | 0.0089 / 0.0043 / 0.0047 | 0.352 / 0.348 / 0.333 | 0.974 / 0.887 / 0.959 |
| L2 | F | 0.0026 / 0.0013 / 0.0019 | 0.728 / 0.553 / 0.714 | 0.988 / 0.893 / 0.976 |

All eight arms (B, C-oracle and D-dem too) are in the CSVs.

**(c) Does the simple model predict Aer?** For P_opt, yes, to within about 10%. Across all 72 points:
mean |model − Aer| = 0.0021 absolute, median relative error −9.9%. The s implied by Aer's P_opt is 0.79 /
0.77 / 0.52, against model values of 0.75 / 0.68 / 0.48. For the **approximation ratio, no**: the model
under-predicts it by 0.056 on average. Aer's ratios imply s ≈ 0.91–0.93. Hardware-like noise (readout
flips, relaxation) moves probability to *nearby* low-energy states, not to the uniform distribution, so the
ratio barely degrades even when P_opt does. The model's residuals also depend on the arm. Arms with no
wrongly pinned bits (A, B, C-*, E) follow the model. **F (2–3 wrong pins) and D / D-dem (1 wrong pin) do
better than the model predicts. F's P_opt even rises above its noiseless value** at every level: local
noise partly un-pins a wrongly frozen bit.

## Break-even s* (`noise_summary.csv`, columns `s_star`, `s_star_note`)

Under a common global s, every arm's distribution is mixed with the *same* uniform one. So
P_X(s) − P_E(s) = s · (P1_X − P1_E) never changes sign, and the same-s break-even is **s\* = 0**: this
model never makes a warm start fall below arm E. The operational break-even reported instead is the s at
which arm X's noisy best-of-1024 equals **arm E's noiseless** best-of-1024:
s\* = (P1_E − u) / (P1_X − u), with u = g / 2ⁿ.

| arm | L0 s* | L1 s* | L2 s* |
|---|---|---|---|
| C-milp | 0.22 | 0.11 | 0.081 |
| B | 0.28 | 0.15 | 0.12 |
| C-oracle | 0.44 | 0.19 | 0.22 |
| D-dem | — | 0.61 | 0.28 |
| D | — | 0.93 | 0.48 |
| A, F | — | — | — |

The device has s = 0.75 / 0.68 / 0.48 (L0 / L1 / L2). The learned arms clear the bar with a wide margin
at every level. D does not clear it at L1 or L2 (s\* = 0.93 > 0.68; 0.48 > 0.477, marginally). "—" means
the arm does not beat E even noiselessly. A and F never do. D and D-dem fall behind E at L0 because E
scored an unusually high P_opt on one scenario (s10: 0.108). With 3 scenarios and best-of-3 seeds (for E,
also 3 different random c vectors), E is a noisy reference.

## Band share under noise (`bandshare_noise.csv`)

Logistic least-squares fit of P_opt on log10(overlap0 / m₅) across arms, levels and scenarios (72 points;
L2 Aer from one seed):

| | R² ideal | R² Aer-noisy | R² depolarising model |
|---|---|---|---|
| best-of-1024 | 0.886 | 0.891 | 0.911 |
| best-of-1 | 0.948 | 0.963 | 0.965 |

The band-share relation survives noise. With a global s this is expected, since noise rescales P but does
not reorder it. Aer, with local noise, keeps the relation as well. Caution: 72% of points have ideal
best-of-1024 > 0.999 (saturated), so the K = 1024 R² is driven mostly by A, E and F. K = 1 is the more
informative fit.

## QPU budget (`qpu_budget.csv`, `scripts/h3_qpu_budget.py`)

Plan: L0 and L1 × A, C-milp, D, F × 3 scenarios = 24 circuits at 4096 shots, plus 8 readout-calibration
circuits (all-|0⟩ and all-|1⟩ for each of the 4 distinct physical layouts). Submitted as one Sampler job
per level.

* Nominal (rep_delay 250 µs + circuit ≈ 8 µs + measure, 10 s per job): **54 s**.
* **Conservative (1 ms per shot, 10 s per job): 151 s = 2.5 min, which fits under 8 min** with 329 s of
  headroom. No cut needed.
* Sensitivity, one job per circuit (34 jobs): 451 s = 7.5 min, still under budget.
* Fixing one `initial_layout` per level would cut calibration to 4 circuits.

If the budget were exceeded, the script cuts scenarios first (3 → 2 → 1), then shots.

## Files

| file | contents |
|---|---|
| `angles.jsonl` | optimised p = 1 angles, regularised c, ideal metrics and band features per (level, arm, scenario). Regenerated by `scripts/h0_optimise_angles.py`: no L0/L1 angles had been stored before. |
| `transpile.csv`, `transpile_all.csv`, `rzz_split.csv` | h1: best transpile per (level, arm), every trial, RZZ split |
| `aer_runs.jsonl` | h2: raw Aer counts (168 runs), resumable |
| `noise_runs.csv`, `noise_summary.csv`, `bandshare_noise.csv` | h2 analysis; the printed version is `h2_analysis.txt` (the tail of `h2_log.txt` was written by an earlier draft of the analysis, so ignore it) |
| `qpu_budget.csv` | h3 |
| `gnn_train_L0.txt`, `gnn_train_L1.txt` | training logs of the new L0/L1 GNN models (`models/gnn_{milp,oracle}_L{0,1}.pt`), needed for arms B / C-* at those levels |

Not modelled: crosstalk, leakage, drift between calibration and run, and per-qubit (rather than median)
errors on the chosen layout. Aer's `from_backend` model includes per-gate depolarising and thermal
relaxation, and readout error.
