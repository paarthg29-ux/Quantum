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
better than the model predicts. F's P_opt even rises above its noiseless value** at every level. The
noise-type ablation below traces this to depolarising gate error, and finds it small (1.5–2.2σ).

## Detectability threshold s* (`noise_summary.csv`: `s_detect_*`; per scenario in `noise_runs.csv`)

Under global depolarising noise, P_X,noisy − P_E,noisy = s · (P_X − P_E), so the arm ordering never flips.
The question is therefore whether a difference can be *resolved*. s\*_X is the smallest s with
s · |P_X − P_E| ≥ 3 · sqrt(var_X + var_E), using per-shot P_opt and N = 4096 shots per circuit, with
binomial variances evaluated at the noisy probabilities P(s) = s·P + (1 − s)·u. It is computed per scenario,
because the hardware compares arms within a scenario. Median and per-scenario values; "never" means not
resolvable even at s = 1. The sign column says whether X beats E (X>E) or loses to it (X<E).

| arm | L0 median (s19, s15, s10) | L1 median (s19, s15, s10) | L2 median (s19, s15, s10) |
|---|---|---|---|
| C-milp | **0.042** (0.104, 0.042, 0.013; all X>E) | **0.021** (0.015, 0.051, 0.021; X>E) | **0.026** (0.034, 0.026, 0.019; X>E) |
| B | 0.055 (0.262, 0.055, 0.017; X>E) | 0.028 (0.027, 0.071, 0.028; X>E) | 0.040 (0.078, 0.040, 0.025; X>E) |
| C-oracle | 0.098 (0.098 X<E, 0.530, 0.017) | 0.201 (0.201, 0.318, 0.016; X>E) | 0.122 (0.122, 0.157, 0.058; X>E) |
| D-dem | 0.112 (0.049 X<E, 0.112, 0.271) | 0.089 (0.158 X<E, 0.089, 0.081) | 0.064 (never X<E, 0.061, 0.064) |
| D | 0.171 (0.046 X<E, 0.171, never X<E) | 0.135 (0.135 X<E, 0.125, 0.169) | 0.141 (never X<E, 0.099, 0.141) |
| F | 0.162 (all X<E) | never (0.070 X<E, never, never) | never (0.169 X<E, never, never) |
| A | 0.205 (0.062 X<E, never, 0.205 X<E) | never | never |

The device's s (FakeKingston median errors) is 0.75 / 0.68 / 0.48. Every learned arm's difference from E is
resolvable at s ≈ 0.02–0.2, far below the device's s, at every level. D and D-dem are resolvable, but their
sign against E changes between scenarios. A and F cannot be separated from E at L1/L2. With the dose-span
plan scenarios and live calibration, the same threshold is pre-registered per circuit in
`preregistration.json` (`predictions.detectability_vs_E`).

### Superseded: break-even against arm E's noiseless value

*Superseded because comparing a noisy arm with E's **noiseless** value mixes two devices. With both arms on
the same device the global model never flips the order, so the meaningful threshold is detectability (above).*
The old definition was the s at which arm X's noisy best-of-1024 equals arm E's noiseless best-of-1024,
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

## Noise-type ablation: is noise an implicit ε for F? (`ablation.csv`, `scripts/h2b_noise_ablation.py`)

Aer runs on L0 and L1, arms F, D, C-milp and A, the three representative scenarios, 3 seeds, 8192 shots.
Noise models from `NoiseModel.from_backend(FakeKingston)`: (i) readout only, (ii) gate only
(depolarising + thermal relaxation), (iii) both. Gate noise is also split into depolarising only and
thermal only. Per-shot P_opt, mean over scenarios, with the ratio to the noiseless value:

| | ideal | readout | gate | both | depol only | thermal only |
|---|---|---|---|---|---|---|
| L0 F | 0.00275 | 1.02 | 1.16 | 1.18 | **1.13** | 0.97 |
| L0 D | 0.0214 | 0.96 | 0.99 | 0.95 | 1.01 | 0.99 |
| L0 C-milp | 0.197 | 0.93 | 0.81 | 0.75 | 0.81 | 0.95 |
| L0 A | 0.0132 | 0.89 | 0.91 | 0.82 | 0.90 | 0.97 |
| L1 F | 0.00233 | 0.92 | 1.14 | 1.08 | **1.09** | 0.99 |
| L1 D | 0.0178 | 1.02 | 0.87 | 0.89 | 0.87 | 0.92 |
| L1 C-milp | 0.149 | 0.90 | 0.76 | 0.69 | 0.75 | 0.88 |
| L1 A | 0.0064 | 0.90 | 0.82 | 0.78 | 0.81 | 0.83 |

Significance of F's change (noisy − ideal, 9 scenario × seed pairs): depolarising +0.00037 (z = +2.2) at L0
and +0.00021 (z = +1.5) at L1. Readout gives z = +0.3 / −1.1; thermal gives −1.2 / −0.4. 2 of F's 3 wrong
pins are "pinned 1 where the ground state is 0", the direction T1 relaxation and the slightly larger
P(0|1) readout error would push, yet neither channel helps. A noiseless ε sweep raises F's P_opt strongly
(L0: ε 0.10 → 0.15 → 0.20 gives 0.0028 → 0.0051 → 0.0075).

**Conclusion.** The hypothesis is weakly supported, not established. F's gain comes from *symmetric
depolarising gate error*, not from readout error or the |0⟩-biased relaxation channel. That is consistent
with noise acting like a small extra ε (raising ε noiselessly moves F the same way, far more strongly). But
the effect is about +10–15% and only 1.5–2.2σ per level (≈ 2.6σ pooled), and it does not extend to D:
with 1 wrong pin, D loses significantly under gate noise at L1 (z = −6.5). What is robust is weaker: arms
with wrong pins lose *less* to noise than arms without (C-milp loses 19–31%), because their noiseless P_opt
is already close to the uniform floor that noise mixes toward.

## Hardware run plan (`scripts/h_plan.py`; census in `plan_census.json`)

* **Levels** L0 (10q) and L1 (12q). **Arms** A, B, C-milp, C-oracle, D, E, F. **p = 1**, ε = 0.1,
  4096 shots per circuit. Angles from the production optimiser, best of seeds 0–2 (`angles_plan.jsonl`).
* **Scenarios** span the dose-response. The pool is 100 scenarios of seed 9001. Wrong pins of D (the
  paper's dose) and F are counted for each. Categories: tied = D 0; mid = D and F both in 1–2;
  high = D ≥ 3 and F ≥ 3. In each category, the lowest-index scenario that is in the same category at
  both levels, with C-milp at 0 wrong pins and a unique ground state, is chosen:

  | category | scenario | wrong pins D / F / C-milp (L0 and L1) | ideal per-shot P_opt at L0: C-milp, D |
  |---|---|---|---|
  | tied | **#7** | 0 / 2 / 0 | 0.417, 0.387 |
  | mid | **#9** | 1 / 2 / 0 | 0.013, 0.019 |
  | high | **#24** | 3 / 3 / 0 | 0.014, 0.0002 |

* **Frozen layout per level** (`frozen_layout_ibm_kingston.json`, `scripts/h3b_frozen_layout.py`). The
  layout is the best-of-seeds transpile of C-milp (opt level 1–3 × seeds 0–9, live target), whose
  physical qubits are then frozen. Every circuit is transpiled with that `initial_layout`. On ibm_kingston:

  | level | initial_layout (virtual 0..n−1 → physical) | CZ per arm (all 3 scenarios) |
  |---|---|---|
  | L0 | 109, 110, 118, 108, 128, 106, 105, 107, 97, 129 | A, B, C-milp, C-oracle, D, E, F: **106** each |
  | L1 | 87, 97, 108, 107, 109, 110, 88, 91, 89, 90, 98, 111 | A **141**; all others **143** |

  **The table above is from the 10:20 UTC calibration (step 3).** Kingston recalibrated at 17:28 UTC, and
  the pre-registration froze a new layout from that calibration. **The layout that will run is the one in
  `preregistration.json`:** L0 = 71, 58, 70, 72, 68, 79, 93, 73, 74, 69 (109 CZ for every arm);
  L1 = 48, 49, 51, 50, 58, 71, 47, 68, 57, 67, 69, 70 (A 141 CZ, all others 143).

  The measured physical qubits are identical for all 21 circuits of a level, so readout calibration is one
  tensored all-|0⟩ / all-|1⟩ pair per level. Note that pinning the layout costs 1 CZ at L0 against the free
  transpile (106 vs 105), because a fixed layout changes the pass sequence.

## QPU budget (`qpu_budget.csv`, `scripts/h3_qpu_budget.py`)

42 main circuits plus 4 calibration circuits (2 per level) at 4096 shots, in 2 jobs (one SamplerV2 job
per level, job mode).

* **Conservative (1 ms per shot flat, about 4× nominal, + 10 s per job): 208 s = 3.5 min.** This is
  under the 8-minute budget and under h5's 300 s submission limit. No cut needed.
* Nominal on kingston's frozen layout (250 µs rep_delay + scheduled circuit + measure, + 10 s per job):
  69 s.

## Pre-registration and submission

`scripts/h4_preregister.py` reads LIVE calibration for ibm_kingston, ibm_fez and ibm_marrakesh, freezes a
layout on each, and computes s from the **frozen-layout** CZ edges and measured qubits (median live CZ and
readout error over those, not device-wide). It picks the backend with the highest geometric-mean s and
writes `preregistration.json`, committed on its own. That file holds everything the submission uses
(backend, layouts, opt level and seed, angles, c, expected CZ counts and measured qubits) and every
prediction (per-shot P_opt ideal and depolarising, best-of-1024, ratio, arm ranking, detectability against
E, band-share R²).

* `scripts/h5_submit.py` rebuilds the ISA circuits from the pre-registration only. It **refuses** if any
  circuit's CZ count or measured qubits differ, if the pre-registration is uncommitted, if the
  conservative QPU time is over 300 s, or if `--confirm` is missing. Without `--confirm` it is a dry run.
  It submits one SamplerV2 job per level (no session, no twirling, DD only with `--dd`) and appends each
  job id to `jobs.jsonl` immediately.
* `scripts/h6_retrieve.py` fetches results and stores raw counts once in `raw/<job_id>.json` (never
  overwritten). It applies tensored readout mitigation, then computes per-shot P_opt, best-of-1024 and
  ratio (raw and mitigated), the arm ranking with Kendall τ / Spearman against the pre-registered
  ranking, and band-share R² against the pre-registered value. It is safe to re-run.
* Tested offline end to end. h5's builder ran against live kingston and passed every check, the circuits
  ran on Aer with FakeKingston noise in place of the QPU, and h6 analysed them: the predicted ranking was
  reproduced with Kendall τ = 0.90 at both levels. The mitigation inverse is exact on synthetic data
  (error 4 × 10⁻¹⁷).

## Files

| file | contents |
|---|---|
| `angles.jsonl` | optimised p = 1 angles, regularised c, ideal metrics and band features for the 3 representative scenarios (h0) |
| `angles_plan.jsonl`, `plan_census.json`, `plan_log.txt` | the run plan's dose-span scenarios: angles, wrong-pin census of 100 scenarios |
| `transpile.csv`, `transpile_all.csv`, `rzz_split.csv` | h1: FakeKingston best transpile per (level, arm), every trial, RZZ split |
| `aer_runs.jsonl` | h2: raw Aer counts (168 runs), resumable |
| `noise_runs.csv`, `noise_summary.csv`, `bandshare_noise.csv`, `h2_analysis.txt` | h2 analysis (ignore the tail of `h2_log.txt`, written by an earlier draft) |
| `ablation_runs.jsonl`, `ablation.csv`, `ablation_eps_sweep.csv`, `h2b_log.txt` | h2b noise-type ablation |
| `frozen_layout_ibm_kingston.json/.csv`, `h3b_log.txt` | h3b frozen layouts on live ibm_kingston |
| `qpu_budget.csv`, `h3_log.txt` | h3 budget for the run plan |
| `preregistration.json` | h4, committed on its own before any submission |
| `jobs.jsonl`, `raw/`, `hw_results.csv`, `hw_comparison.json` | written by h5 / h6 once jobs run |
| `gnn_train_L0.txt`, `gnn_train_L1.txt` | training logs of the L0/L1 GNN models (`models/gnn_{milp,oracle}_L{0,1}.pt`) |

Not modelled: crosstalk, leakage, drift between calibration and run, and per-qubit (rather than median)
errors on the chosen layout. Aer's `from_backend` model includes per-gate depolarising and thermal
relaxation, and readout error.
