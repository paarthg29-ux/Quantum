"""Noise-type ablation: where does arm F's P_opt gain under noise come from?

Hypothesis ("noise acts as implicit eps"): gate noise un-pins F's wrongly
frozen qubits, so P_opt rises above the noiseless value.

Aer on the h2 circuits (FakeKingston, h1's transpile settings, the three
representative scenarios h_common.scenarios), L0 and L1, arms F, D, C-milp,
A, 8192 shots, seeds 0-2, noise models from NoiseModel.from_backend with
  readout   readout error only
  gate      gate error only = depolarising gate error + thermal relaxation
  both      everything (= h2's Aer runs)
and, to split "gate" further,
  depol     depolarising gate error only
  thermal   thermal relaxation only (T1/T2 during gates; biased toward |0>)
Plus two diagnostics: the DIRECTION of F's wrong pins (pinned 1 where the
ground state has 0, or the reverse) against the backend's readout
asymmetry and T1's bias toward |0>, and an ideal (noiseless) eps sweep for
F: if noise acted like a larger eps, raising eps should raise F's P_opt too.

    python scripts/h2b_noise_ablation.py  -> results/hardware/ablation_runs.jsonl, ablation.csv
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402

ARMS, LEVELS, SEEDS, SHOTS = ("F", "D", "C-milp", "A"), (0, 1), (0, 1, 2), 8192
VARIANTS = {
    "readout": dict(gate_error=False, readout_error=True, thermal_relaxation=False),
    "gate": dict(gate_error=True, readout_error=False, thermal_relaxation=True),
    "both": dict(gate_error=True, readout_error=True, thermal_relaxation=True),
    "depol": dict(gate_error=True, readout_error=False, thermal_relaxation=False),
    "thermal": dict(gate_error=False, readout_error=False, thermal_relaxation=True),
}
RUNS = H.OUT / "ablation_runs.jsonl"
EPS_SWEEP = (0.1, 0.15, 0.2, 0.25, 0.3)


def run(backend):
    import csv

    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel

    from qguc.hardware.build import to_qiskit

    with (H.OUT / "transpile.csv").open() as f:
        best = {(int(r["level"][1:]), r["arm"]): r for r in csv.DictReader(f)}
    done = set()
    if RUNS.exists():
        done = {(r["variant"], r["level"], r["arm"], r["scenario"], r["seed"])
                for r in map(json.loads, RUNS.read_text().splitlines())}
    sims = {v: AerSimulator(noise_model=NoiseModel.from_backend(backend, **kw)) for v, kw in VARIANTS.items()}
    angles = H.load_angles()
    for level in LEVELS:
        for scen in H.scenarios(level):
            pb = H.problem(level, scen)
            for arm in ARMS:
                st, rec = best[(level, arm)], angles[(level, arm, scen)]
                tq = generate_preset_pass_manager(optimization_level=int(st["best_opt_level"]), backend=backend,
                                                  seed_transpiler=int(st["best_seed"])).run(
                    to_qiskit(pb, arm, rec["gammas"], rec["betas"], c=rec["c"]))
                for v, sim in sims.items():
                    for seed in SEEDS:
                        if (v, level, arm, scen, seed) in done:
                            continue
                        t0 = time.perf_counter()
                        counts = sim.run(tq, shots=SHOTS, seed_simulator=seed).result().get_counts()
                        with RUNS.open("a") as f:
                            f.write(json.dumps(dict(variant=v, level=level, arm=arm, scenario=scen, seed=seed,
                                                    counts=counts, wall_s=time.perf_counter() - t0)) + "\n")
                print(f"  L{level} s{scen:02d} {arm:>7}: done", flush=True)


def wrong_pin_direction(pb, c_raw, tau=0.1):
    from qguc.exact import index_to_bits

    G = index_to_bits(pb.ev.ground, pb.n).astype(int)
    c = np.asarray(c_raw, float)
    pinned = (c <= tau) | (c >= 1 - tau)
    g = min(G, key=lambda g: int((pinned & (np.round(c) != g)).sum()))
    wrong = pinned & (np.round(c) != g)
    return int((wrong & (np.round(c) == 1)).sum()), int((wrong & (np.round(c) == 0)).sum())


def analyse(backend):
    from qguc.arms import ARMS as SPEC
    from qguc.arms import run_arm
    from qguc.hardware.build import counts_to_probs

    runs = {}
    for r in map(json.loads, RUNS.read_text().splitlines()):
        runs.setdefault((r["variant"], r["level"], r["arm"], r["scenario"]), []).append(r)
    angles, rows = H.load_angles(), []
    for level in LEVELS:
        for arm in ARMS:
            row = dict(level=f"L{level}", arm=arm)
            ideal = [angles[(level, arm, s)]["p_opt_K1"] for s in H.scenarios(level)]
            row["ideal"] = float(np.mean(ideal))
            for v in VARIANTS:
                per_scen = []
                for s in H.scenarios(level):
                    pb = H.problem(level, s)
                    per_scen.append(np.mean([counts_to_probs(r["counts"], pb.n)[pb.ev.ground].sum()
                                             for r in runs[(v, level, arm, s)]]))
                row[v] = float(np.mean(per_scen))
                row[f"{v}_over_ideal"] = row[v] / row["ideal"]
            rows.append(row)
    H.write_csv(H.OUT / "ablation.csv", rows)
    print("\nper-shot P_opt, mean over 3 scenarios (ratio to ideal in brackets):")
    print(f"  {'':3} {'arm':>7} {'ideal':>8} " + " ".join(f"{v:>17}" for v in VARIANTS))
    for r in rows:
        print(f"  {r['level']:3} {r['arm']:>7} {r['ideal']:8.5f} "
              + " ".join(f"{r[v]:8.5f} ({r[v + '_over_ideal']:.2f})" for v in VARIANTS))

    print("\nwrong-pin direction (pinned 1 where ground is 0 | pinned 0 where ground is 1):")
    for level in LEVELS:
        for s in H.scenarios(level):
            pb = H.problem(level, s)
            for arm in ("F", "D"):
                c_raw = SPEC[arm].c_source(pb, 0, H.EPS).c
                print(f"  L{level} s{s:02d} {arm}: {wrong_pin_direction(pb, c_raw)}")
    t = backend.target
    p10 = [float(backend.properties().qubit_property(q).get("prob_meas1_prep0", (np.nan,))[0])
           for q in range(backend.num_qubits)]
    p01 = [float(backend.properties().qubit_property(q).get("prob_meas0_prep1", (np.nan,))[0])
           for q in range(backend.num_qubits)]
    print(f"  readout asymmetry ({backend.name}): median P(1|0) {np.nanmedian(p10):.4f}, "
          f"median P(0|1) {np.nanmedian(p01):.4f}; T1 relaxation drives |1> -> |0>")
    _ = t

    print("\nideal (noiseless) eps sweep for F, per-shot P_opt (best of seeds 0-2), mean over 3 scenarios:")
    sweep = []
    for level in LEVELS:
        vals = []
        for eps in EPS_SWEEP:
            ps = []
            for s in H.scenarios(level):
                pb = H.problem(level, s)
                ps.append(max((run_arm("F", pb, H.P, seed, eps=eps) for seed in H.SEEDS),
                              key=lambda r: r.best_ratio).sampling[1]["p_ground"])
            vals.append(float(np.mean(ps)))
            sweep.append(dict(level=f"L{level}", eps=eps, F_ideal_P1=vals[-1]))
        print(f"  L{level}: " + ", ".join(f"eps {e}: {v:.5f}" for e, v in zip(EPS_SWEEP, vals)))
    H.write_csv(H.OUT / "ablation_eps_sweep.csv", sweep)


def main():
    backend = H.fake_backend()
    print(f"backend: {backend.name}")
    if "--no-run" not in sys.argv:
        run(backend)
    analyse(backend)


if __name__ == "__main__":
    main()
