"""Benchmark step 0c: write results/benchmark10/preregistration.json BEFORE any QAOA
run on the benchmark. Needs the frozen operating point (b0_calibrate.py) and the
trained C-milp GCN (b0_train_gnn.py). Computes the structural groups (exact QUBO
ground state + LP pin pattern at eps = 0.1, as scripts/s8_analysis.py) of the
held-out scenarios -- no QAOA involved -- and hashes every file the runs and the
analysis depend on. Commit the JSON ALONE and push before scripts/b1_run.py.

    python scripts/b0_preregister.py
"""

import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import b1_run as B  # noqa: E402

FROZEN_FILES = (
    "qguc/benchmarks/kazarlis10.py", "qguc/benchmarks/__init__.py",
    "scripts/b0_calibrate.py", "scripts/b0_train_gnn.py", "scripts/b0_preregister.py",
    "scripts/b1_run.py", "scripts/b2_analysis.py", "scripts/s8_mass.py",
    "results/benchmark10/operating_point.json", "results/benchmark10/calibration.txt",
    "results/benchmark10/gnn.txt", "models/benchmark10/gnn_milp_kazarlis10.pt",
    "results/s8_mass_phase1.json", "results/s8_mass_phase2.json",
    "qguc/arms.py", "qguc/qaoa.py", "qguc/fastsim.py", "qguc/warmstart.py", "qguc/exact.py", "qguc/sampling.py",
    "qguc/qubo.py", "qguc/instance.py", "qguc/calibrate.py", "qguc/gnn.py", "qguc/repair.py", "qguc/metrics.py",
    "qguc/ising.py", "qguc/config.py",
)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def groups():
    from qguc.arms import c_lp_relaxation
    from qguc.exact import index_to_bits

    sig, info = {}, {}
    for s in B.held_scenarios():
        pb = B.get_problem(s)
        G = tuple(sorted("".join(map(str, b)) for b in index_to_bits(pb.ev.ground, pb.n).astype(int)))
        c = c_lp_relaxation(pb, 0, B.MAIN_EPS).c
        lp = "".join("1" if x >= 0.9 else "0" if x <= 0.1 else "." for x in c)
        sig[s] = (G, lp)
        info[s] = dict(window=pb.instance.meta["window"], jitter=pb.instance.meta["jitter"],
                       demand_mw=[round(float(d), 3) for d in pb.instance.demand_mw], ground=list(G), lp_pins=lp,
                       n_ground=len(G), adequate_ground=bool(all(pb.instance.is_adequate(
                           index_to_bits(i, pb.n).astype(int)) for i in pb.ev.ground)))
    ids = {}
    gl = {s: ids.setdefault(sig[s], len(ids)) for s in sorted(sig)}
    return gl, info


def main():
    from qguc.benchmarks import kazarlis10 as K

    if B.PREREG.exists():
        sys.exit(f"{B.PREREG} exists; a pre-registration is written once")
    op = json.loads(B.OP_FILE.read_text())
    gnn = json.loads((B.OUT / "gnn.json").read_text())
    j1 = json.loads((ROOT / "results" / "s8_mass_phase1.json").read_text())["1"]
    j2 = json.loads((ROOT / "results" / "s8_mass_phase2.json").read_text())
    gl, info = groups()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "qguc"], cwd=ROOT, capture_output=True,
                           text=True).stdout.splitlines()
    n_runs = len(B.tasks())
    pre = dict(
        title="Generalisation of band share to the standard 10-unit UC benchmark (Kazarlis, Bakirtzis & Petridis, "
              "IEEE Trans. Power Systems 11(1), 1996)",
        written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        status="written before any QAOA run on the benchmark; to be committed alone and pushed before "
               "scripts/b1_run.py, which refuses to run otherwise",
        rule="All tests below are reported, whatever their outcome or sign. No threshold is changed after the data "
             "are seen. Everything not listed here is exploratory.",
        data=dict(module="qguc/benchmarks/kazarlis10.py", units=K.unit_table(), load_24h=list(K.LOAD_24H),
                  sources=["original: Kazarlis, Bakirtzis & Petridis 1996 (not accessible to us)",
                           "R1: P. de Mars, PhD thesis, UCL 2022, arXiv:2212.06001, Table 4.1",
                           "R2: K. Alqunun, Int. J. Adv. Appl. Sci. 5(9):18-22, 2018, Tables 1-2",
                           "R3: github.com/pwdemars/UC_GA data/, github.com/grubdragon/MILP-UC Data/"],
                  discrepancies=list(K.DISCREPANCIES),
                  mapping="fixed block: output Pmax, hourly cost a + b Pmax + c Pmax^2, start-up = hot-start cost; "
                          "Pmin, cold start, min up/down not used; hour -1 = benchmark initial status (U1, U2 on)"),
        scenarios=dict(n_hours=K.N_HOURS, n_qubits=20, windows=list(K.WINDOWS), jitter=K.JITTER,
                       jitter_seed=K.JITTER_SEED, n_jitters=K.N_JITTERS, train_windows=list(K.TRAIN_WINDOWS),
                       val_windows=list(K.VAL_WINDOWS), held_windows=list(K.HELD_WINDOWS),
                       held_scenarios=B.held_scenarios(), held_detail={str(s): v for s, v in info.items()}),
        operating_point=op,
        gnn=dict(model="models/benchmark10/gnn_milp_kazarlis10.pt", procedure="qguc.gnn.train unchanged, MILP "
                 "labels, train/val windows, seed 0; graph: one bus per unit, no lines", heldout_accuracy=gnn["acc"],
                 majority_baseline=gnn["base"], load_check=gnn["load_check"]),
        design=dict(arms_main=list(B.MAIN_ARMS), main_eps=B.MAIN_EPS, main_p=list(B.MAIN_P), seeds=list(B.SEEDS),
                    sweep_arms=list(B.SWEEP_ARMS), sweep_eps=list(B.EPS), sweep_p=B.SWEEP_P,
                    sweep_extra="arm A at p = 1", n_runs=n_runs, scenarios="the 22 held-out scenarios",
                    optimiser="COBYLA, qguc.qaoa.OptimiserSettings() defaults (rhobeg 0.5, rhoend 1e-3, cap 200 evals "
                              "per parameter, patience 50 evals without +1e-4 in ratio); initial parameters from "
                              "(seed, p), identical for all arms; exact sampling metrics; complex64",
                    outcome="P = p_ground_K1024 (probability that the best of 1024 samples is a QUBO ground state)"),
        structural_groups_GL={str(s): g for s, g in gl.items()},
        n_structural_groups=len(set(gl.values())),
        primary=dict(
            statement="The band-share model fitted on Haryana L2 (scripts/s8_mass.py, results/s8_mass_phase1.json, "
                      "p = 1, model 'ov + m_e05', coefficients unchanged) predicts P on the benchmark held-out runs.",
            runs="every held-out benchmark run at p = 1 (all arms and eps of the design) with overlap0 > 0",
            model="P_hat = sigmoid(b0 + b1 log10 overlap0 + b2 log10 m_e05)",
            coefficients=j1["ov + m_e05"]["coef"], statistic="out-of-sample R^2 = 1 - sum (P - P_hat)^2 / "
                                                             "sum (P - mean P)^2 over those runs",
            threshold_r2=0.7, verdicts=["CONFIRMED (R^2 >= 0.7)", "NOT CONFIRMED (R^2 < 0.7)"]),
        secondary=dict(
            S1=dict(statement="Refit R^2 of the same model, least-squares logistic (s8_mass.fit), on the same runs "
                              ">= 0.8", threshold_r2=0.8, verdicts=["MET", "NOT MET"]),
            S2=dict(statement="Band share adds to overlap: Gaussian likelihood ratio of the least-squares logistic "
                              "fits 'ov' vs 'ov + m_e05' on the same runs, LR = n ln(RSS_ov / RSS_band), chi^2 with 1 "
                              "df, p < 0.01", alpha=0.01, verdicts=["MET", "NOT MET"]),
            S3=dict(statement="C-milp beats D on P: eps = 0.1, per held-out scenario the mean of P over seeds 0-2 "
                              "and p = 1, 2, 3 for each arm, paired difference C-milp - D, averaged within each GL "
                              "structural group; 95% t interval over groups; MET if its lower bound > 0",
                    verdicts=["MET", "NOT MET", "NOT TESTABLE (< 3 groups)"]),
        ),
        wrong_pins=dict(
            statement="Arms with >= 3 wrong pins have lower P than arms with 0 wrong pins at the same scenario.",
            definition="eps = 0.1; arms that pin bits: C-milp, D, F (A and E pin none and are excluded); wrong pins "
                       "= qguc.arms.frozen_bits (tau 0.1) on the raw c; for each (scenario, p) with at least one arm "
                       "with >= 3 and one with 0 wrong pins, d = mean P (seed-mean) of the >= 3 arms - that of the 0 "
                       "arms; d averaged over p per scenario, then within GL groups; 95% t interval over groups",
            verdicts=["CONFIRMED (upper bound < 0)", "NOT CONFIRMED", "NOT TESTABLE (< 3 groups)"]),
        reported=dict(overlap_only_coefficients=j1["baseline: log10 overlap0"]["coef"],
                      phase2_coefficients={p: j2[p]["ov + m_e05"]["coef"] for p in j2},
                      note="Without threshold: the Haryana overlap-only fit applied unchanged (p = 1), and the "
                           "Haryana per-depth fits (s8_mass_phase2.json) applied unchanged at eps = 0.1, p = 1, 2, 3."),
        analysis_script="scripts/b2_analysis.py",
        code=dict(git_head=head, uncommitted_qguc_changes=dirty,
                  note="the only uncommitted change under qguc/ used by the runs is whitespace (qguc/qaoa.py, a "
                       "trailing space); qguc/pure/ is not used"),
        frozen_files_sha256={f: sha256(ROOT / f) for f in FROZEN_FILES},
    )
    B.PREREG.write_text(json.dumps(pre, indent=1, default=float) + "\n")
    print(f"wrote {B.PREREG.relative_to(ROOT).as_posix()}: {n_runs} runs, {len(set(gl.values()))} GL groups over "
          f"{len(gl)} held-out scenarios; sha256 {sha256(B.PREREG)}")


if __name__ == "__main__":
    main()
