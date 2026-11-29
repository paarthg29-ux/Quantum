"""Optimised p = 1 angles for the hardware study (no stored angles existed for L0/L1).

For L0, L1, L2 x the three representative scenarios (h_common) x every arm,
run the production optimiser (qguc.arms.run_arm: COBYLA, frozen operating
point, eps = 0.1, the paper's stopping rule) for seeds 0, 1, 2 and keep the
run with the best approximation ratio. Stored per record: the angles, the
regularised c, the ideal exact metrics, and the band-share features of psi_0.

    python scripts/h0_optimise_angles.py      # -> results/hardware/angles.jsonl
"""

import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import h_common as H  # noqa: E402


def main():
    from qguc.arms import run_arm
    from qguc.fastsim import uniform_state
    from qguc.warmstart import warm_initial_state

    H.OUT.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.perf_counter()
    for level in H.LEVELS:
        for scen in H.scenarios(level):
            pb = H.problem(level, scen)
            for arm in H.ARMS:
                runs = [run_arm(arm, pb, H.P, seed, eps=H.EPS) for seed in H.SEEDS]
                best = max(runs, key=lambda r: r.best_ratio)
                c = best.extra.get("c")
                from qguc.arms import ARMS

                psi0 = warm_initial_state(c) if ARMS[arm].warm_state else uniform_state(pb.n)
                rec = dict(level=level, n=pb.n, scenario=scen, peak=float(pb.instance.meta["peak_mw"]), arm=arm,
                           seed=best.seed, eps=H.EPS, p=H.P, gammas=best.gammas.tolist(), betas=best.betas.tolist(),
                           c=None if c is None else np.asarray(c).tolist(), ratio=best.best_ratio,
                           g_final=best.g_final, r_unif=pb.uniform_ratio, n_ground=len(pb.ev.ground),
                           p_opt_K1=best.sampling[1]["p_ground"], p_opt_K1024=best.sampling[1024]["p_ground"],
                           n_evals=best.n_evals, n_pinned_wrong=best.extra.get("n_pinned_wrong"),
                           **H.band_features(pb, psi0))
                rows.append(rec)
                print(f"L{level} s{scen:02d} {arm:>8}: seed {best.seed} ratio {best.best_ratio:.4f} "
                      f"P1 {rec['p_opt_K1']:.4f} P1024 {rec['p_opt_K1024']:.4f} ov {rec['overlap0']:.2e}", flush=True)
    H.ANGLES.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} records -> {H.ANGLES.relative_to(H.ROOT)} in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
