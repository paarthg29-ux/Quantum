"""Benchmark step 0b: train the C-milp GCN on the Kazarlis 10-unit benchmark with the
UNCHANGED Haryana procedure (qguc.gnn.train: 2-layer GCN, hidden 32, full-batch Adam,
lr 1e-2, weight decay 1e-4, BCE, <= 6000 epochs, patience 400 on validation BCE,
seed 0; MILP labels symmetrised over interchangeable blocks; the same ten node
features with the same fixed normalisation constants; the hard load-conditioning
check, and a model that fails it is not saved).

Sets (by window, see qguc.benchmarks.kazarlis10): train 18 scenarios, val 6, and
the 22 held-out scenarios for the accuracy report only. Load-conditioning probe:
the UNJITTERED lowest- and highest-load windows (0: 700/750 MW; 10: 1450/1500 MW),
the analogue of Haryana's 2500 vs 4200 MW pair. Graph: one bus per unit, no lines
(kazarlis10.register_gnn_graph). MILP labels do not depend on the operating point.

    python scripts/b0_train_gnn.py
Writes models/benchmark10/gnn_milp_kazarlis10.pt and results/benchmark10/gnn.txt.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qguc.benchmarks import kazarlis10 as K  # noqa: E402
from qguc.gnn import LABELERS, assert_load_conditioned, dataset, train  # noqa: E402

MODEL = ROOT / "models" / "benchmark10" / "gnn_milp_kazarlis10.pt"
OUT = ROOT / "results" / "benchmark10"
SEED = 0


def main():
    import torch

    torch.set_num_threads(1)
    K.register_gnn_graph()
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    tr, va, held = K.scenarios("train"), K.scenarios("val"), K.scenarios("held")
    names = [p.name for p in tr[0].plants]
    t0 = time.perf_counter()
    (Xtr, Ytr), (Xva, Yva), (Xh, Yh) = (dataset(s, LABELERS["milp"]) for s in (tr, va, held))
    say(f"Kazarlis 10 units x {K.N_HOURS} h; train {len(tr)}, val {len(va)}, held-out {len(held)} scenarios; "
        f"MILP labels in {time.perf_counter() - t0:.1f} s")
    t0 = time.perf_counter()
    m = train(tr, va, "milp", seed=SEED, labels=((Xtr, Ytr), (Xva, Yva)))
    say(f"trained in {time.perf_counter() - t0:.1f} s: best epoch {m.meta['best_epoch']} of {m.meta['epochs_run']}, "
        f"val BCE {m.meta['best_val_bce']:.4f}; adjacency = identity: {bool(np.allclose(m.A_hat, np.eye(10)))}")
    T = K.N_HOURS
    preds = np.stack([m.predict(i) for i in held])
    labels = Yh.reshape(len(held), T, -1).transpose(0, 2, 1)
    hit = (preds > 0.5) == (labels > 0.5)
    mae = np.abs(preds - labels)
    ytr = Ytr.reshape(len(tr), T, -1).transpose(0, 2, 1)
    base = (labels > 0.5) == ((ytr > 0.5).mean(axis=0) > 0.5)[None]
    say("held-out accuracy (threshold 0.5), mean |c - label|, majority-class baseline, per unit (both hours):")
    for i, n in enumerate(names):
        say(f"  {n:>4}: acc {hit[:, i].mean():.3f}  mae {mae[:, i].mean():.3f}  base {base[:, i].mean():.3f}")
    say(f"  ALL : acc {hit.mean():.3f}  mae {mae.mean():.3f}  base {base.mean():.3f}")
    low, high = K.make_window(0, None), K.make_window(10, None)
    try:
        cond = assert_load_conditioned(m, low, high)
    except AssertionError as e:
        say(f"LOAD-CONDITIONING CHECK FAILED -> model NOT saved (procedure unchanged): {e}")
        (OUT / "gnn.txt").write_text("\n".join(lines) + "\n")
        raise SystemExit(1)
    say(f"load conditioning (window 0 vs window 10, unjittered): mean |dc| = {cond['mean_abs_diff']:.3f}; expected "
        f"committed MW rises by {np.round(cond['committed_mw_diff']).astype(int).tolist()} for load "
        f"+{np.round(cond['load_diff_mw']).astype(int).tolist()} -> PASS")
    tm = m.time_forward(held[0])
    say(f"timing (1 thread): features + forward {1e6 * tm['features_and_forward_s']:.0f} us")
    m.meta.update(heldout_accuracy=float(hit.mean()), heldout_mae=float(mae.mean()), load_check=cond, timing=tm,
                  sets=dict(train=list(K.TRAIN_WINDOWS), val=list(K.VAL_WINDOWS), held=list(K.HELD_WINDOWS)),
                  benchmark="kazarlis10")
    m.save(MODEL)
    say(f"saved {MODEL.relative_to(ROOT).as_posix()}")
    (OUT / "gnn.txt").write_text("\n".join(lines) + "\n")
    (OUT / "gnn.json").write_text(json.dumps(dict(acc=float(hit.mean()), mae=float(mae.mean()),
                                                  base=float(base.mean()), best_epoch=m.meta["best_epoch"],
                                                  val_bce=m.meta["best_val_bce"], load_check=cond, **tm), indent=1))


if __name__ == "__main__":
    main()
