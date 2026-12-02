"""Hardware run 2: dynamical-decoupling (DD) test, replication on ibm_kingston, second device ibm_fez.

Design (reads backend calibration only; submits nothing):
  * The SAME 42 logical circuits as run 1 (h_plan: levels L0, L1 x arms A, B, C-milp, C-oracle, D, E, F x
    scenarios 7, 9, 24, the SAME stored angles in results/hardware/angles_plan.jsonl).
  * Two conditions per circuit. DD-off = the ISA circuit exactly as run 1 builds it (h_plan.transpile_frozen).
    DD-on = that ISA circuit + ALAPScheduleAnalysis + PadDynamicalDecoupling(X, X) with the backend Target's
    instruction durations and pulse alignment. DD is in the circuit, NOT a SamplerV2 option, so both
    conditions go in the same job; the sampler runs with DD and twirling disabled.
  * Devices: ibm_kingston on run 1's frozen layouts (opt level / seed from results/hardware/preregistration.json);
    ibm_fez on a layout frozen with run 1's procedure (h_plan.freeze_layout: best of opt levels 1-3 x seeds
    0-9 on C-milp, then fixed for all arms and both conditions).
  * One job per (device, level): its 42 main circuits (21 x {off, on}) in a fixed seeded random order, then
    the tensored readout calibration pair (all-|0>, all-|1>) on the level's measured qubits. 4096 shots.
  * Pinned calibration: opt level 3 makes calibration-dependent choices (ibm_kingston L1 arm A: 143 CZ on the
    2026-12-02 calibration, 141 on run 1's), so each device's circuits are transpiled and DD-padded against
    backend.target_history at a recorded calibration time: run 1's (2026-11-29T17:28:42Z) for ibm_kingston, so
    the DD-off circuits ARE run 1's circuits; the pre-registration calibration for ibm_fez. Every instruction
    is also checked against the live target.
  * Logical identity: on Aer's ideal statevector, every DD-on circuit gives the same output distribution as
    its DD-off circuit to 1e-10 (and DD-off reproduces the exact simulator's per-shot P_opt).

    python scripts/h9_dd_plan.py     -> results/hardware/run2/dd_plan.json (design report, NOT the pre-registration)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h_common as H  # noqa: E402
import h_plan as P  # noqa: E402

RUN2 = H.OUT / "run2"
RUN1_PREREG = H.OUT / "preregistration.json"
DEVICES = ("ibm_kingston", "ibm_fez")
CONDITIONS = ("off", "on")
ORDER_SEED = 20261202
IDENTITY_TOL = 1e-10
KINGSTON_RUN1 = {0: [71, 58, 70, 72, 68, 79, 93, 73, 74, 69], 1: [48, 49, 51, 50, 58, 71, 47, 68, 57, 67, 69, 70]}
DD_DESCRIPTION = ("qiskit.transpiler.PassManager([ALAPScheduleAnalysis(target=T), PadDynamicalDecoupling(target=T, "
                  "dd_sequence=[XGate(), XGate()], spacing=None (balanced 1/4, 1/2, 1/4), skip_reset_qubits=True, "
                  "pulse_alignment=T.pulse_alignment, extra_slack_distribution='middle')]) applied to the DD-off ISA "
                  "circuit; T = the live backend Target (its instruction durations). Delays on wires that carry no "
                  "operation are then removed (they idle in |0> anyway).")


# ---- layouts ---------------------------------------------------------------------------------------


def run1_frozen() -> dict:
    """{level: {initial_layout, opt_level, seed}} of run 1 (must equal the qubits named in the run-2 design)."""
    man = json.loads(RUN1_PREREG.read_text())["manifest"]
    out = {}
    for level in P.PLAN_LEVELS:
        m = man[f"L{level}"]
        if m["initial_layout"] != KINGSTON_RUN1[level]:
            raise SystemExit(f"run-1 L{level} layout {m['initial_layout']} != design {KINGSTON_RUN1[level]}")
        out[level] = dict(initial_layout=m["initial_layout"], opt_level=m["opt_level"], seed=m["seed"])
    return out


def run1_expected() -> dict:
    """{(level, arm, scenario): (expected_cz, expected_measured)} from the run-1 pre-registration."""
    man = json.loads(RUN1_PREREG.read_text())["manifest"]
    return {(int(k[1:]), c["arm"], c["scenario"]): (c["expected_cz"], c["expected_measured"])
            for k, m in man.items() for c in m["circuits"]}


def cz_name(target) -> str:
    return "cz" if "cz" in target.operation_names else "ecr"


def edge_ok(target, edge) -> tuple:
    """(present, error) for a 2q edge in either direction."""
    op = target[cz_name(target)]
    for e in (tuple(edge), tuple(edge)[::-1]):
        if e in op:
            p = op[e]
            return True, (None if p is None else p.error)
    return False, None


def check_kingston_support(backend, tqs_by_level) -> dict:
    """Every CZ edge the run-1 circuits use must exist in the live coupling map with error < 1, and every
    used qubit must have a measurement. Raises SystemExit (stop and report) otherwise."""
    t = backend.target
    faulty_q, faulty_e = set(), set()
    props = backend.properties()
    if props is not None:
        try:
            faulty_q = set(props.faulty_qubits())
            faulty_e = {tuple(g.qubits) for g in props.faulty_gates()}
        except Exception:  # noqa: BLE001  (older properties objects lack these helpers)
            pass
    report = {}
    for level, tqs in tqs_by_level.items():
        edges, qubits = set(), set()
        for tq in tqs:
            for ins in tq.data:
                qs = tuple(tq.find_bit(q).index for q in ins.qubits)
                if ins.operation.num_qubits == 2:
                    edges.add(tuple(sorted(qs)))
                if ins.operation.name not in ("barrier", "delay"):
                    qubits.update(qs)
        bad = []
        for e in sorted(edges):
            ok, err = edge_ok(t, e)
            if not ok or (err is not None and err >= 1.0) or e in faulty_e or e[::-1] in faulty_e:
                bad.append(dict(edge=list(e), present=ok, error=err))
        badq = sorted(q for q in qubits if q in faulty_q or (q,) not in t["measure"])
        report[level] = dict(cz_edges=len(edges), active_qubits=sorted(qubits), bad_edges=bad, bad_qubits=badq)
        if bad or badq:
            raise SystemExit(f"STOP: ibm_kingston no longer supports the run-1 L{level} layout: bad edges {bad}, "
                             f"bad qubits {badq}")
    return report


def frozen_layouts(backend) -> dict:
    """{level: frozen} for one device: run 1's for kingston, freshly frozen (h_plan.freeze_layout) for others."""
    if backend.name == "ibm_kingston":
        return run1_frozen()
    out = {}
    for level in P.PLAN_LEVELS:
        fr = P.freeze_layout(backend, level)
        out[level] = dict(initial_layout=fr["initial_layout"], opt_level=fr["opt_level"], seed=fr["seed"],
                          c_milp_cz=fr["cz"], c_milp_cz_depth=fr["cz_depth"], c_milp_depth=fr["depth"])
    return out


# ---- DD ----------------------------------------------------------------------------------------------


def dd_config(target) -> dict:
    x = target["x"]
    durs = [p.duration for p in x.values() if p is not None and p.duration]
    meas = [p.duration for p in target["measure"].values() if p is not None and p.duration]
    cz = [p.duration for p in target[cz_name(target)].values() if p is not None and p.duration]
    return dict(passes=DD_DESCRIPTION, dd_sequence=["x", "x"], spacing="balanced [1/4, 1/2, 1/4] (Qiskit default)",
                scheduling="ALAP", skip_reset_qubits=True, extra_slack_distribution="middle",
                pulse_alignment=int(target.pulse_alignment), acquire_alignment=int(target.acquire_alignment),
                granularity=int(getattr(target, "granularity", 1)), dt_s=float(target.dt),
                x_duration_s_median=float(np.median(durs)), cz_duration_s_median=float(np.median(cz)),
                measure_duration_s_median=float(np.median(meas)),
                sampler_options=dict(dynamical_decoupling=False, twirling_gates=False, twirling_measure=False))


def strip_idle_delays(qc):
    """Remove delays on qubits that carry no non-delay operation (fully idle wires)."""
    used = {q for ins in qc.data if ins.operation.name not in ("delay", "barrier") for q in ins.qubits}
    out = qc.copy_empty_like()
    for ins in qc.data:
        if ins.operation.name == "delay" and not any(q in used for q in ins.qubits):
            continue
        out.append(ins)
    return out


def add_dd(tq, target):
    from qiskit.circuit.library import XGate
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDynamicalDecoupling

    pm = PassManager([ALAPScheduleAnalysis(target=target),
                      PadDynamicalDecoupling(target=target, dd_sequence=[XGate(), XGate()],
                                             pulse_alignment=target.pulse_alignment)])
    out = strip_idle_delays(pm.run(tq))
    out._layout = tq.layout  # scheduling passes do not carry the transpile layout over
    out.name = f"{tq.name}_dd"
    return out


def pad_idle(tq, target):
    """SIMULATION ONLY: ALAP schedule + explicit delays (no DD) so Aer's thermal-relaxation pass sees the idle
    time of the DD-off circuit. Never submitted."""
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay

    out = strip_idle_delays(PassManager([ALAPScheduleAnalysis(target=target), PadDelay(target=target)]).run(tq))
    out._layout = tq.layout
    return out


def fingerprint(qc) -> dict:
    """Gate counts and a SHA-256 of the instruction stream (name, physical qubits, rounded params, delay
    durations): pins gate counts, layout and DD placement."""
    h = hashlib.sha256()
    n_x_dd = 0
    for ins in qc.data:
        op = ins.operation
        qs = [qc.find_bit(q).index for q in ins.qubits]
        cs = [qc.find_bit(c).index for c in ins.clbits]
        par = [round(float(p), 9) if not hasattr(p, "parameters") else str(p) for p in op.params]
        h.update(json.dumps([op.name, qs, cs, par, getattr(op, "duration", None) if op.name == "delay" else None,
                             getattr(op, "unit", None) if op.name == "delay" else None]).encode())
    ops = {k: int(v) for k, v in sorted(qc.count_ops().items())}
    return dict(count_ops=ops, sha256=h.hexdigest(), cz=H.two_qubit_ops(qc), depth=qc.depth())


def dd_placement(off, on) -> dict:
    """X pulses added per physical qubit (DD-on minus DD-off) and delay count."""
    def xs(qc):
        c = {}
        for ins in qc.data:
            if ins.operation.name == "x":
                q = qc.find_bit(ins.qubits[0]).index
                c[q] = c.get(q, 0) + 1
        return c

    a, b = xs(off), xs(on)
    added = {str(q): b.get(q, 0) - a.get(q, 0) for q in sorted(set(a) | set(b)) if b.get(q, 0) != a.get(q, 0)}
    return dict(dd_x_added=int(sum(added.values())), dd_x_per_qubit=added,
                delays=int(on.count_ops().get("delay", 0)))


# ---- logical identity (Aer, ideal statevector) -------------------------------------------------------


def compact_probabilities(qc, sim) -> np.ndarray:
    """Ideal output distribution over the measured clbits (bit i of the index = clbit i), computed on the
    active qubits only (Aer statevector, delays = identity)."""
    from qiskit import QuantumCircuit

    active = sorted({qc.find_bit(q).index for ins in qc.data if ins.operation.name not in ("barrier",)
                     for q in ins.qubits if not (ins.operation.name == "delay")} |
                    {qc.find_bit(q).index for ins in qc.data if ins.operation.name == "measure" for q in ins.qubits})
    idx = {q: i for i, q in enumerate(active)}
    small = QuantumCircuit(len(active))
    meas = {}
    for ins in qc.data:
        name = ins.operation.name
        qs = [qc.find_bit(q).index for q in ins.qubits]
        if name == "barrier":
            continue
        if name == "measure":
            meas[qc.find_bit(ins.clbits[0]).index] = idx[qs[0]]
            continue
        if any(q not in idx for q in qs):  # delay on an idle wire
            continue
        small.append(ins.operation, [small.qubits[idx[q]] for q in qs])
    order = [meas[i] for i in range(len(meas))]
    small.save_probabilities(qubits=order)
    res = sim.run(small, shots=None).result()
    return np.asarray(res.data(0)["probabilities"])


def identity_check(pairs) -> list[dict]:
    """[(key, off, on, ground, ideal_P1)] -> per circuit max |p_on - p_off| and |P1_off - ideal_P1|."""
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method="statevector", precision="double")
    out = []
    for key, off, on, ground, ideal in pairs:
        po, pn = compact_probabilities(off, sim), compact_probabilities(on, sim)
        out.append(dict(key=key, max_abs_diff=float(np.max(np.abs(po - pn))),
                        P1_off=float(po[ground].sum()), P1_on=float(pn[ground].sum()),
                        P1_vs_exact=float(abs(po[ground].sum() - ideal))))
    return out


# ---- jobs ----------------------------------------------------------------------------------------------


def job_order(device: str, level: int) -> list[str]:
    """Fixed seeded random interleaving of the 42 main circuits ('arm|scenario|condition') of one job."""
    keys = [f"{a}|{s}|{c}" for s in P.plan_scenario_ids() for a in P.PLAN_ARMS for c in CONDITIONS]
    rng = np.random.default_rng([ORDER_SEED, DEVICES.index(device), level])
    return [keys[i] for i in rng.permutation(len(keys))]


def pinned_target(backend, calibration_utc: str):
    """The backend Target as calibrated at ``calibration_utc`` (target_history at +1 min, as h8 A1). Every
    run-2 circuit is transpiled and DD-padded against this pinned target, so the pre-registration and the
    submission build identical circuits (opt level 3 makes calibration-dependent choices: on ibm_kingston
    L1 arm A transpiles to 143 CZ on the 2026-12-02 calibration but 141 on run 1's)."""
    t = dt.datetime.fromisoformat(calibration_utc) + dt.timedelta(minutes=1)
    return backend.target_history(datetime=t)


def transpile_pinned(qc, target, frozen):
    """h_plan.transpile_frozen against a pinned Target (h8_exploratory.transpile_on_target + the layout check)."""
    from h8_exploratory import transpile_on_target

    tq = transpile_on_target(qc, target, frozen)
    got = [int(q) for q in tq.layout.initial_index_layout(filter_ancillas=True)]
    if got != frozen["initial_layout"]:
        raise SystemExit(f"transpiler moved the frozen layout: {got} != {frozen['initial_layout']}")
    return tq


def invalid_on(qc, target) -> list:
    """Instructions of ``qc`` the (live) target does not support."""
    bad = []
    for ins in qc.data:
        name = ins.operation.name
        if name in ("barrier", "delay"):
            continue
        qs = tuple(qc.find_bit(q).index for q in ins.qubits)
        if name not in target.operation_names or qs not in target[name]:
            bad.append((name, qs))
    return bad


def build_level(target, level, frozen, live_target) -> dict:
    """{(arm, scenario): {off, on, fingerprint_off, fingerprint_on, placement, measured}} on one device/level,
    built on the pinned ``target`` and checked instruction by instruction against ``live_target``."""
    out = {}
    for scen in P.plan_scenario_ids():
        for arm in P.PLAN_ARMS:
            off = transpile_pinned(P.logical_circuit(level, arm, scen), target, frozen)
            on = add_dd(off, target)
            mq = P.measured_qubits(off)
            if P.measured_qubits(on) != mq:
                raise SystemExit(f"DD moved the measured qubits: L{level} {arm} s{scen}")
            bad = invalid_on(on, live_target)
            if bad:
                raise SystemExit(f"STOP: L{level} {arm} s{scen} uses instructions the live target lacks: {bad[:5]}")
            out[(arm, scen)] = dict(off=off, on=on, measured=mq, fingerprint_off=fingerprint(off),
                                    fingerprint_on=fingerprint(on), placement=dd_placement(off, on))
    return out


def durations_used(target, built) -> dict:
    """{'name|qubits': duration_s} of every timed instruction in the built circuits (pins the DD timing)."""
    out = {}
    for b in built.values():
        qc = b["on"]
        for ins in qc.data:
            name = ins.operation.name
            if name in ("barrier", "delay"):
                continue
            qs = tuple(qc.find_bit(q).index for q in ins.qubits)
            p = target[name].get(qs)
            out[f"{name}|{','.join(map(str, qs))}"] = None if p is None else p.duration
    return dict(sorted(out.items()))


def calibration_utc(backend) -> str:
    props = backend.properties()
    return props.last_update_date.astimezone(dt.timezone.utc).isoformat()


def job_pubs(backend, level, built, cal_qubits) -> tuple:
    """(circuits, manifest) of one job in the pre-registered order, calibration pair last."""
    pubs, man = [], []
    for key in job_order(backend.name, level):
        arm, scen, cond = key.split("|")
        b = built[(arm, int(scen))]
        pubs.append(b[cond])
        man.append(dict(kind="main", key=key, arm=arm, scenario=int(scen), condition=cond, measured=b["measured"],
                        n=len(b["measured"])))
    for kind, tq in zip(("cal0", "cal1"), P.calibration_circuits(backend, cal_qubits)):
        pubs.append(tq)
        man.append(dict(kind=kind, key=kind, measured=list(cal_qubits), n=len(cal_qubits)))
    return pubs, man


def default_pins(backends: dict) -> dict:
    """Pinned transpile calibration per device: run 1's for ibm_kingston, the current one otherwise."""
    run1 = json.loads(RUN1_PREREG.read_text())["calibration_timestamp"]
    return {n: run1 if n == "ibm_kingston" else calibration_utc(b) for n, b in backends.items()}


def design(backends: dict, pins: dict | None = None, frozen_given: dict | None = None, verbose=True) -> dict:
    """Everything that defines run 2: layouts, built circuits (on each device's pinned target), fingerprints,
    order, identity check. ``pins`` = {device: calibration UTC to pin}; ``frozen_given`` = {device: {level:
    frozen}} to reuse recorded layouts (h11) instead of freezing. Returns {device: {...}} with the Python
    circuit objects under '_built'."""
    angles = P.plan_angles()
    expected = run1_expected()
    pins = pins or default_pins(backends)
    out = {}
    for name, backend in backends.items():
        target = pinned_target(backend, pins[name])
        frozen = (frozen_given or {}).get(name) or frozen_layouts(backend)
        dev = dict(backend=name, levels={}, pinned_calibration_utc=pins[name], dd_config=dd_config(target),
                   live_calibration_utc=calibration_utc(backend), _built={})
        tq_by_level = {}
        for level in P.PLAN_LEVELS:
            built = build_level(target, level, frozen[level], backend.target)
            dev["_built"][level] = built
            tq_by_level[level] = [b["off"] for b in built.values()]
            measured = sorted({q for b in built.values() for q in b["measured"]})
            same_as_run1 = None
            if name == "ibm_kingston":
                diffs = [f"{a} s{s}: CZ {b['fingerprint_off']['cz']} vs {expected[(level, a, s)][0]}, measured "
                         f"{b['measured']} vs {expected[(level, a, s)][1]}" for (a, s), b in built.items()
                         if (b["fingerprint_off"]["cz"], b["measured"]) != expected[(level, a, s)]]
                if diffs:
                    raise SystemExit(f"STOP: kingston L{level} DD-off circuits no longer match run 1: {diffs}")
                same_as_run1 = True
            pairs = [(f"{a}|{s}", b["off"], b["on"], angles[(level, a, s)]["ground"], angles[(level, a, s)]["p_opt_K1"])
                     for (a, s), b in built.items()]
            ident = identity_check(pairs)
            worst = max(r["max_abs_diff"] for r in ident)
            worst_exact = max(r["P1_vs_exact"] for r in ident)
            if worst > IDENTITY_TOL:
                raise SystemExit(f"STOP: {name} L{level}: DD-on differs from DD-off on the ideal simulator by {worst:.2e}")
            dev["levels"][level] = dict(
                frozen=frozen[level], measured_union=measured, same_circuits_as_run1=same_as_run1,
                durations_s=durations_used(target, built),
                order=job_order(name, level), order_seed=[ORDER_SEED, DEVICES.index(name), level],
                identity=dict(max_abs_diff=worst, tol=IDENTITY_TOL, max_P1_off_vs_exact=worst_exact, per_circuit=ident),
                circuits={f"{a}|{s}": dict(arm=a, scenario=s, measured=b["measured"], off=b["fingerprint_off"],
                                           on=b["fingerprint_on"], placement=b["placement"])
                          for (a, s), b in built.items()})
            if verbose:
                lv = dev["levels"][level]
                cz = sorted({b["fingerprint_off"]["cz"] for b in built.values()})
                xs = [b["placement"]["dd_x_added"] for b in built.values()]
                print(f"{name} L{level}: layout {frozen[level]['initial_layout']} (opt {frozen[level]['opt_level']}, "
                      f"seed {frozen[level]['seed']}); measured {measured}; CZ {cz}; DD X pulses added "
                      f"{min(xs)}-{max(xs)} per circuit; ideal |on - off| max {worst:.1e}; "
                      f"|P1_off - exact| max {worst_exact:.1e}"
                      + ("; DD-off identical to run 1 (CZ, measured)" if same_as_run1 else ""), flush=True)
        if name == "ibm_kingston":
            dev["support"] = {str(k): v for k, v in check_kingston_support(backend, tq_by_level).items()}
        out[name] = dev
    return out


def public(d: dict) -> dict:
    """design() without the Python circuit objects."""
    return {k: {kk: vv for kk, vv in v.items() if kk != "_built"} for k, v in d.items()}


def main():
    from qiskit_ibm_runtime import QiskitRuntimeService

    svc = QiskitRuntimeService()
    d = design({n: svc.backend(n) for n in DEVICES})
    for n, dev in d.items():
        print(f"{n}: circuits transpiled and DD-padded on the calibration of {dev['pinned_calibration_utc']} "
              f"(live calibration {dev['live_calibration_utc']})")
    RUN2.mkdir(parents=True, exist_ok=True)
    pub = public(d)
    for n, dev in pub.items():
        c = dev["dd_config"]
        print(f"{n} DD: X-X, ALAP, pulse_alignment {c['pulse_alignment']} dt, dt {c['dt_s'] * 1e9:.3f} ns, "
              f"x {c['x_duration_s_median'] * 1e9:.0f} ns, cz {c['cz_duration_s_median'] * 1e9:.0f} ns, "
              f"measure {c['measure_duration_s_median'] * 1e6:.2f} us")
        for lv, v in dev["levels"].items():
            print(f"  job ({n}, L{lv}): {len(v['order'])} main + 2 calibration = {len(v['order']) + 2} circuits; "
                  f"order[:4] {v['order'][:4]}")
    (RUN2 / "dd_plan.json").write_text(json.dumps(pub, indent=1, default=str))
    print(f"-> {(RUN2 / 'dd_plan.json').relative_to(H.ROOT)}")


if __name__ == "__main__":
    main()
