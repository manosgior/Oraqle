"""Oraqle §6 and QEC-appendix simulations on ECCentric 1.1 (re-run of the July drivers on the overhauled library).

What is the same as the paper's July runs (eccentric @da7164c: run_ler_noise_models.py,
run_ler_discriminators.py, compare_readout_eccentric.py):
  - noise definitions: ibm_boston (Heron r3) SX 1.637e-4, CZ 1.191e-3, SX/CZ 32/68 ns, reset noiseless and
    instantaneous, T1/T2 284.95/322.68 us uniform; the readout length T sets both the flip probability
    (1 - gmean(Q1, Q3, Q4, Q5) of a discriminator, fidelity.json = paper Table tab:fidelity) and the
    measurement duration; the seven noise models and their scalings; the decoder-backlog idle
  - codes, distances, readout lengths, decoders (MWPM for surface / heavy-hex / lattice surgery, BP-OSD for
    Bacon-Shor / color / Steane / gross)
What is new (ECCentric 1.1):
  - circuits come from ECCentric's pipeline (get_code -> transpile -> stim) on the `native` backend: one
    device qubit per code qubit, a coupler per entangled pair, so no SWAPs
  - waiting qubits decohere in every layer; MWPM decodes the decomposed error model (eccentric.decoders.decode)
  - adaptive shots (validation.run_job.decode_adaptively): until TARGET_ERRORS logical errors, MAX_SHOTS or
    TIME_BUDGET, seeded per job
  - the lattice-surgery CNOT is ECCentric 1.1's ls_cnot (tqec, d rounds per block)

usage (in the ECCentric 1.1 environment, from its repository root):
  python run_oraqle_ecc11.py --out DIR [--sets noise disc cnot] [--workers N] [--quick] [--list]
Results: DIR/results.jsonl, one JSON object per job (appended as jobs finish; finished jobs are skipped on restart).
"""
import argparse
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(var, "1")
# One process per job: Qiskit's parallel_map would otherwise start a pool of every core per transpile
os.environ["QISKIT_PARALLEL"] = "FALSE"
os.environ["QISKIT_NUM_PROCS"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
FIDELITY = json.load(open(os.path.join(HERE, "fidelity.json")))
LENGTHS = [200, 400, 600, 800, 1000]

# ibm_boston (Heron r3), exactly as in the July drivers
SQ, TQ = 1.637e-4, 1.191e-3
SQ_NS, TQ_NS = 32, 68
T1, T2 = 284.95e-6, 322.68e-6
T1_LOW, T2_LOW = 190e-6, 130e-6          # default Heron coherence (boston_lowt)
BOSTON_READOUT = 3.54e-3                 # ibm_boston median readout (fixed-readout models)

DECODER = {"surface": "mwpm", "hh": "mwpm", "ls_cnot": "mwpm",
           "bacon": "bposd", "color": "bposd", "steane": "bposd", "gross": "bposd"}
NOISE_CODES = [("surface", d) for d in (5, 7, 9, 11, 13)] + [("bacon", d) for d in (5, 7, 9, 11, 13)] + \
              [("color", d) for d in (5, 7, 9, 11, 13)] + [("hh", d) for d in (5, 7, 9, 11, 13)] + \
              [("gross", 12), ("steane", 9)]
NOISE_MODELS = ["heron_cnn", "readout_decoherence", "decoherence_only", "futuristic", "highfid",
                "boston_lowt", "futuristic_fixedreadout"]
DISC_CODES = ["surface", "color", "hh", "bacon"]
DISC_DISTANCES = [5, 13]
CNOT_DISTANCES = [3, 5, 7, 9, 11, 13]

TARGET_ERRORS = 100
TIME_BUDGET = 1500
MAX_SHOTS = {"mwpm": 2_000_000, "bposd": 100_000}


def measure_error(disc, T):
    q = FIDELITY[disc][str(T)]
    return 1.0 - (q[0] * q[2] * q[3] * q[4]) ** 0.25


def model_params(model, m):
    """(sq, tq, measure flip, t1, t2, backlog) of a noise model, given the discriminator's flip m"""
    return {
        "heron_cnn":               (SQ, TQ, m, T1, T2, False),
        "readout_decoherence":     (0.0, 0.0, m, T1, T2, False),
        "decoherence_only":        (0.0, 0.0, 0.0, T1, T2, False),
        "futuristic":              (SQ / 10, TQ / 10, m / 10, 3 * T1, 3 * T2, False),
        "highfid":                 (SQ, TQ, m / 10, T1, T2, False),
        "boston_lowt":             (SQ, TQ, BOSTON_READOUT, T1_LOW, T2_LOW, True),
        "futuristic_fixedreadout": (SQ / 10, TQ / 10, BOSTON_READOUT / 10, 3 * T1, 3 * T2, False),
    }[model]


def jobs(sets):
    out = []
    if "noise" in sets:
        for code, d in NOISE_CODES:
            for model in NOISE_MODELS:
                for T in LENGTHS:
                    out.append(dict(set="noise", code=code, distance=d, model=model, disc="MCMit-CNN", T=T))
    if "disc" in sets:
        for code in DISC_CODES:
            for d in DISC_DISTANCES:
                for disc in FIDELITY:
                    for T in LENGTHS:
                        out.append(dict(set="disc", code=code, distance=d, model="heron_cnn", disc=disc, T=T))
    if "cnot" in sets:
        for d in CNOT_DISTANCES:
            for model in ("heron_cnn", "futuristic"):
                for T in LENGTHS:
                    out.append(dict(set="cnot", code="ls_cnot", distance=d, model=model, disc="MCMit-CNN", T=T))
    for j in out:
        j["id"] = "{set}/{code}/d{distance}/{model}/{disc}/{T}".format(**j)
        j["decoder"] = DECODER[j["code"]]
    # Expensive first (large circuits, BP-OSD), so the long jobs do not trail at the end
    cost = lambda j: (j["code"] in ("gross", "steane", "ls_cnot")) * 1e4 + j["distance"] * 100 + (j["decoder"] == "bposd") * 50
    return sorted(out, key=cost, reverse=True)


_CIRCUITS = {}


def build(job):
    import numpy as np
    import stim
    from eccentric.experiments import Task
    from eccentric.experiments import base as B
    from eccentric.noise.noise import NoiseModel

    # The readout flip is the discriminator's at T, or an explicit p (the §7 grid)
    m = job["p"] if job.get("p") is not None else measure_error(job["disc"], job["T"])
    sq, tq, meas, t1, t2, backlog = model_params(job["model"], m)

    class OraqleNoise(NoiseModel):
        """ECCentric 1.1's NoiseModel with uniform T1/T2 (ibm_boston) instead of the backend's qubit properties"""

        def __init__(self, **k):
            super().__init__(**k)
            self._cache = {}

        def add_qubit_error(self, circuit, qubits, gate_duration):
            if gate_duration <= 0 or not qubits:
                return
            p = self._cache.get(gate_duration)
            if p is None:
                px = 0.25 * (1 - math.exp(-gate_duration / t1)) * IDLE_MUL
                pz = ((1 - math.exp(-gate_duration / t2)) / 2 - (1 - math.exp(-gate_duration / t1)) / 4) * IDLE_MUL
                p = self._cache[gate_duration] = [min(max(px, 0), 1), min(max(px, 0), 1), min(max(pz, 0), 1)]
            circuit.append_operation("PAULI_CHANNEL_1", list(qubits), p)

    def oraqle_noise(error_type, qt, p=None, backend=None, remote=None):
        return OraqleNoise(sq=sq, tq=tq, measure=meas, reset=0.0, qt=qt, backend=backend,
                           gate_times={"SQ": SQ_NS * 1e-9, "TQ": TQ_NS * 1e-9, "M": job["T"] * 1e-9, "R": 0.0})

    B.get_noise_model = oraqle_noise
    if job["code"].startswith("ls_"):
        # tqec computes the lattice-surgery detectors with a Pool of every core (1,548 processes for one d = 5
        # CNOT); compute them in this process instead (same detectors, sequentially)
        import tqec.compile.tree.annotators.detectors as tqec_det
        if not getattr(tqec_det, "_oraqle_sequential", False):
            parallel = tqec_det.compute_detectors_for_fixed_radius

            def sequential(*args, **kwargs):
                args = list(args)
                if len(args) >= 7:
                    args[6] = 1
                kwargs.pop("parallel_process_count", None)
                return parallel(*args, **kwargs)

            tqec_det.compute_detectors_for_fixed_radius = sequential
            tqec_det._oraqle_sequential = True
    d = job["distance"]
    task = Task(experiment="sweep", num_samples=1, backend="native", code=job["code"], distance=d, cycles=d,
                decoder=job["decoder"], error_type="oraqle", error_probability=None)
    backend = B.load_backend(task)
    circuit = readout_as_record_flip(B.noisy_circuit(task, backend, d, d), meas)
    if backlog:
        circuit = inject_backlog(circuit, d * job["T"] * 1e-9, t1, t2)
    return circuit, meas


MEASURE = {"M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY"}
# Scales every T1/T2 idle channel, like lattice-sim's idle_multiplier (3 for IBM presets in the published §7, which
# charges the waiting during readout three times). Default 1: the datasheet T1/T2.
IDLE_MUL = float(os.environ.get("ORAQLE_IDLE_MUL", "1"))


def readout_as_record_flip(circuit, m):
    """The readout error as a flip of the reported bit, M(m), as in lattice-sim (X_ERROR(m) right before MR).

    ECCentric 1.1's NoiseModel puts the flip before each measurement (noise.py: X_ERROR before M, Z_ERROR before MX),
    but it emits a layer's pre-noise before the whole layer, and the native backend writes an X-basis measurement as
    H; M; H inside one layer, the M seen by the noise model getting an X_ERROR. The flip then lands before the H: a Z
    error on the measured qubit that does not flip the outcome and is then reset away, so X-basis measurements (the
    X-stabilizer ancillas) carry no readout error at all (ls_merge d = 5 at 600 ns: P_L 0.062 as built, 0.085 with
    the flip on every measurement; 2% of the matching edges have p > 1e-2, 23% after, lattice-sim 26%). Every X_ERROR(m) /
    Z_ERROR(m) (reset noise is 0 here, so these are all readout flips) is dropped and the next measurement of each of
    its qubits gets the probability m instead. Measurement order, and so every detector, is unchanged."""
    import stim
    if m <= 0:
        return circuit
    out = stim.Circuit()
    pending = set()
    for op in circuit.flattened():
        args = op.gate_args_copy()
        if op.name in ("X_ERROR", "Z_ERROR") and len(args) == 1 and math.isclose(args[0], m, rel_tol=1e-5):   # .stim keeps 6 digits
            pending |= {t.value for t in op.targets_copy()}
            continue
        if op.name in MEASURE and pending:
            run, flip = [], None
            for t in op.targets_copy():
                f = t.qubit_value in pending
                if run and f != flip:
                    out.append_operation(op.name, run, [m] if flip else args)
                    run = []
                run.append(t)
                flip = f
                pending.discard(t.qubit_value)
            out.append_operation(op.name, run, [m] if flip else args)
            continue
        out.append_operation(op.name, op.targets_copy(), args)
    assert not pending, f"readout flips with no later measurement on qubits {sorted(pending)[:10]}"
    return out


def inject_backlog(circuit, t_idle, t1, t2):
    """Decoder-backlog idle (T1/T2 on every qubit) just before the final measurement tail, as in the July driver"""
    import stim
    px = 0.25 * (1 - math.exp(-t_idle / t1))
    pz = (1 - math.exp(-t_idle / t2)) / 2 - (1 - math.exp(-t_idle / t1)) / 4
    skip = {"M", "MR", "MX", "MZ", "MY", "MRX", "MRY", "MRZ", "MPP", "DETECTOR", "OBSERVABLE_INCLUDE",
            "SHIFT_COORDS", "TICK", "QUBIT_COORDS", "X_ERROR", "Z_ERROR", "DEPOLARIZE1", "PAULI_CHANNEL_1"}
    flat = circuit.flattened()
    split = len(flat)
    for i in range(len(flat) - 1, -1, -1):
        if flat[i].name in skip:
            split = i
            continue
        break
    delay = stim.Circuit()
    delay.append_operation("PAULI_CHANNEL_1", list(range(circuit.num_qubits)), [px, px, pz])
    return flat[:split] + delay + flat[split:]


def run(job):
    sys.path.insert(0, os.getcwd())
    try:
        from eccentric.decoders import decode
        from validation.run_job import decode_adaptively
        t0 = time.time()
        circuit, meas = build(job)
        built = time.time() - t0
        seed = int(hashlib.sha256(job["id"].encode()).hexdigest()[:8], 16) % 10_000_000
        spec = dict(target_errors=job.get("target_errors", TARGET_ERRORS), max_shots=job.get("max_shots", MAX_SHOTS[job["decoder"]]),
                    time_budget=job.get("time_budget", TIME_BUDGET), first_batch=100, max_batch=20_000, seed_offset=seed)
        res = decode_adaptively(spec, lambda n: decode(job["code"], circuit, n, job["decoder"], "native", "real_oraqle",
                                                       distance=job["distance"]))
        swaps = sum(len(i.targets_copy()) // 2 for i in circuit.flattened() if i.name == "SWAP")
        return {**job, **res, "measure_error": meas, "seconds_build": built, "qubits": circuit.num_qubits,
                "detectors": circuit.num_detectors, "observables": circuit.num_observables, "swaps": swaps,
                "host": os.uname().nodename, "finished": time.strftime("%F %T")}
    except Exception as e:
        return {**job, "failed": True, "error": f"{type(e).__name__}: {e}"[:400], "trace": traceback.format_exc()[-1500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="*", default=["noise", "disc", "cnot"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="a few cheap jobs with small budgets")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job from i (shards share --out)")
    ap.add_argument("--ids", help="file with one job id per line: run only these (a top-up of weak points)")
    ap.add_argument("--max-shots", type=float, help="shot cap for every job (default MAX_SHOTS per decoder)")
    ap.add_argument("--time-budget", type=float, help="seconds per job (default TIME_BUDGET)")
    ap.add_argument("--plan", help="JSON lines {id, shots, chunks}: run each listed job as `chunks` independently seeded "
                    "sub-jobs (id#c<k>) of a FIXED shot count (no early stop, so the pooled rate is unbiased)")
    a = ap.parse_args()
    todo = jobs(a.sets)
    if a.quick:
        pick = lambda j: j["T"] == 600 and j["distance"] in (3, 5, 9, 12) and j["model"] in ("heron_cnn", "decoherence_only") \
            and j["disc"] == "MCMit-CNN"
        todo = [dict(j, target_errors=20, max_shots=20_000, time_budget=120) for j in todo if pick(j)]
    if a.ids:
        ids = {l.strip() for l in open(a.ids) if l.strip()}
        todo = [j for j in todo if j["id"] in ids]
    if a.plan:
        plan = {p["id"]: p for p in map(json.loads, open(a.plan))}
        sub = []
        for j in todo:
            p = plan.get(j["id"])
            if p:
                n = -(-int(p["shots"]) // int(p["chunks"]))
                sub += [dict(j, id=f'{j["id"]}#c{k}', base_id=j["id"], max_shots=n, target_errors=10 ** 9,
                             time_budget=a.time_budget or 6 * 3600) for k in range(int(p["chunks"]))]
        todo = sub
    if a.max_shots:
        todo = [dict(j, max_shots=int(a.max_shots)) for j in todo]
    if a.time_budget:
        todo = [dict(j, time_budget=a.time_budget) for j in todo]
    os.makedirs(a.out, exist_ok=True)
    i, n = map(int, a.shard.split("/"))
    # one file per shard (hosts appending to one file over NFS can interleave); cat results*.jsonl for compare_v11.py
    path = os.path.join(a.out, "results.jsonl" if n == 1 else f"results.{i}.jsonl")
    done = set()
    for p in glob.glob(os.path.join(a.out, "results*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if not r.get("failed"):
                done.add(r["id"])
    todo = [j for k, j in enumerate(todo) if k % n == i and j["id"] not in done]
    print(f"{len(todo)} jobs to run ({len(done)} done) with {a.workers} workers", flush=True)
    if a.list:
        for j in todo:
            print(j["id"])
        return
    # Not multiprocessing.Pool: its workers are daemonic, and tqec (ls_cnot) starts processes of its own.
    # No max_tasks_per_child: on Python 3.11 retired workers are not replaced once all jobs are submitted
    # (the pool shrank from 60 to 2 workers).
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool, \
            open(path, "a") as f:
        futures = [pool.submit(run, j) for j in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            tag = "FAILED " + r["error"] if r.get("failed") else f"LER {r['logical_error_rate']:.3g} ({r['errors']}/{r['shots']})"
            print(f"[{i}/{len(todo)}] {r['id']}: {tag}", flush=True)


if __name__ == "__main__":
    main()
