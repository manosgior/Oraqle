"""§7 (system_bottleneck) logical-error sweeps on ECCentric 1.1, in the schema of system/sweep_ler.py, so the unchanged
analysis chain (system/analyze.py -> system_cost.py -> plot_readout_bottleneck.py) runs on them.

lattice-sim (§7 as published): two rotated surface-code patches, d+1 rounds of memory then d+1 rounds merged.
ECCentric 1.1 here: ls_merge (tqec: two patches, ZZ merge, every block d rounds), `native` backend (no SWAPs),
the ibm_boston noise of run_oraqle_ecc11.py (SX/CZ 1.637e-4 / 1.191e-3, 32 / 68 ns, T1/T2 284.95/322.68 us,
idle multiplier 1, waiting qubits decohere) with readout flip p and readout length T on every measurement.
Decoding: PyMatching on the decomposed error model (as ECCentric 1.1's mwpm), bit-packed, single thread.

Sets: disc (each discriminator's (T, p) at the five durations, system/discriminators.py) and grid
(T 200..1000 ns x P_GRID), distances 3..13.

usage (ECCentric 1.1 environment, repository root):
  python run_sys_ecc11.py --set disc --out DIR [--workers N] [--shard i/n] [--target-fails 300] [--quick]
Phase 1 builds every noisy circuit once into DIR/circuits/ (shared across shards and sets), phase 2 decodes chunks and
appends to DIR/ler_<set>.jsonl (shard i writes ler_<set>.<i>.jsonl; cat them for analyze.py).
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_oraqle_ecc11 as E   # sets the one-thread / no-Qiskit-pool environment

T_GRID = list(range(200, 1001, 100))
P_GRID = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15, 0.20]
DISTANCES = [3, 5, 7, 9, 11, 13]
SHOT_CAP = {3: 4e6, 5: 4e6, 7: 3e6, 9: 2e6, 11: 1.5e6, 13: 1e6, 15: 8e5}
CHUNKS = {3: 1, 5: 1, 7: 2, 9: 4, 11: 8, 13: 12, 15: 16}
DISCS = ["Baseline FNN", "HERQULES", "QubiCML", "KLiNQ", "MCMit-T", "MCMit-CNN"]   # §7's six (no linear threshold)
CODE = "ls_merge"


def points(sets, distances):
    out = []
    if "grid" in sets:
        out += [("grid", d, T, p, "grid") for d, T, p in itertools.product(distances, T_GRID, P_GRID)]
    if "disc" in sets:
        out += [("disc", d, T, E.measure_error(m, T), m) for d, m, T in itertools.product(distances, DISCS, E.LENGTHS)]
    return out


def key(d, T, p):
    return f"{CODE}_d{d}_T{T}_p{p:.9f}"


def num_rounds_of(d):
    """Syndrome rounds of ls_merge at distance d (3 blocks of d rounds)"""
    from eccentric.codes import num_rounds
    return num_rounds(CODE, d)


def build_one(pt):
    _, d, T, p, _ = pt
    import stim
    path = os.path.join(OUT, "circuits", key(d, T, p) + ".stim")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    job = dict(code=CODE, distance=d, model="heron_cnn", disc=None, T=T, p=p, decoder="mwpm")
    circuit, _ = E.build(job)
    circuit.to_file(path + f".{os.getpid()}.tmp")
    os.replace(path + f".{os.getpid()}.tmp", path)
    return path, time.time() - t0


_cache = {}


def decode_one(job):
    set_, d, T, p, label, chunk, cap, target = job
    import numpy as np
    import pymatching
    import stim
    from eccentric.codes import num_rounds
    k = key(d, T, p)
    if k not in _cache:
        _cache.clear()
        c = stim.Circuit.from_file(os.path.join(OUT, "circuits", k + ".stim"))
        dem = c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
        _cache[k] = (c, pymatching.Matching.from_detector_error_model(dem))
    c, m = _cache[k]
    sampler = c.compile_detector_sampler(seed=zlib.crc32(repr((CODE, d, T, round(p, 9), chunk)).encode()))
    shots = fails = 0
    dec_s = 0.0
    batch = 2_000
    while fails < target and shots < cap:
        det, obs = sampler.sample(batch, separate_observables=True, bit_packed=True)
        t0 = time.perf_counter()
        pred = m.decode_batch(det, bit_packed_shots=True, bit_packed_predictions=True)
        dec_s += time.perf_counter() - t0
        fails += int(np.sum(np.any(pred != obs, axis=1)))
        shots += batch
        if fails > 0.4 * shots:                        # above threshold: one batch is enough
            break
        batch = min(batch * 2, 100_000)
    rounds = num_rounds(CODE, d)
    preset = "ibm_boston_ecc11" if E.IDLE_MUL == 1 else f"ibm_boston_ecc11_idle{E.IDLE_MUL:g}"
    return dict(d=d, T=T, p=p, preset=preset, idle_mul=E.IDLE_MUL, label=label, chunk=chunk, shots=shots, fails=fails,
                circuit_ns=rounds * (T + 336), rounds=rounds, detectors=c.num_detectors, qubits=c.num_qubits,
                decode_us_per_shot=dec_s / shots * 1e6, simulator="eccentric-1.1", code=CODE, host=os.uname().nodename)


def init(out):
    global OUT
    OUT = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["grid", "disc"], nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--distances", type=int, nargs="*", default=DISTANCES)
    ap.add_argument("--target-fails", type=int, default=300)
    ap.add_argument("--cap-scale", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    os.makedirs(os.path.join(a.out, "circuits"), exist_ok=True)
    init(a.out)
    pts = points(a.set, a.distances)
    mine = [pt for j, pt in enumerate(sorted(pts, key=lambda q: (-q[1], q[2], q[3]))) if j % n == i]
    ctx = mp.get_context("spawn")

    # Phase 1: circuits (largest first)
    todo = [pt for pt in mine if not os.path.exists(os.path.join(a.out, "circuits", key(pt[1], pt[2], pt[3]) + ".stim"))]
    print(f"shard {i}/{n}: {len(mine)} points, {len(todo)} circuits to build", flush=True)
    with ctx.Pool(a.workers, initializer=init, initargs=(a.out,), maxtasksperchild=20) as pool:
        for j, (path, s) in enumerate(pool.imap_unordered(build_one, todo), 1):
            if j % 20 == 0 or j == len(todo):
                print(f"  built {j}/{len(todo)} ({s:.0f}s) {os.path.basename(path)}", flush=True)

    # Phase 2: decode chunks
    for set_ in a.set:
        path = os.path.join(a.out, f"ler_{set_}.{i}.jsonl")
        done = set()
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                done.add((r["d"], r["T"], round(r["p"], 9), r["label"], r["chunk"]))
        jobs = []
        for s_, d, T, p, label in mine:
            if s_ != set_:
                continue
            k = CHUNKS[d]
            cap = SHOT_CAP[d] * a.cap_scale / (1000 if a.quick else 1)
            for ch in range(k):
                if (d, T, round(p, 9), label, ch) not in done:
                    jobs.append((set_, d, T, p, label, ch, int(cap / k), -(-a.target_fails // k)))
        jobs.sort(key=lambda j: (-j[1], j[2], j[3]))
        print(f"{set_}: {len(jobs)} decode jobs", flush=True)
        t0 = time.time()
        with ctx.Pool(a.workers, initializer=init, initargs=(a.out,), maxtasksperchild=50) as pool, open(path, "a") as f:
            for j, r in enumerate(pool.imap(decode_one, jobs, chunksize=1), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                if j % 25 == 0 or j == len(jobs):
                    print(f"[{time.time() - t0:7.0f}s] {j}/{len(jobs)} d={r['d']} T={r['T']} p={r['p']:.4f} {r['label']}: "
                          f"{r['fails']}/{r['shots']}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
