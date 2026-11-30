"""§7.6 (soft readout) and §7.7 (decoder choice) on ECCentric 1.1, in the schemas of system/sweep_soft.py and
system/sweep_decoders.py, so system/summarize_soft.py and system/analyze_decoders.py run on them unchanged.

Only the circuit source changes: ECCentric 1.1's ls_merge on the `native` backend with the ibm_boston noise of
run_oraqle_ecc11.py (run_sys_ecc11.py's circuits, cached in <out>/circuits). Everything else is the published code:
  soft  erasures as in sweep_soft.erased (a flagged measurement gets X_ERROR(0.5) the decoder knows about), the
        unflagged error e_u per (T, f) from results/system/soft_params.json, PATTERNS erasure patterns per point
  dec   sweep_decoders.run (mwpm_w, mwpm_c, mwpm_q16, mwpm_q4, mwpm_u on the same shots; union-find with --uf-frac),
        at the MCMit-CNN hard-readout points and the two soft points of §7.6
Rows carry ECCentric's rounds (3d: memory, merge, memory) and circuit_ns = rounds * (T + 336 ns).

usage (ECCentric 1.1 environment, repository root; --oraqle points at the Oraqle checkout for system/):
  python run_soft_dec_ecc11.py --set soft|dec --out DIR --oraqle ORAQLE [--workers N] [--shard i/n] [--quick]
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
import run_oraqle_ecc11 as E
import run_sys_ecc11 as S

DISTANCES = [3, 5, 7, 9, 11, 13]
SOFT_F = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
SOFT_PATTERNS = 8
SOFT_TARGET = 400
DEC_HARD_T = [400, 600, 800, 1000]
DEC_SOFT = [(600, 0.05), (400, 0.10)]
DEC_PATTERNS = 4
DEC_TARGET = 300
DEC_CAP = {3: 2e6, 5: 2e6, 7: 2e6, 9: 2e6, 11: 1.5e6, 13: 1.2e6}
DEC_CHUNKS = {3: 2, 5: 2, 7: 2, 9: 4, 11: 6, 13: 10}


def setup(out, oraqle):
    S.init(out)
    sys.path.insert(0, os.path.join(oraqle, "system"))
    sys.path.insert(1, oraqle)


def circuit(d, T, p):
    import stim
    path, _ = S.build_one(("x", d, T, p, "x"))
    return stim.Circuit.from_file(path)


def circuit_for(d, T, p, f, pattern):
    """sweep_decoders.circuit_for with ECCentric's circuit"""
    from sweep_soft import erased
    c = circuit(d, T, p)
    if f > 0:
        c = erased(c, f, zlib.crc32(repr((d, T, f, pattern)).encode()))
    return c, S.num_rounds_of(d) * (T + 336)


def fix(r, d, T):
    rounds = S.num_rounds_of(d)
    r.update(rounds=rounds, circuit_ns=rounds * (T + 336), preset="ibm_boston_ecc11", simulator="eccentric-1.1",
             code=S.CODE, host=os.uname().nodename)
    return r


def soft_run(job):
    import numpy as np
    import pymatching
    from sweep_soft import erased
    d, T, f, e_u, pattern, cap, target = job
    c = erased(circuit(d, T, e_u), f, zlib.crc32(repr((d, T, f, pattern)).encode()))
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True))
    sampler = c.compile_detector_sampler(seed=zlib.crc32(repr((d, T, f, pattern, "s")).encode()))
    shots = fails = 0
    batch = 2_000
    while fails < target and shots < cap:
        det, obs = sampler.sample(batch, separate_observables=True, bit_packed=True)
        pred = m.decode_batch(det, bit_packed_shots=True, bit_packed_predictions=True)
        fails += int(np.sum(np.any(pred != obs, axis=1)))
        shots += batch
        if fails > 0.4 * shots:
            break
        batch = min(batch * 2, 100_000)
    return fix(dict(d=d, T=T, f=f, p=e_u, label=f"soft_f{f:g}", pattern=pattern, chunk=pattern, shots=shots, fails=fails), d, T)


def dec_run(job):
    import sweep_decoders as D
    D.circuit_for = circuit_for           # the published run(), on ECCentric's circuit
    r = D.run(job)
    return fix(r, job[0], job[1])


def init(out, oraqle):
    setup(out, oraqle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["soft", "dec"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--oraqle", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--distances", type=int, nargs="*", default=DISTANCES)
    ap.add_argument("--uf-frac", type=float, default=0.0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    setup(a.out, a.oraqle)
    from discriminators import measure_error
    os.makedirs(os.path.join(a.out, "circuits"), exist_ok=True)
    soft = json.load(open(os.path.join(a.oraqle, "results", "system", "soft_params.json")))
    i, n = map(int, a.shard.split("/"))
    scale = 1 / 500 if a.quick else 1

    if a.set == "soft":
        jobs = []
        for T, f, d in itertools.product(sorted(soft, key=int), SOFT_F, a.distances):
            e_u = soft[T][str(f)]["e_u"]
            k = SOFT_PATTERNS if f > 0 else S.CHUNKS[d]
            for pat in range(k):
                jobs.append((d, int(T), f, e_u, pat, int(S.SHOT_CAP[d] * scale / k), -(-SOFT_TARGET // k)))
        key = lambda r: (r["d"], r["T"], r["f"], r["pattern"])
        jkey = lambda j: (j[0], j[1], j[2], j[4])
        fn = soft_run
    else:
        pts = [(T, 0.0, measure_error("MCMit-CNN", T)) for T in DEC_HARD_T] + \
              [(T, f, soft[str(T)][str(f)]["e_u"]) for T, f in DEC_SOFT]
        jobs = []
        for (T, f, p), d in itertools.product(pts, a.distances):
            k = DEC_PATTERNS if f > 0 else DEC_CHUNKS[d]
            for pat in range(k):
                jobs.append((d, T, f, p, pat, int(DEC_CAP[d] * scale / k), -(-DEC_TARGET // k), a.uf_frac))
        key = lambda r: (r["d"], r["T"], r["f"], r["pattern"])
        jkey = lambda j: (j[0], j[1], j[2], j[4])
        fn = dec_run
    jobs.sort(key=lambda j: (-j[0], j[1], j[2], j[4]))
    jobs = [j for idx, j in enumerate(jobs) if idx % n == i]
    path = os.path.join(a.out, f"ler_{'soft' if a.set == 'soft' else 'decoders'}.{i}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {key(json.loads(line)) for line in open(path)}
    jobs = [j for j in jobs if jkey(j) not in done]
    ctx = mp.get_context("spawn")

    # Circuits first (one per (d, T, p); the patterns of a point share it)
    need = sorted({(j[0], j[1], j[3]) for j in jobs}, key=lambda x: -x[0])
    need = [x for x in need if not os.path.exists(os.path.join(a.out, "circuits", S.key(*x) + ".stim"))]
    print(f"{a.set} shard {i}/{n}: {len(jobs)} jobs, {len(need)} circuits to build, {a.workers} workers", flush=True)
    with ctx.Pool(a.workers, initializer=init, initargs=(a.out, a.oraqle), maxtasksperchild=20) as pool:
        for k_, (p_, s_) in enumerate(pool.imap_unordered(S.build_one, [("x", d, T, p, "x") for d, T, p in need]), 1):
            if k_ % 20 == 0 or k_ == len(need):
                print(f"  built {k_}/{len(need)}", flush=True)
    t0 = time.time()
    with ctx.Pool(a.workers, initializer=init, initargs=(a.out, a.oraqle), maxtasksperchild=10) as pool, open(path, "a") as fo:
        for k_, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            if k_ % 20 == 0 or k_ == len(jobs):
                print(f"[{time.time() - t0:7.0f}s] {k_}/{len(jobs)} d={r['d']} T={r['T']} f={r['f']}: {r['fails']}/{r['shots']}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
