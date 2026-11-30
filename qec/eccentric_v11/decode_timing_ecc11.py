"""system/decode_timing.py on ECCentric 1.1's circuits (run_sys_ecc11.py: ls_merge, native layout, readout as a
record flip), same output schema, so analyze.py / system_cost.py read it unchanged. Rounds and circuit_ns are
ECCentric's (3d rounds, T + 336 ns each). Run one process per core, pinned with taskset, on an idle machine.

usage (ECCentric 1.1 environment, repository root):
  python decode_timing_ecc11.py --d 9 --circuits OUT_DIR --out decode_timing_d9.jsonl [--shots 20000] [--T ...]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_oraqle_ecc11 as E   # noqa: E402
import run_sys_ecc11 as S      # noqa: E402


def main():
    import pymatching
    import stim
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--circuits", required=True, help="run_sys_ecc11.py --out directory (circuits/ cache)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots", type=int, default=20_000)
    ap.add_argument("--model", default="MCMit-CNN")
    ap.add_argument("--T", type=int, nargs="*", default=E.LENGTHS)
    a = ap.parse_args()
    S.init(a.circuits)
    for T in a.T:
        p = E.measure_error(a.model, T)
        path, _ = S.build_one(("x", a.d, T, p, "x"))
        c = stim.Circuit.from_file(path)
        m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True))
        det, obs = c.compile_detector_sampler(seed=a.d * 1000 + T).sample(a.shots, separate_observables=True)
        events = det.sum(axis=1)
        lat = np.empty(a.shots)
        for i in range(a.shots):
            t0 = time.perf_counter_ns()
            m.decode(det[i])
            lat[i] = time.perf_counter_ns() - t0
        packed = np.packbits(det, axis=1, bitorder="little")
        t0 = time.perf_counter()
        m.decode_batch(packed, bit_packed_shots=True)
        batch_ns = (time.perf_counter() - t0) / a.shots * 1e9
        rounds = S.num_rounds_of(a.d)
        r = dict(d=a.d, T=T, p=p, model=a.model, preset="ibm_boston_ecc11", simulator="eccentric-1.1", shots=a.shots,
                 rounds=rounds, circuit_ns=rounds * (T + 336), detectors=c.num_detectors,
                 events_per_round=float(events.mean() / rounds),
                 single_median_ns=float(np.median(lat)), single_p99_ns=float(np.percentile(lat, 99)),
                 single_mean_ns=float(lat.mean()), batch_ns_per_shot=batch_ns,
                 batch_ns_per_round=batch_ns / rounds, single_median_ns_per_round=float(np.median(lat)) / rounds,
                 host=os.uname().nodename)
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
