"""Rewrite cached ECCentric circuits (run_sys_ecc11.py's <out>/circuits/*.stim) with the readout flip as a record flip
(run_oraqle_ecc11.readout_as_record_flip), so the §7 sweeps need not rebuild them. The flip probability is the p in the
file name (ls_merge_d{d}_T{T}_p{p:.9f}.stim).

usage: python fix_cached_circuits.py SRC_DIR DST_DIR [--workers N]
"""
import argparse
import multiprocessing as mp
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def fix(args):
    src, dst = args
    import stim
    from run_oraqle_ecc11 import readout_as_record_flip
    if os.path.exists(dst):
        return dst, "exists"
    p = float(re.search(r"_p([0-9.]+)\.stim$", src).group(1))
    c0 = stim.Circuit.from_file(src)
    c = readout_as_record_flip(c0, p)
    assert c.num_detectors == c0.num_detectors and c.num_measurements == c0.num_measurements
    tmp = f"{dst}.{os.getpid()}.tmp"
    c.to_file(tmp)
    os.replace(tmp, dst)
    return dst, "fixed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    jobs = [(os.path.join(a.src, f), os.path.join(a.dst, f)) for f in sorted(os.listdir(a.src)) if f.endswith(".stim")]
    jobs.sort(key=lambda j: -int(re.search(r"_d(\d+)_", j[0]).group(1)))
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for k, (dst, what) in enumerate(pool.imap_unordered(fix, jobs), 1):
            if k % 100 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} {what} {os.path.basename(dst)}", flush=True)


if __name__ == "__main__":
    main()
