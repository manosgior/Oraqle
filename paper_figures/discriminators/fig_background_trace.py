"""Background figure (Fig. 3b): mean readout trajectories of |0> and |1> in the IQ plane.

Two phases, so the figure can be rebuilt without the raw dataset:
  * extract (needs the raw Lienhard traces): demodulate qubit 5 at its IF
    (same front-end as readout/export_traces.py: complex mix, 3rd-order 10 MHz
    Butterworth low-pass), average N_SHOTS shots per state into the mean
    trajectory, and keep N_CLOUD single shots averaged over the last 200 ns.
    Saved to results/discriminators/background_trace_q5.npz.
  * export (cheap): read the npz and write pgfplots tables
    (bg_traj0.dat, bg_traj1.dat, bg_cloud0.dat, bg_cloud1.dat) into
    <paper-root>/figures/data/, used by figures/readout_background.tex.

Data source: $ORAQLE_DATA/DRaw_C_Tr_v0-001 (labels 0 = all |0>, 16 = only Q5 in |1>),
or a per-qubit split with binary labels via BG_TRACE_FILE.

    python paper_figures/discriminators/fig_background_trace.py [--extract] [--paper-root ../oraqle-ics]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from oraqle_env import RAW_TRAIN, RESULTS  # noqa: E402

NPZ = RESULTS / "discriminators" / "background_trace_q5.npz"
FS, IF_Q5 = 500e6, -127.282e6      # sampling rate, qubit-5 intermediate frequency
N_SAMPLES = 500                    # first 1000 ns
STEP = 25                          # trajectory point every 50 ns
TAIL = 100                         # single-shot cloud: mean over the last 200 ns
N_SHOTS, N_CLOUD, SEED = 5000, 300, 0


def extract():
    import h5py
    from scipy.signal import butter, sosfilt

    src = os.environ.get("BG_TRACE_FILE")
    path, labels = (src, (0, 1)) if src else (str(RAW_TRAIN), (0, 16))
    sos = butter(3, 10e6, btype="low", fs=FS, output="sos")
    mix = np.exp(-2j * np.pi * IF_Q5 * np.arange(N_SAMPLES) / FS)
    rng = np.random.default_rng(SEED)
    out = {}
    with h5py.File(path, "r") as f:
        key = "X_train" if "X_train" in f else "X_test"
        y = f[key.replace("X", "y")][:]
        for b, lab in zip((0, 1), labels):
            idx = np.sort(rng.choice(np.flatnonzero(y == lab), N_SHOTS, replace=False))
            x = f[key][idx, :N_SAMPLES, :]
            z = sosfilt(sos, (x[..., 0] + 1j * x[..., 1]) * mix, axis=1)
            mean = z.mean(0)
            cloud = z[rng.choice(N_SHOTS, N_CLOUD, replace=False), -TAIL:].mean(1)
            out[f"traj{b}"] = np.stack([mean.real, mean.imag], 1).astype(np.float32)
            out[f"cloud{b}"] = np.stack([cloud.real, cloud.imag], 1).astype(np.float32)
    NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ, source=os.path.basename(path), **out)
    print(f"wrote {NPZ}")


def export(paper_root):
    d = np.load(NPZ)
    outdir = os.path.join(paper_root, "figures", "data")
    os.makedirs(outdir, exist_ok=True)
    for b in (0, 1):
        traj = d[f"traj{b}"][::STEP]
        traj = np.vstack([traj, d[f"traj{b}"][-1]])          # include t = 1 us exactly
        t_ns = np.append(np.arange(0, N_SAMPLES, STEP), N_SAMPLES - 1) * 1e9 / FS
        np.savetxt(os.path.join(outdir, f"bg_traj{b}.dat"), np.column_stack([t_ns, traj]),
                   fmt="%.4g", header="t_ns I Q", comments="")
        np.savetxt(os.path.join(outdir, f"bg_cloud{b}.dat"), d[f"cloud{b}"],
                   fmt="%.3f", header="I Q", comments="")
    print(f"wrote pgfplots tables to {outdir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true", help="re-extract from the raw dataset")
    ap.add_argument("--paper-root", default=os.path.join(ROOT, "..", "oraqle-ics"))
    a = ap.parse_args()
    if a.extract or not NPZ.exists():
        extract()
    export(a.paper_root)
