"""Per-qubit readout fidelity of the six discriminators (paper Table tab:fidelity), Q1..Q5.

measure_error(model, T) = 1 - geomean(Q1, Q3, Q4, Q5): Q2 is excluded (hardware wall), as in
the earlier lattice-sim runs (MCMit/lattice-sim/compare_readout_artifact.py).
"""
import math

DURATIONS = [200, 400, 600, 800, 1000]

FIDELITY = {
    "Baseline FNN": {1000: (0.968, 0.749, 0.937, 0.945, 0.969), 800: (0.965, 0.741, 0.936, 0.943, 0.969),
                     600: (0.953, 0.730, 0.933, 0.936, 0.969), 400: (0.915, 0.705, 0.923, 0.910, 0.958),
                     200: (0.784, 0.648, 0.866, 0.777, 0.774)},
    "HERQULES": {1000: (0.969, 0.740, 0.924, 0.944, 0.970), 800: (0.964, 0.733, 0.923, 0.940, 0.969),
                 600: (0.950, 0.720, 0.922, 0.932, 0.969), 400: (0.906, 0.695, 0.917, 0.899, 0.945),
                 200: (0.751, 0.513, 0.835, 0.737, 0.720)},
    "QubiCML": {1000: (0.967, 0.732, 0.894, 0.938, 0.956), 800: (0.963, 0.725, 0.903, 0.938, 0.963),
                600: (0.947, 0.715, 0.912, 0.930, 0.966), 400: (0.899, 0.693, 0.915, 0.896, 0.944),
                200: (0.753, 0.635, 0.840, 0.747, 0.729)},
    "KLiNQ": {1000: (0.968, 0.744, 0.926, 0.933, 0.956), 800: (0.964, 0.737, 0.926, 0.933, 0.961),
              600: (0.952, 0.725, 0.928, 0.925, 0.966), 400: (0.914, 0.703, 0.926, 0.901, 0.957),
              200: (0.783, 0.647, 0.866, 0.775, 0.773)},
    "MCMit-T": {1000: (0.969, 0.749, 0.941, 0.946, 0.970), 800: (0.966, 0.743, 0.941, 0.944, 0.970),
                600: (0.953, 0.730, 0.938, 0.937, 0.970), 400: (0.915, 0.706, 0.929, 0.909, 0.958),
                200: (0.784, 0.648, 0.866, 0.777, 0.775)},
    "MCMit-CNN": {1000: (0.970, 0.746, 0.942, 0.947, 0.970), 800: (0.965, 0.737, 0.941, 0.944, 0.970),
                  600: (0.953, 0.725, 0.938, 0.937, 0.970), 400: (0.907, 0.697, 0.926, 0.901, 0.951),
                  200: (0.782, 0.646, 0.864, 0.774, 0.770)},
}

# FPGA inference latency per model, ns (paper Table tab:fpga_resources); None = does not fit
LATENCY_NS = {"QubiCML": 38, "HERQULES": 38, "MCMit-CNN": 74, "KLiNQ": 42, "Baseline FNN": None, "MCMit-T": None}

# Alternative latency sets for system_cost.py --latency (the paper uses "hls" = LATENCY_NS).
# "hls" is C-synthesis of the NN core alone at 2 ns: no front-end, no decode, no output beat, not routed.
# The "v80-*" sets are quecto-readout board targets on the AMD Alveo V80 (the card Micro Blossom's latency is for):
# cycles from the last input beat of a 1 us Lienhard window to the output beat carrying bit, confidence and leak flag,
# times the signed-off run clock; the front-end streams with the window (S = 2 samples per beat, keeps up with
# 500 MS/s), RTL co-simulation bit-exact against the reference model and confirming the schedule ("verified" by
# `qro contract`), Vivado 2025.1. Baked: NN weights in the bitstream; loadable: NN weights are CSRs, so a daily
# retrain is a register write. Sources (quecto-readout, cluster 2026-11-19..22):
#   QubiCML   build_lienhard/qubicml       16 bit  baked 30 x 2.45   loadable 28 x 2.40
#   HERQULES  synth/cnnlat/herq8 (int8, flattened core)  baked 30 x 2.50
#             build_lienhard8/herqules (int8)            loadable 32 x 2.90
#   KLiNQ     build_lienhard/klinq         16 bit  baked 35 x 3.10   loadable 33 x 2.70
#   MCMit-CNN build_cnn/cnn (int8): quecto-readout's `cnn`, the MCMit-CNN with its first convolution moved into the
#             front-end; baked 23 x 3.00, loadable 24 x 3.30. Its fidelity is at least MCMit-CNN's at 1000 ns
#             (0.9103 vs 0.9104 F5Q, both Lienhard) but it has not been trained at shorter lengths: FIDELITY keeps
#             the MCMit-CNN values.
LATENCY_SETS = {
    "hls": LATENCY_NS,
    "v80-baked": {"QubiCML": 73.5, "HERQULES": 75.0, "MCMit-CNN": 69.0, "KLiNQ": 108.5,
                  "Baseline FNN": None, "MCMit-T": None},
    "v80-loadable": {"QubiCML": 67.2, "HERQULES": 92.8, "MCMit-CNN": 79.2, "KLiNQ": 89.1,
                     "Baseline FNN": None, "MCMit-T": None},
}


def measure_error(model, T):
    q1, _, q3, q4, q5 = FIDELITY[model][T]
    return 1.0 - math.prod((q1, q3, q4, q5)) ** 0.25
