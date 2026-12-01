"""§6 figures (ler_pair_discriminators / ler_pair_noise / ler_pair_future) from the ECCentric 1.1 re-run.

1. Writes results.jsonl (run_oraqle_ecc11.py) as the July CSVs the published plot code reads (experiment_results/
   discriminators/ler_discriminators_d{5,13}.csv, noise_models/ler_noise_models*.csv, same columns and model names).
2. Draws them with qec/eccentric/plots/plot_paper_pairs.py unchanged, except the discriminator figure's right half:
   d = 13 with the four codes of the re-run (July: d = 12 with gross in place of color).

usage: python plot_s6_v11.py results.jsonl CSV_DIR FIG_DIR
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.join(HERE, "..", "eccentric", "plots")

# run_oraqle_ecc11 model -> (file suffix, July noise_model name), as compare_v11.OLD_MODEL
MODELS = {"heron_cnn": ("", "heron_cnn"), "readout_decoherence": ("", "readout_decoherence"),
          "decoherence_only": ("", "decoherence_only"), "futuristic": ("_futuristic", "heron_cnn_futuristic"),
          "highfid": ("_highfid", "heron_highfid"), "boston_lowt": ("_boston_lowt_backlog", "boston_lowt"),
          "futuristic_fixedreadout": ("_futuristic_fixedreadout", "futuristic_fixedreadout")}
NOISE_COLS = ["code", "distance", "noise_model", "readout_ns", "decoder", "measure_error", "num_shots",
              "logical_error_rate", "seconds"]
DISC_COLS = ["code", "distance", "discriminator", "readout_ns", "decoder", "measure_error", "num_shots",
             "logical_error_rate", "seconds"]


def write(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["code"], int(r["distance"]), r[cols[2]], int(r["readout_ns"]))))


def to_csv(results, out):
    rows = [json.loads(l) for l in open(results)]
    rows = [r for r in rows if not r.get("failed") and r.get("logical_error_rate") is not None]
    base = lambda r, **k: dict(code=r["code"], distance=r["distance"], readout_ns=r["T"], decoder=r["decoder"],
                               measure_error=r["measure_error"], num_shots=r["shots"],
                               logical_error_rate=r["logical_error_rate"], seconds=r["seconds"], **k)
    files = {}
    for r in rows:
        if r["set"] == "noise":
            suffix, name = MODELS[r["model"]]
            files.setdefault(f"noise_models/ler_noise_models{suffix}.csv", []).append(base(r, noise_model=name))
    for path, rs in files.items():
        write(os.path.join(out, path), NOISE_COLS, rs)
    for D in sorted({r["distance"] for r in rows if r["set"] == "disc"}):
        rs = [base(r, discriminator=r["disc"]) for r in rows if r["set"] == "disc" and r["distance"] == D]
        write(os.path.join(out, f"discriminators/ler_discriminators_d{D}.csv"), DISC_COLS, rs)


def main():
    results, csv_dir, fig_dir = sys.argv[1:4]
    to_csv(results, csv_dir)
    os.environ["ECC_RESULTS"] = os.path.abspath(csv_dir)
    os.environ["ECC_FIG_OUT"] = os.path.abspath(fig_dir)
    os.makedirs(fig_dir, exist_ok=True)
    sys.path.insert(0, os.path.abspath(PLOTS))
    sys.argv = [sys.argv[0], os.path.abspath(fig_dir)]
    import plot_paper_pairs as P
    PD = P.PD
    P.discriminators.__globals__["PD"].CODES_4_D12 = PD.CODES_4      # right half: the re-run's four codes
    src = P.discriminators.__code__.co_consts
    # the halves are literals in discriminators(); rebuild them through a thin copy with d = 13
    import types
    consts = tuple("d = 5" if c == "d = 5 (responsive)" else "d = 13" if c == "d = 12 (saturated)" else 13 if c == 12 else c
                   for c in src)
    P.discriminators = types.FunctionType(P.discriminators.__code__.replace(co_consts=consts), P.discriminators.__globals__)
    P.discriminators()
    NM = P.NM
    cur = P.filter_csv(f"{NM}/ler_noise_models.csv", "heron_cnn", os.path.join(P.OUT_DIR, "_heron_cnn.csv"))
    P.six_pair(cur, "Current ibm_boston noise", f"{NM}/ler_noise_models_boston_lowt_backlog.csv",
               "Low coherence + decoder backlog", "ler_pair_noise")
    P.six_pair(f"{NM}/ler_noise_models_highfid.csv", "High-fidelity readout",
               f"{NM}/ler_noise_models_futuristic.csv", "Futuristic noise", "ler_pair_future")
    # ICS version: one figure, current (left) and futuristic (right); low-coherence and high-fidelity panels in arXiv only
    P.six_pair(cur, "Current ibm_boston noise", f"{NM}/ler_noise_models_futuristic.csv", "Futuristic noise",
               "ler_pair_current_future")


if __name__ == "__main__":
    main()
