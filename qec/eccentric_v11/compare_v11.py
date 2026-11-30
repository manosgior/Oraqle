"""Compare the ECCentric 1.1 re-run (results.jsonl from run_oraqle_ecc11.py) with the paper's July CSVs
(results/qec/experiment_results, ECCentric @da7164c) and lattice-sim (artifact_readout_ler_cnn_complete.csv).

usage: python compare_v11.py results.jsonl [--old results/qec]
"""
import argparse
import csv
import json
import os
from collections import defaultdict

T_ALL = [200, 400, 600, 800, 1000]
OLD_MODEL = {"heron_cnn": ("", "heron_cnn"), "readout_decoherence": ("", "readout_decoherence"),
             "decoherence_only": ("", "decoherence_only"), "futuristic": ("_futuristic", "heron_cnn_futuristic"),
             "highfid": ("_highfid", "heron_highfid"), "boston_lowt": ("_boston_lowt_backlog", "boston_lowt"),
             "futuristic_fixedreadout": ("_futuristic_fixedreadout", "futuristic_fixedreadout")}


def load_new(path):
    new = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("failed") or r.get("logical_error_rate") is None:
            continue
        new[(r["set"], r["code"], r["distance"], r["model"], r["disc"], r["T"])] = r
    return new


def load_old(root):
    er = os.path.join(root, "experiment_results")
    old = {}
    for model, (suffix, name) in OLD_MODEL.items():
        p = os.path.join(er, "noise_models", f"ler_noise_models{suffix}.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                if r["noise_model"] == name:
                    old[("noise", r["code"], int(r["distance"]), model, "MCMit-CNN", int(r["readout_ns"]))] = float(r["logical_error_rate"])
    for d in (5, 12):
        p = os.path.join(er, "discriminators", f"ler_discriminators_d{d}.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                old[("disc", r["code"], d, "heron_cnn", r["discriminator"], int(r["readout_ns"]))] = float(r["logical_error_rate"])
    p = os.path.join(er, "readout_compare", "eccentric_readout_ler_cnn.csv")
    for r in csv.DictReader(open(p)):
        m = "heron_cnn" if r["noise_model"] == "current" else "futuristic"
        old[("cnot", "ls_cnot", int(r["distance"]), m, "MCMit-CNN", int(r["readout_ns"]))] = float(r["logical_error_rate"])
    lat = {}
    for r in csv.DictReader(open(os.path.join(root, "artifact_readout_ler_cnn_complete.csv"))):
        m = "heron_cnn" if r["noise_model"] == "current" else "futuristic"
        lat[(int(r["distance"]), m, int(r["readout_ns"]))] = float(r["logical_error_rate"])
    return old, lat


def fmt(x):
    return "    -   " if x is None else f"{x:8.2e}"


def ler(new, key):
    r = new.get(key)
    return None if r is None else r["logical_error_rate"]


def table(title, rows):
    print(f"\n### {title}")
    for row in rows:
        print("  " + row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--old", default=os.path.join(os.path.dirname(__file__), "..", "..", "results", "qec"))
    a = ap.parse_args()
    new = load_new(a.results)
    old, lat = load_old(a.old)
    print(f"{len(new)} new results")

    # 1. Threshold behaviour: LER vs d at 600 ns, current noise (heron_cnn), new vs old
    rows = []
    for code in ("surface", "hh", "color", "bacon"):
        for T in (400, 600, 1000):
            n = [ler(new, ("noise", code, d, "heron_cnn", "MCMit-CNN", T)) for d in (5, 7, 9, 11, 13)]
            o = [old.get(("noise", code, d, "heron_cnn", "MCMit-CNN", T)) for d in (5, 7, 9, 11, 13)]
            rows.append(f"{code:8s} {T:5d} ns  new " + " ".join(fmt(x) for x in n) + "   | old " + " ".join(fmt(x) for x in o))
    for code, d in (("gross", 12), ("steane", 9)):
        n = [ler(new, ("noise", code, d, "heron_cnn", "MCMit-CNN", T)) for T in T_ALL]
        o = [old.get(("noise", code, d, "heron_cnn", "MCMit-CNN", T)) for T in T_ALL]
        rows.append(f"{code:8s} d={d} T=200..1000  new " + " ".join(fmt(x) for x in n) + "   | old " + " ".join(fmt(x) for x in o))
    table("Current noise (Heron + CNN readout), LER at d = 5 7 9 11 13", rows)

    # 2. §6.1: duration swing and discriminator spread, small vs large d
    rows = []
    for code in ("surface", "color", "hh", "bacon"):
        for dn, do in ((5, 5), (13, 12)):
            def swing(src, d):
                v = [src(d, "MCMit-CNN", T) for T in T_ALL]
                v = [x for x in v if x]
                return (max(v) / min(v) - 1) * 100 if len(v) == len(T_ALL) and min(v) > 0 else None

            def spread(src, d, T):
                v = [src(d, disc, T) for disc in ("Linear Threshold", "Baseline FNN", "HERQULES", "QubiCML", "KLiNQ", "MCMit-T", "MCMit-CNN")]
                v = [x for x in v if x is not None]
                return (max(v) / min(v) - 1) * 100 if len(v) >= 6 and min(v) > 0 else None
            sn = lambda d, disc, T: ler(new, ("disc", code, d, "heron_cnn", disc, T))
            so = lambda d, disc, T: old.get(("disc", code, d, "heron_cnn", disc, T)) or (
                old.get(("noise", code, d, "heron_cnn", "MCMit-CNN", T)) if disc == "MCMit-CNN" else None)
            best_T = min(T_ALL, key=lambda T: sn(dn, "MCMit-CNN", T) or 9)
            f = lambda x: "   -  " if x is None else f"{x:6.0f}%"
            rows.append(f"{code:8s} d={dn:2d} (old d={do:2d})  duration swing new {f(swing(sn, dn))} old {f(swing(so, do))}   "
                        f"discriminator spread @{best_T} ns new {f(spread(sn, dn, best_T))} old {f(spread(so, do, best_T))}   "
                        f"CNN LER(T) new " + " ".join(fmt(sn(dn, 'MCMit-CNN', T)) for T in T_ALL))
    table("§6.1: duration swing (max/min over T, CNN) and discriminator spread (max/min over 7)", rows)

    # 3. §6.2/6.3: optimum readout length per model and code (d = 5 and 13)
    rows = []
    for model in ("heron_cnn", "readout_decoherence", "decoherence_only", "boston_lowt", "highfid", "futuristic", "futuristic_fixedreadout"):
        for code, d in (("surface", 5), ("surface", 13), ("hh", 13), ("color", 13), ("bacon", 5), ("gross", 12), ("steane", 9)):
            n = [ler(new, ("noise", code, d, model, "MCMit-CNN", T)) for T in T_ALL]
            o = [old.get(("noise", code, d, model, "MCMit-CNN", T)) for T in T_ALL]
            argmin = lambda v: T_ALL[min(range(5), key=lambda i: v[i] if v[i] is not None else 9)] if any(v) else None
            rows.append(f"{model:24s} {code:7s} d={d:2d}  new " + " ".join(fmt(x) for x in n) + f"  opt {argmin(n)}"
                        f"   | old " + " ".join(fmt(x) for x in o) + f"  opt {argmin(o)}")
    table("Noise models: LER at T = 200..1000 ns", rows)

    # 4. Appendix: lattice-surgery CNOT, new ECCentric vs old ECCentric vs lattice-sim
    rows = []
    for model in ("heron_cnn", "futuristic"):
        for d in (3, 5, 7, 9, 11, 13):
            n = [ler(new, ("cnot", "ls_cnot", d, model, "MCMit-CNN", T)) for T in T_ALL]
            o = [old.get(("cnot", "ls_cnot", d, model, "MCMit-CNN", T)) for T in T_ALL]
            l = [lat.get((d, model, T)) for T in T_ALL]
            rows.append(f"{model:10s} d={d:2d}  ECC1.1 " + " ".join(fmt(x) for x in n) + "  | ECCold " + " ".join(fmt(x) for x in o)
                        + "  | lattice-sim " + " ".join(fmt(x) for x in l))
    table("Lattice-surgery CNOT, LER at T = 200..1000 ns", rows)


if __name__ == "__main__":
    main()
