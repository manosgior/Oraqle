"""Pool a fixed-shot top-up (run_oraqle_ecc11.py --plan) into the main §6 results.

Chunks are grouped by base_id (each chunk id once: a chunk re-run elsewhere has the same seed and result) and their
errors and shots summed. Every chunk has a fixed shot count, so the pooled rate is unbiased however many chunks are in,
which also makes a partial top-up usable. A pooled point replaces the original row (which stopped at a target error
count) when it has more shots; the choice depends only on shot counts, not on the observed errors.

usage: python pool_topup.py MAIN_RESULTS.jsonl OUT.jsonl TOPUP_RESULTS.jsonl...
"""
import json
import sys


def main():
    main_path, out_path, *topup = sys.argv[1:]
    chunks = {}
    for p in topup:
        for line in open(p):
            r = json.loads(line)
            if not r.get("failed") and "base_id" in r:
                chunks.setdefault(r["id"], r)
    pooled = {}
    for r in chunks.values():
        b = pooled.setdefault(r["base_id"], dict(r, id=r["base_id"], shots=0, errors=0, seconds=0.0, chunks=0))
        b["shots"] += r["shots"]
        b["errors"] += r["errors"]
        b["seconds"] += r["seconds"]
        b["chunks"] += 1
    for k in ("base_id", "max_shots", "target_errors", "time_budget", "host", "finished"):
        for b in pooled.values():
            b.pop(k, None)
    for b in pooled.values():
        b["logical_error_rate"] = b["errors"] / b["shots"]
        b["pooled_topup"] = True
    replaced = kept = 0
    with open(out_path, "w") as f:
        for line in open(main_path):
            r = json.loads(line)
            b = pooled.pop(r["id"], None)
            if b and b["shots"] > r.get("shots", 0):
                print(f"{r['id']}: {r.get('errors')}/{r.get('shots')} -> {b['errors']}/{b['shots']} ({b['chunks']} chunks)")
                r, replaced = b, replaced + 1
            elif b:
                kept += 1
            f.write(json.dumps(r) + "\n")
        for b in pooled.values():         # top-up points absent from the main run
            f.write(json.dumps(b) + "\n")
    print(f"{len(chunks)} chunks; {replaced} points replaced, {kept} kept (more shots in the main run), "
          f"{len(pooled)} added", file=sys.stderr)


if __name__ == "__main__":
    main()
