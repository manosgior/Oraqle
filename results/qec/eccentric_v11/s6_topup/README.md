# §6 colour-code top-up (ECCentric 1.1, fixed-shot chunks)

`plan.jsonl`: the 95 weak colour points and their chunk counts (32 each), run with
`run_oraqle_ecc11.py --plan` (shards 0-15, `raw/results.*.jsonl`); the chunks shards 0-6 had not started were
reassigned to idle hosts (`raw/steal_*.jsonl`, same chunk ids and seeds, so re-run duplicates are identical).

`results_pooled.jsonl` = `../s6/results.jsonl` with every topped-up point replaced by its pooled chunks:

    python qec/eccentric_v11/pool_topup.py results/qec/eccentric_v11/s6/results.jsonl OUT.jsonl \
        results/qec/eccentric_v11/s6_topup/raw/*.jsonl

`csv/` and the paper figures: `python qec/eccentric_v11/plot_s6_v11.py results_pooled.jsonl csv FIGDIR`.
