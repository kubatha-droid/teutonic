# Session primer — per-shard loss matrix, April 23 2026

## What we measured
Mean per-sequence NLL on 20 deterministic shards of Teutonic-III v2, 5000 seqs × 2048 tokens each, BOS-prepended, for three models:
- **King** `seed429/Teutonic-III-9` @ `b6bab46` — **2.9395** ± 0.006
- **gemma-4-E4B** (8B dense) — **2.4729** ± 0.008 (−0.47 nats vs king, wins 100% of shards)
- **gemma-4-26B-A4B** (26B MoE, 4B active) — **2.3128** ± 0.007 (−0.63 nats vs king, wins 100%)

**Recommended teacher for distillation: gemma-4-26B-A4B.** Output at `/root/teutonic/shard_loss_matrix.json`.

## Sanity gates
- King mean 2.9395 is within 0.0053 nats of validator's `eval-0282` (2.9342) — forward path validated against the validator's own math.
- Both teachers below king on all 20 shards.

## Critical gotcha uncovered: **BOS dependency**
Gemma 4 base pretrained models **require `<bos>` (id 2) prepended**. Without it, E4B loss jumps from 2.46 → 3.46 (+1 full nat). King is BOS-insensitive (Δ 0.005) because its SN3 fine-tuning trained without BOS. Future teacher/student evals MUST include BOS for Gemma-4 family.

## Operational gotcha uncovered: **NCCL `all_gather_object` watchdog**
When ranks finish at different wall-clock times (2-shard vs 3-shard ranks differed by ~7 min), the default 600s NCCL watchdog can fire during the final `all_gather_object`. Mitigations for future runs: bump `timeout` in `init_process_group`, or replace the gather with file-based merge (rank 0 reads per-rank JSON snapshots — we already write them as insurance).

## Key files committed to `main-run-prereqs` branch
- `scripts/measure_per_shard_loss.py` (`c9f3c59` — BOS-prepend version)
- `scripts/bos_probe.py` (2-variant E4B/king probe)
- `scripts/complete_a4b.py` + `scripts/finalize_matrix.py` (`cc5a135` — recovery tooling)

## Tokenizer note from earlier in session
Teutonic-III (v2) dataset is **English-only** (~99.8%) CCNet-derived web text — not multilingual CulturaX despite naming. All 4 old shards + spot-checked new-tail shard 1950 share the same English/boilerplate signature. Teutonic-III and gemma-4-E4B tokenizers have 6,207 differing ids all in the special-token slot range; regular text encoding is identical, so shards are safe to feed through either model.
