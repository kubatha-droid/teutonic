# Per-Submission Bake-off Workflow

For each submission decision at step >=3392, evaluate raw ckpt AND averaged
variant, submit the one with highest LCB. Adds ~8 min per pause (one extra
eval); gains 0.001-0.005 nats potential at 4+ ckpt windows; near-zero at
2-ckpt window (calibration value only).

## Regime windows (5B WSD-heavy run)

Peak-LR stable regime (step 1696 -> 8475, LR=2e-5):
  step_3392 ckpt: 2-ckpt avg [step_2544, step_3392]      <- FIRST BAKE-OFF
  step_5088 ckpt: 4-ckpt avg [step_2544, ..., step_5088] <- FIRST STRONG
  step_6784 ckpt: 5-ckpt avg [step_2544, ..., step_6784]
  step_8480 ckpt: 6-ckpt avg [step_2544, ..., step_8480] <- LAST PEAK-LR

Cooldown regime (step 8475 -> 16950, LR decaying):
  step_10176 ckpt: 3-ckpt avg [step_8480 (boundary), step_9328, step_10176]
                   NOTE: step_8480 is peak-LR, technically straddling -- caller
                   may exclude and use 2-ckpt [step_9328, step_10176] for purity
  step_11872 ckpt: 4-ckpt avg [step_9328, step_10176, step_11024, step_11872]
  step_13568 ckpt: 5-ckpt avg
  step_15264 ckpt: 6-ckpt avg
  step_16950 ckpt: 7-ckpt avg <- BEST POLISH (final submission)

## Constraints
- NEVER mix LR regimes (warmup vs stable vs cooldown)
- NEVER include warmup ckpts (step <1696) -- different regime
- 4+ ckpts in same regime is the literature sweet spot for SWA
- Keys/shapes validated by avg_ckpts.py (script aborts on mismatch)

## R2-on-demand workflow
Local disk rotates; R2 is primary storage for full ckpts.
For each averaging operation:
  1. Identify which ckpts are needed
  2. Check local: ls /persistent/teutonic_run/finetune_run_5b_wsd/
  3. Pull missing ones from R2 to /dev/shm (RAM-backed, 670 GB):
     /root/teutonic/.venv/bin/python3 -c "
import boto3, os, sys
s3 = boto3.client('s3',
    endpoint_url=f'https://{os.environ[\"R2_ACCOUNT_ID\"]}.r2.cloudflarestorage.com',
    aws_access_key_id=os.environ['R2_ACCESS_KEY_ID'],
    aws_secret_access_key=os.environ['R2_SECRET_ACCESS_KEY'])
key = sys.argv[1]
out = sys.argv[2]
print(f'downloading {key} -> {out}')
s3.download_file(os.environ['R2_BUCKET'], key, out)
" <r2_key> </dev/shm/extracted/<filename>.safetensors

  4. If pulled state.pt (full ckpt), extract weights to safetensors:
     python -c '
import torch
from safetensors.torch import save_file
ckpt = torch.load("/dev/shm/extracted/state_<N>.pt", map_location="cpu", weights_only=False)
sd = ckpt.get("model") or ckpt.get("model_state_dict")
clean = {k.replace("_orig_mod.","").replace("module.",""): v.contiguous()
         for k,v in sd.items()}
clean.pop("lm_head.weight", None)  # tied embeds -- strip
save_file(clean, "/dev/shm/extracted/step_<N>.safetensors")
'

  5. Run avg_ckpts.py reading from local + /dev/shm paths:
     python3 /persistent/teutonic_run/launch/avg_ckpts.py \
       --inputs <ckpt_paths...> \
       --output /dev/shm/avg_step_<N>.safetensors

  6. Eval RAW submission ckpt vs new king (already-saved submissions/):
     python eval_candidate.py \
       --candidate-ckpt /persistent/teutonic_run/finetune_run_5b_wsd/submissions/step_<N>.safetensors \
       --king-repo tech-dev-ai/Teutonic-VIII-5Gpfw1XL-cru10 \
       --num-windows 10000 \
       --eval-shards-config /root/teutonic/eval_shards.json \
       | tee /persistent/teutonic_run/logs/eval_step_<N>_raw.log

  7. Eval AVERAGED ckpt vs new king (same seed -> same shards = paired comparison):
     python eval_candidate.py \
       --candidate-ckpt /dev/shm/avg_step_<N>.safetensors \
       --king-repo tech-dev-ai/Teutonic-VIII-5Gpfw1XL-cru10 \
       --num-windows 10000 \
       --eval-shards-config /root/teutonic/eval_shards.json \
       | tee /persistent/teutonic_run/logs/eval_step_<N>_avg.log

  8. Compare LCB. Submit whichever is higher (or skip if both <0.0001).
  9. Preserve avg ckpt to /persistent + R2 (BEFORE cleanup):
     PERSIST_DIR=/persistent/teutonic_run/finetune_run_5b_wsd/bake_offs
     mkdir -p "$PERSIST_DIR"
     PERSIST_AVG=$PERSIST_DIR/avg_step_<N>_<window>.safetensors
     cp /dev/shm/avg_step_<N>.safetensors "$PERSIST_AVG"
     sha256sum "$PERSIST_AVG" | tee -a /persistent/teutonic_run/bake_offs_log.txt

     cd /persistent/teutonic_run && source .r2_env
     /root/teutonic/.venv/bin/python3 <<PYEOF
     import boto3, os, datetime
     from boto3.s3.transfer import TransferConfig
     s3 = boto3.client('s3',
         endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
         aws_access_key_id=os.environ['R2_ACCESS_KEY_ID'],
         aws_secret_access_key=os.environ['R2_SECRET_ACCESS_KEY'])
     cfg = TransferConfig(multipart_threshold=64<<20, multipart_chunksize=64<<20, max_concurrency=16)
     ts = datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')
     key = f'submissions/candidate_step_<N>_<window>_{ts}.safetensors'
     s3.upload_file('$PERSIST_AVG', os.environ['R2_BUCKET'], key, Config=cfg)
     print(f'uploaded {key}')
     PYEOF
 10. Cleanup (KEEP /persistent + R2, only delete /dev/shm working copy):
     rm -f /dev/shm/avg_step_<N>.safetensors    # keep anchors in /dev/shm/extracted/
     # DO NOT delete /persistent/.../bake_offs/*.safetensors -- needed for multi-shard re-eval

## Cost per bake-off
- Avg compute: ~2 min (8B params, fp32 accum, cpu)
- Eval raw:    ~3 min (validator-match, 10K windows)
- Eval avg:    ~3 min
- Total added vs single eval pause: ~5 min
- Total pause cost: ~13 min vs 8 min single eval

## Decision rule
- Submit whichever variant has higher LCB at alpha=0.001
- If neither LCB > 0.0001: skip submission, continue training
- If both LCB > 0.0001: submit the higher one (averaging usually wins
  past 4-ckpt window; raw can win at 2-ckpt window where averaging is noise)

## Current king (UPDATED 2026-05-01_18:18_UTC)

After our t01 submission crowned UID 40 (reign 41, 2026-05-01T18:09:20 UTC):
  king_repo:     taoism99/Teutonic-VIII-5FnnkHKa-t01
  king_revision: 8d677e0a63071c5b46becb1b01154344ea39ff81

ALL future bake-off relays use this --king-repo / --king-revision.
Strategy: keep submitting candidates that beat our own previous submissions.
Each new crowning pushes prior submissions down the rotation, but we
hold multiple slots simultaneously (rolling-5 emissions). At maximum,
5 of 5 slots = 100% emissions.

Update this section when a different miner dethrones us.

## Bake-off avg ckpt preservation (UPDATED 2026-05-01 post-t02-failure)

After EVERY bake-off, the averaged candidate MUST be preserved to durable
storage before resume cleanup, in case:
1. Multi-shard re-eval is needed (vary seed to estimate shard noise)
2. Disk crash clears /dev/shm
3. Future inspection of submitted candidate weights

Pattern:
  /persistent/teutonic_run/finetune_run_5b_wsd/bake_offs/avg_step_<N>_t<XX>.safetensors
  R2: submissions/candidate_step_<N>_t<XX>_<TS>.safetensors

Anchor pre-extractions stay in /dev/shm (fast access for next bake-off).

SHA256 hashes are logged to /persistent/teutonic_run/bake_offs_log.txt for
verification across recreation cycles. The chain-published challenger SHA
(in metadata.json) must match this hash byte-for-byte.

Backfilled 2026-05-01:
  avg_step_5087_t01.safetensors  308df446...547d9193f0 (chain reign 41 king)
  avg_step_6782_t02.safetensors  f784f376...ef62bbb73 (failed on chain — shard variance)
