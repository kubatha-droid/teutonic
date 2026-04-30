# BRANCH_STATE.md — Teutonic-VIII prep cycle

Institutional knowledge captured at the close of the prep cycle, before
production launch. This document is the operator's ground truth for
"what's settled, why, and what's still open" when reviewing the system
or debugging at 3am.

Generated: 2026-04-30 (close of Step 18).

---

## 1. Branch state

- **HEAD**: `653a793` (Step 17b — train_v1 driver wiring + dry-run subsystem validation)
- **Branch**: `teutonic-viii-prep`
- **Commits ahead of `origin/main`**: 22

### Step landing summary

| Step      | Commit     | What landed                                                                |
|-----------|-----------|-----------------------------------------------------------------------------|
| imports   | `d706f20` | training infrastructure from main-run-prereqs (cumulative state)            |
| imports   | `b5494b0` | smoke_test.py + submission_rehearsal.py from backup branch                  |
| imports   | `c847174` | watcher infrastructure from /root/teutonic-mining/                          |
| 9 fix     | `4dc753f` | restore 5 in-flight modified files from backup branch (regression repair)  |
| 14a       | `4426782` | strip leaky config keys + assert empty safetensors metadata                 |
| 14b       | `9a8b50c` | adapt Qwen3/Teutonic-VIII architecture support                              |
| 14b       | `d101802` | strip distillation paths from train_v1.py (pure-CE full-FT for VIII)        |
| 14c       | `34e6ae5` | validator gate-match assertion                                              |
| 15        | `4831747` | single-config YAML + R2 durability layer + hardware overrides               |
| 16 prep   | `7dd91cf` | pre-flight cleanup of 3 inherited eval_torch test failures                  |
| 16a       | `366899f` | training coordinator + FSM (inert)                                          |
| 16b       | `1989df4` | two-tier eval gate                                                          |
| 16c       | `298a650` | submit flow with seen-set fail-closed + restart recovery                    |
| 16d       | `370409d` | watcher infrastructure with subprocess lifecycle                            |
| 16c fixup | `17e9627` | rewire submit_flow seen-set to Hippius dashboard.json                       |
| 16e       | `177a411` | swap-decision logic with table-driven rules + anti-FT defense               |
| operator  | `d32a908` | first-submit operator gate (signal-file confirmation, persisted latch)      |
| operator  | `1671386` | cooldown trigger mode toggle (auto vs manual) for WSD scheduler             |
| 16-bridge | `1840122` | multi-candidate stockpile + HOTKEY_READY operator workflow                  |
| 16f       | `01bfa12` | background R2 uploader with 3-tier priority queue + backpressure            |
| 17a       | `98d1889` | FSM EVAL_STOCKPILED + driver integration module                             |
| 17b       | `653a793` | train_v1 driver wiring + dry-run subsystem validation                       |

### Test baseline at HEAD

- **754 tests** passing, 0 failing.
- **Sanitization**: 16/16 (test_submit_tie_fix 11 + test_submit_whitelist 5).
- **Coordinator FSM**: 12 states × 24 events = 288 pairs (68 legal + 220 illegal); 321 tests.
- All prior steps' test suites still green; no regressions introduced by later wiring.

---

## 2. Locked architectural decisions

### Architecture
- **Model**: Qwen3 8B with `vocab_size = 262144` (Gemma-3-1b-it tokenizer retained for Hippius v2 shard reuse).
- **Embedding shape**: `model.embed_tokens.weight` is `(262144, 4096)`; `tie_word_embeddings=True` (lm_head shares the matrix).
- **Cross-entropy memory**: temp buffer ~`B × 32GB` at fp32 over `V=262K`. **Avoid fp32 logit materialization in training** — Liger CE keeps the bf16 path; fp32 upcast at the loss layer would OOM at our batch shape.

### Validator math
- **bf16 softmax, no fp32 upcast**. Source citations: `eval_torch.py:422` (logits.softmax), `:464`, `:468` (paired-eval reduction).
- Our offline eval mirrors this byte-for-byte. No interpretation: same dtype, same accumulation order, same kernel.
- **0.015 LCB buffer** absorbs micro-divergence vs validator's 0.01 threshold. Threshold is the "candidate-ready trigger" surfacing to operator, not autonomous-submit decision.
- **Window count locked at N=10,000**. Source: `validator.py:41` `EVAL_N = 10_000`. Eval-runner caller MUST pass `len(token_batches) == 10_000` to `eval_gate.tier2_full_eval` so our offline LCB matches the validator's online LCB byte-for-byte. Passing 20K (the early prep-cycle assumption, since corrected) would yield tighter offline LCB than validator's, leading to false-positive candidate qualifications. `eval_gate.LOCKED_VALIDATOR_EVAL_N` is the module-level constant; `tier2_full_eval` emits a warning when N differs (does not raise — tests legitimately use smaller N for speed).

### Stack
- **FA2** v2.8.3 (Qwen3 head_dim=128 sweet spot)
- **Liger** Qwen3 (`apply_liger_kernel_to_qwen3`, liger-kernel ≥ 0.7.0)
- **torch.compile** default mode (max-autotune intentionally NOT used)
- **AdamW** unfused (`fused=False`) — **mandatory** for bf16 + tied embeddings; fused kernel applies updates to tied tensors twice with mismatched momentum state, corrupting weights. ~2-4% wall-clock penalty accepted.
- **SDPA fallback** for sm_103 if Triton incompatibility surfaces

### Schedule
- **WSD** (warmup-stable-decay): 500M warmup / 2B cooldown / 50B total tokens.
- **Cooldown mode**: `auto` default (deterministic wrap-up); `manual` available for operator-extended runs (REQUEST_COOLDOWN signal latches start point).

### Batch
- `micro_batch=2`, `grad_accum=8`, `seq_len=2048`. Effective batch 16, ~262K tokens/step at world_size=8.

### Cadence
- **Token-indexed, world-size-invariant**.
- Full checkpoint every **250M tokens** (resume-shaped).
- Submission checkpoint every **500M tokens** (bf16 weights only; consumed by separate eval-runner).

### Storage
- **Hippius public** (`s3.hippius.com/teutonic-sn3/`) for shards + `dashboard.json` (incl. seen-set reconstructed from `history[].hotkey ∪ score_window.accepted_by_hotkey`).
- **HuggingFace** (`taoism99`) for submission payloads.
- **Our R2** (separate Cloudflare account, our credentials) for checkpoints + submissions archive + logs.
- **We do NOT read unconst's validator R2** — that was Run-1 infrastructure. The 16c follow-up (`17e9627`) corrected the misconception.

### Repo pattern
- HF repo basename: `taoism99/Teutonic-VIII-{coldkey_prefix}-{suffix}`.
- **Coldkey prefixes locked**:
  - `subnet3` = `5Hg2y5E7`
  - `subnet3b` = `5FnnkHKa`

### Hotkey strategy
- **On-demand registration**, not pool-based. TAO economics (~0.5 TAO ≈ $100 per SN3 hotkey) make pool-based wasteful. Operator registers a fresh hotkey only when a candidate is worth submitting.
- **Signal format**: `wallet:hotkey[:candidate_id]` plain text in `signals/HOTKEY_READY`.

### Submission strategy
- **Multi-candidate stockpile** (up to 5 alive at any time; LRU eviction beyond).
- **Re-eval against current king** at every full-checkpoint cadence (deferred from immediate king-change to reuse the existing save+restore boundary).
- **Operator picks** via `HOTKEY_READY` signal; default = highest-LCB alive; explicit selection via `:candidate_id`.
- **Targets SN3 rolling-5 emission rotation** — multiple submissions in succession to capture multiple slots.

---

## 3. Submission sanitization invariants

The 16/16 sanitization gate is the inviolable contract for everything written to HuggingFace. Any change here requires explicit re-authorization.

### Gate components

- **`LEAKY_CONFIG_KEYS`**: stripped from `config.json` on staging:
  - `_name_or_path`
  - `_commit_hash`
  - `_attn_implementation_internal`
  - `transformers_version`
  - `auto_map`
  - `_diffusers_version`
  - `_pipeline_tag`

- **safetensors header metadata**: empty required (asserted, refuse upload otherwise).

- **`MINIMAL_README`**: hard-coded 4-line frontmatter overwrites any READMEs (no leaky training metadata).

- **`normalize_staged_tie_embedding`**: forces `tie_word_embeddings=True`; strips `lm_head.weight` if present (tied → no separate head); refuses on shape mismatch.

- **`assert_upload_safe`**: requires `tie=True`, `embed_tokens.weight` present, `lm_head` shape matches embed if present.

### Test coverage

| File                         | Tests | Coverage                                                      |
|------------------------------|-------|---------------------------------------------------------------|
| `test_submit_tie_fix.py`     | 11    | normalize + assert_upload_safe (tie/embed/shape/leaky/safetensors metadata), iris-999 regression |
| `test_submit_whitelist.py`   | 5     | canonical HF layout, leaky-file rejection, filter_staging, MINIMAL_README write+content |
| **Total**                    | **16**| Full sanitization vector matrix |

---

## 4. Signal file conventions

All under `${TEUTONIC_RUN_DIR}/signals/`. Operator drops files; driver polls + consumes (DELETE) or refuses (KEEP). REJECT-style files win on tie when both APPROVE and REJECT are present (fail-safe convention).

| Signal file                  | Module          | Purpose                                                           |
|------------------------------|-----------------|-------------------------------------------------------------------|
| `PAUSE_BEFORE_FIRST_SUBMIT`  | operator_gates  | Arms the first-submit gate at run start                           |
| `APPROVE_FIRST_SUBMIT`       | operator_gates  | One-shot; latched in `coordinator.first_submit_gate_passed`       |
| `REJECT_FIRST_SUBMIT`        | operator_gates  | Routes to `TERMINAL_ERROR`                                        |
| `APPROVE_SWAP`               | swap_decision   | Force `SWAP` regardless of computed decision                      |
| `REJECT_SWAP`                | swap_decision   | Force `CONTINUE`; wins over APPROVE on tie                        |
| `REQUEST_COOLDOWN`           | schedule        | Manual-mode cooldown latch (sticky — removing file does NOT cancel)|
| `HOTKEY_READY`               | hotkey_ready    | Operator-supplied `wallet:hotkey[:candidate_id]`                  |
| `REQUEST_STOP`               | driver          | Graceful shutdown signal (driver also installs a SIGTERM handler) |

---

## 5. Operational decisions

| Setting                         | Default        | Source / Rationale                                         |
|---------------------------------|----------------|------------------------------------------------------------|
| `swap_policy.mode`              | `manual`       | Operator-decided for upcoming run                          |
| `schedule.cooldown_mode`        | `auto`         | Deterministic run wrap-up (configs/run_template.yaml)      |
| LCB threshold                   | `0.015`        | Candidate-ready trigger; operator decides at submission    |
| Dead-candidate threshold        | `0.010`        | Re-eval below this kills the candidate (R2 deleted)        |
| Re-eval window count            | `200`          | Per-candidate paired-eval against new king                 |
| Max active candidates           | `5`            | LRU eviction beyond; matches SN3 rolling-5 emission window |
| Re-eval timing                  | next full ckpt | Deferred from immediate king-change to reuse save+restore  |

---

## 6. Open TODOs / future improvements

### FA4 watching
As of April 2026, FA4 is forward-pass-first, GQA-incomplete, requires CUDA 13. Re-evaluate when:
- (a) backward pass stable on Blackwell
- (b) GQA supported
- (c) ≥4 weeks of post-stable-release reports show training stability

Estimated re-evaluation window: late 2026.

### B300 hardware status (verified 2026-04-30)
1×B300 SXM6 AC bench session confirmed Triton bundled with `torch 2.7.1+cu128` ships a `ptxas-blackwell` that rejects `sm_103a`, breaking **all** `torch.compile` paths on B300. Native `sm_103` compile from source requires CUDA 12.9+ (12.8's nvcc rejects `-arch=sm_103`). flash-attn 2.8.3's `setup.py` hardcodes archs 80/90/100/120 (no `sm_103` branch). Pre-built flash-attn 2.8.3 wheel works on B300 via PTX-JIT for both forward and backward. **Production verdict: stay on 8×B200.** B300 reaches only 39% of B200 throughput in degraded (no-compile) mode (~13.6K tok/s/rank vs B200's ~35K with full stack).

### B300 re-bench trigger
When torch ≥ 2.8 or Triton with `sm_103a` support lands, re-run the combo matrix on 1×B300 to validate compile + Liger paths. Current stack (`torch 2.7.1+cu128` + Triton bundled) hard-fails on `sm_103a` rejection. Bench artifacts from the 2026-04-30 session preserved at `/persistent/bench-results/b300-1gpu/` on the main box. Pre-built flash-attn 2.8.3 wheel sufficient for B300 deployment (PTX-JIT covers `sm_103`); custom wheel build not required. Estimated re-evaluation window: 4-8 weeks from 2026-04-30.

### Hardware capability cache
Plan: `/persistent/hardware_capabilities/sm_<XXX>.json` to avoid repeated pre-flight probes.

### FA2 wheel build plan
- sm_100 + sm_103 fat wheel from B300 bench session (covers both Blackwell GPUs).
- sm_90 wheel built lazily on H200 first-touch if/when failover needed.

### Validator code drift watch
`origin/main` moved 9 commits past `ca7e0c3` during prep cycle. **Re-check before launch** to catch any new validator-side changes that affect our gate-match assertion.

### Pre-existing test failures
10 inherited eval_torch failures resolved in `7dd91cf` pre-flight commit. **No remaining failures** at HEAD.

### `test_parity_reload.py` deletion
Removed in Step 14b distillation strip (was EMA-coupled). Rebuild against the 3-tuple checkpoint signature if reload-parity testing becomes valuable in future.

### `generation_config.json` sanitization
Deferred per Step 14a hardening (low risk; standard fields are bounded). **Audit if king's generation_config gains custom fields** in a future cycle.

---

## 7. Run-launch readiness checklist

### Production box prep (required at launch)

- [ ] B300 bench results reviewed (or B200-only decision documented)
- [ ] 2×B200 smoke test passed (training loop runs, all subsystems initialize, submission path exercised end-to-end via mock)
- [ ] R2 credentials staged for our R2 bucket (checkpoints + submissions archive + logs destination)
- [ ] HF account (`taoism99`) authenticated via `huggingface-cli login` on production box
- [ ] Hippius shards verified accessible from production box via UNSIGNED public read
- [ ] Production box `/persistent/teutonic_run/` directory writable + signal-files directory exists
- [ ] Production launch command documented and validated via `--dry-run`

### NOT required at launch (deferred until first qualifying candidate emerges)

- [ ] TAO funding in coldkey
- [ ] Hotkey registration on subnet 3
- [ ] Bittensor wallet password caching

**Rationale**: under the multi-candidate-stockpile strategy with operator-on-demand hotkey provisioning, no submission attempt happens until the operator registers a fresh hotkey AND signals `HOTKEY_READY`. The training loop runs without any wallet state. When a candidate worth submitting emerges, operator funds TAO into the `subnet3b` coldkey, registers a hotkey on subnet 3 (or asks Claude Code to do it), then signals `HOTKEY_READY` with the `wallet:hotkey` identifier. This is the operator's job at submission time, not at launch time.

---

## 8. Run-end procedures

1. **Final checkpoint forced** via `signals/REQUEST_STOP`. Driver observes the signal between training steps and breaks the loop after the next full-checkpoint cadence (at most 250M tokens, ~30 min wall-clock at 8×B200).
2. **All R2 uploads drained** before shutdown. `R2BackgroundUploader.stop(timeout_s=300)` waits for SUBMISSION-priority items to complete; LOG/FULL_CHECKPOINT items are best-effort.
3. **Coordinator transitions cleanly to STOPPED** via `SHUTDOWN_REQUESTED` → `STOPPING` → `SHUTDOWN_COMPLETE` → `STOPPED`. Persisted snapshot is cleared on STOPPED so a subsequent launch starts fresh rather than auto-resuming a finished run.
4. **Final state snapshot preserved on disk**. Heartbeat + MORNING_REVIEW.md remain in `<out_dir>/` as the post-mortem record.
5. **Submission audit trail archived in R2**. Submitted candidates are kept indefinitely under `candidates/<run_name>/<candidate_id>/`; dead and LRU-evicted candidates were already deleted from R2 mid-run.

---

## 9. Operator-Driven Submission Workflow (Run 1, 2026-04-30 launch)

For Run 1 (50B production training, launched 2026-04-30 13:28 UTC), inline eval-runner integration was DEFERRED. Submission workflow is operator-driven via `eval_candidate.py`:

1. **Training produces submission checkpoints automatically** every 500M tokens to `<out_dir>/submissions/step_NNNNNNN.safetensors`. First submission ckpt at step 1696 (500M tokens, ~14:36 UTC).
2. **When operator wants to assess a candidate**, run on the production box (or any box with the eval stack):
   ```bash
   cd /root/teutonic
   source .venv/bin/activate
   source /persistent/teutonic_run/.r2_env  # for R2 manifest fetch
   python eval_candidate.py \
     --candidate-ckpt /persistent/teutonic_run/main_run_50b/submissions/step_NNNNNNN.safetensors \
     --king-repo iris-999/Teutonic-VIII-5GCPdbk3-v23x_r5s150_70-01
   ```
   Defaults: `--num-windows 10000` (locked validator EVAL_N), held-out shard via `eval_shards.json`, GPU partition auto-detected, alpha=0.001, threshold 0.015.
3. **Output is a verdict** with mu_hat / LCB / recommendation: `SUBMIT` (LCB ≥ 0.015), `MARGINAL` (0.012-0.015), or `DEFER` (< 0.012). Exit code mirrors recommendation (0 / 1 / 2).
4. **If candidate qualifies**, operator decides whether to submit.
5. **Submission via `submit_trained.py`** CLI (already validator-math-correct + audited 2026-04-30; auto-derives coldkey prefix from `--wallet-name`).
6. **Hotkey registration** at submission time — `subnet3b` coldkey, ~0.5 TAO. Pre-registration is intentionally avoided to conserve TAO.

### Validator seed-match notes

`eval_candidate.py`'s seed_str shape mirrors the validator's eval_server.py:407: `f"{block_hash}:{hotkey}"`. Two modes:

- **`--block-hash` + `--hotkey` provided**: byte-for-byte validator match. Use this AFTER chain reveal to verify the validator's online LCB will match expectation. Only possible post-`set_reveal_commitment`.
- **Preflight (no block_hash)**: deterministic seed from `preflight:<candidate-basename>:<king-repo>`. Different shard/windows than validator's eventual sample. Run multiple `--preflight-tag` values to bound variance. mu_hat / LCB are representative estimates, not byte-for-byte.

### Items deferred to Run 2 prep cycle

The full inline eval-runner integration (autonomous candidate stockpile during training) was deferred. Specifically (per the 2026-04-30 Phase 1 analysis):

- **G1**: `KingWatcher` class (subprocess wrapper polling Hippius dashboard.json every 30s, emits NEW_KING_DETECTED via Watcher protocol). ~150 lines.
- **G2**: `submission_eval_orchestrator.py` for multi-GPU paired-eval at submission cadence (parallel king/challenger across GPU pairs). ~250 lines, distinct shape from `reval_orchestrator.py` which handles sequential per-candidate re-eval at full-checkpoint cadence.
- **G3**: Token-batch builder for held-out shards with blake2b/PCG64 sampling matching validator math. ~100 lines (partially landed in `eval_candidate.py`'s `select_held_out_shard`).
- **G4**: DDP all-rank pause/resume coordination at submission cadence + compile-cache preservation strategy (model.to("cpu") + back, vs free-and-recompile).
- **G5**: King artifact pre-cache automation when a NEW_KING_DETECTED fires (currently manual via `huggingface_hub.snapshot_download`).
- **G6**: Validator-seed-match audit codified as a test (asserts `eval_candidate.build_seed_str` == `eval_server.py:407` literal).

### Why deferred

Estimated 9-10 hours of integration work on running production with real risk (DDP coordination, compile-cache invalidation, ~5% wall-clock overhead per submission cadence). Operator-driven workflow delivers the same submission outcome with 0 hours of integration risk: the operator runs `eval_candidate.py` whenever they care to assess a checkpoint, and the existing `submit_trained.py` CLI handles the chain commit + HF upload correctly. Total operator effort per submission: ~2 minutes (run script, read verdict, decide).

For Run 2 prep: integrate the eval-runner during the prep cycle (off the training hot-path), with the same surgical fix-then-smoke discipline that landed Run 1.

---

## 10. Run 1 Manual Workflow (2026-04-30 launch)

Run 1 operates under **de-facto manual mode** for swap decisions. After the upstream-protocol audit and Phase 1 swap-decision wiring audit (both 2026-04-30), the swap mechanism was confirmed dormant:

- **King watcher subprocess**: NOT spawned in `train_v1` (Step 17b deferred; production launch passes `watchers=None` to `driver.startup`).
- **`NEW_KING_DETECTED` events**: not fired during this run (no watcher polling Hippius).
- **`run_swap_decision`**: never called (zero call sites in `driver.py` / `train_v1.py`).
- **Anti-FT defense (`assert_king_trainable`)**: code exists in `swap_decision.py` but is dormant — only invoked from inside `run_swap_decision`.
- **Operator signals** (`APPROVE_SWAP` / `REJECT_SWAP`): ignored — no flow reads them because the swap-decision flow is never entered.
- **Training proceeds from the chosen seed** (iris-999 for Run 1 fine-tune as of 2026-04-30 16:17 UTC restart) for the full token horizon regardless of chain-king changes.

Coordinator stays in `training` state for the entire run (single `INITIALIZED` event in history, no `NEW_KING_DETECTED`).

### Operator workflow during the run

1. **Monitor chain king externally** via Hippius dashboard.json:
   ```bash
   curl https://s3.hippius.com/teutonic-sn3/dashboard.json | jq '.king'
   ```

2. **If a new king appears, manually inspect**:
   - HF config (architectures, vocab_size, tie_word_embeddings)
   - Weight norm via `eval_candidate.py` spot-check (or `AutoModel` + `tensor.abs().mean()`)
   - Trainability: if max-layer weight-norm > 100× median, treat as untrainable sniper918-class.

3. **Decision tree if new king is genuinely better**:
   - Run progress < 30% AND new-king NLL < our-trajectory projection: **consider mid-run restart from new king**.
   - Run progress 30-70%: case-by-case operator judgment.
   - Run progress > 70%: **continue**; sunk cost dominates.

4. **Mid-run restart procedure**:
   - `touch /persistent/teutonic_run/signals/REQUEST_STOP` for graceful shutdown (caveat: see latent bug below).
   - Relaunch with new `--king-repo` and `--king-revision`.
   - Adjusted schedule (shorter total tokens proportional to remaining budget).

5. **Eval new king** with `eval_candidate.py` before accepting it as paired-eval reference.

### Run 2 prep-cycle items (deferred from Run 1)

- **`KingWatcher` class** for autonomous king-change detection.
- **`run_swap_decision` wiring** into `NEW_KING_DETECTED` event handler.
- **`SWAP_PROPOSED` state + event** for operator-asked-not-auto-decided behavior (current FSM has only `SWAP_APPROVED` / `SWAP_REJECTED`, both produced by `run_swap_decision`'s auto-compute path).
- **MORNING_REVIEW.md surfacing of swap proposals** (no `swap` references in `morning_review.py`).
- **Anti-FT defense enabled in live decision path** (currently latent code in `swap_decision.assert_king_trainable`).

### Latent bug discovered during 2026-04-30 16:00 restart

`REQUEST_STOP` is observed only on rank 0 in `train_v1.py` (per Step 17b's driver-hook wiring). Rank 0 breaks the loop and enters `save_checkpoint`'s `dist.all_gather_object` collective, while ranks 1-7 continue into the next training step. The ranks deadlock at different collectives (rank 0 in CPU `all_gather_object`, ranks 1-7 in DDP gradient all-reduce). Manifested as: shutdown hangs indefinitely, force-`SIGKILL` is the only recovery.

**Workaround for Run 1**: avoid `REQUEST_STOP` mid-run; use `SIGTERM` to torchrun PID directly, OR plan restart at natural cadence boundaries where rank 0 breaking the loop coincides with all ranks already exiting.

**Fix shape (Run 2 prep)**: drop the `if rank == 0` guard around the `ctx.stop_requested` check, OR have rank 0 broadcast a stop tensor that all ranks collectively observe before any rank exits the loop. Either way, all 8 ranks must exit at the same iteration boundary.

### Why deferred

3-5 hour integration on a running production carries more risk than the upside, given expected king-change frequency in NLL ~2.4 territory is low (1-3 changes over 35B run). Operator-asked behavior is achieved by absence-of-mechanism (no watcher → no auto-swap). Active protections (anti-FT, sniper918 detection) are not needed during Run 1 because operator manually inspects any new king before accepting it as a paired-eval reference.

---

## Architecture diagram (text)

```
                    ┌─────────────────┐
                    │     train_v1    │ (rank 0 only)
                    │                 │
                    │   main()  ──────┼──→ driver.startup
                    │   train()       │      ├─→ Coordinator (FSM)
                    │     ├─full_ckpt─┼──→   ├─→ CandidatePool
                    │     ├─heartbeat─┼──→   ├─→ R2BackgroundUploader (thread)
                    │     └─stop_req──┼──→   └─→ WatcherManager (subprocess × N)
                    │                 │             ├─→ KingWatcher
                    │   shutdown ─────┼──→          └─→ RecommitWatcher
                    └─────────────────┘
                              │
                              │ on_dispatch_callback
                              ▼
                  ┌──────────────────────┐
                  │ NEW_KING_DETECTED    │
                  │ → mark_pending_reval │
                  └──────────────────────┘

   eval-runner (separate process, future) ──→ driver.handle_eval_cadence
                                                 ├─→ pool.add(candidate)
                                                 └─→ EVAL_PASSED | EVAL_STOCKPILED

   operator ──→ signals/HOTKEY_READY ─────────→ driver.handle_submission_pending
                                                 ├─→ check_first_submit_gate
                                                 ├─→ consume_hotkey_ready_signal
                                                 │     ├─→ parse + wallet → ss58
                                                 │     ├─→ select candidate
                                                 │     └─→ run_submit_flow
                                                 │           ├─→ seen-set check
                                                 │           ├─→ assert_upload_safe (16/16)
                                                 │           └─→ HF upload + chain commit
                                                 └─→ pool.mark_submitted
```

---

## Module inventory

| Module                       | Step       | Lines (approx) | Purpose                                                                 |
|------------------------------|-----------|----------------|-------------------------------------------------------------------------|
| `coordinator.py`             | 16a + 17a | ~430           | Pure FSM (12 states, 24 events, 68 legal transitions)                   |
| `watchers.py`                | 16d       | ~620           | Subprocess lifecycle + on_dispatch_callback hook                        |
| `eval_gate.py`               | 16b       | ~410           | Tier 1 + Tier 2 paired-eval gate                                        |
| `submit_flow.py`             | 16c       | ~510           | seen-set + sanitization + chain commit                                  |
| `swap_decision.py`           | 16e       | ~530           | Swap-vs-continue table; sniper918 detection                             |
| `operator_gates.py`          | operator  | ~150           | First-submit gate                                                       |
| `schedule.py`                | operator  | ~190           | WSD with cooldown_mode toggle                                           |
| `candidate_pool.py`          | bridge    | ~310           | Multi-candidate stockpile + pending_reval lifecycle                     |
| `reval_orchestrator.py`      | bridge    | ~190           | OOM-safe re-eval at full-checkpoint                                     |
| `hotkey_ready.py`            | bridge    | ~400           | HOTKEY_READY signal handling + composition                              |
| `morning_review.py`          | bridge    | ~150           | Operator-facing decision-file generator                                 |
| `r2_uploader.py`             | 15+bridge | ~200           | Best-effort R2 transport                                                |
| `r2_background_uploader.py`  | 16f       | ~475           | 3-tier priority queue + backpressure + retry                            |
| `driver.py`                  | 17a       | ~545           | Integration glue                                                        |
| `train_v1.py`                | 17b       | ~1350          | Production training entry point (driver-wired)                          |

---

*End of BRANCH_STATE.md.*
