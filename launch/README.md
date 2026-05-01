# Launch Guard

All future training launches go through `launch_run.sh`. Direct torchrun
from SSH is banned because of the dispatch-survives-rejection race observed
on 2026-05-01 (phantom 35B run, 13 min wasted).

## Defenses
- **flock**: single instance. Concurrent invocation: second loser exits.
- **GO-file gate with mtime check**: stale GO (>10 min old) refused.
- **Preflight**: port, CUDA-procs, GPU memory, signals, disk, R2 env.
- **Versioned config**: params from `run_config.json`, not relay CLI args.

## Operator usage
1. Edit `run_config.json` with intended params.
2. Drop GO: `date > /persistent/teutonic_run/launch/GO`
3. Invoke: `bash /persistent/teutonic_run/launch/launch_run.sh`
4. Tail: `tail -f /persistent/teutonic_run/launch/launcher.log`

## Relay usage (Claude -> remote)
Same as above. The relay writes config, drops GO, invokes launcher.
A buffered/rejected relay redispatch:
- Re-writes identical config (idempotent)
- Drops a fresh GO (overwrites)
- Hits flock if a launcher is already running -> second loser exits
- Hits preflight if torchrun is already alive -> exits
- Hits stale-GO check if GO mtime > 10 min -> exits

Worst case from re-dispatch: an extra config write + a launcher exit
in launcher.log. No phantom training.

## Current live run
Launched directly (pre-guard) at 12:52:11 UTC 2026-05-01. Config retroactively
documented in run_config.json. Future runs use the guard.

## File locations
- **Canonical (git-tracked):** `/root/teutonic/launch/`
- **Runtime (operator workflow):** `/persistent/teutonic_run/launch/`

The runtime location is where the operator/relay drops `GO`, where
`launcher.log` is written, and where `run_config.json` is edited per-run.
The canonical location is the source of truth for the wrapper code.

On a fresh box, copy from canonical to runtime:

```
cp -a /root/teutonic/launch/* /persistent/teutonic_run/launch/
chmod 755 /persistent/teutonic_run/launch/*.sh
```
