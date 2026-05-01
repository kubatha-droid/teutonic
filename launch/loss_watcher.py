#!/usr/bin/env python3
"""
Rolling-100-step training loss watcher with auto-tracking of latest log.

Globs for the most recent finetune_*_v*.log by mtime; falls back to
TEUTONIC_TRAIN_LOG env var if glob finds nothing.
"""
import re
import sys
import time
import os
import glob
from pathlib import Path

OUT_PATH = os.environ.get(
    "TEUTONIC_WATCHER_OUT",
    "/persistent/teutonic_run/logs/loss_watcher.log",
)
LOG_GLOB = os.environ.get(
    "TEUTONIC_TRAIN_LOG_GLOB",
    "/persistent/teutonic_run/logs/finetune_*_v*.log",
)
LOG_FALLBACK = os.environ.get(
    "TEUTONIC_TRAIN_LOG",
    "",
)
WINDOW_STEPS = int(os.environ.get("TEUTONIC_WATCHER_WINDOW", "100"))
PRINT_EVERY_SEC = int(os.environ.get("TEUTONIC_WATCHER_INTERVAL", "600"))

ROW_RE = re.compile(r"^(\d+)\s+([\d.]+e[+-]?\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d,]+)\s*$")


def find_active_log():
    matches = glob.glob(LOG_GLOB)
    if matches:
        matches.sort(key=lambda p: os.path.getmtime(p))
        return matches[-1]
    if LOG_FALLBACK and Path(LOG_FALLBACK).exists():
        return LOG_FALLBACK
    return None


def parse_log(path):
    if not path or not Path(path).exists():
        return
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = ROW_RE.match(line)
            if not m:
                continue
            try:
                step = int(m.group(1))
                lr = float(m.group(2))
                loss = float(m.group(3))
            except (ValueError, IndexError):
                continue
            yield step, lr, loss


def compute_rolling(rows, window):
    if len(rows) < window:
        return None, None, len(rows)
    recent = rows[-window:]
    losses = [r[2] for r in recent]
    n = len(losses)
    mean = sum(losses) / n
    var = sum((x - mean) ** 2 for x in losses) / n
    return mean, var ** 0.5, n


def main():
    out = open(OUT_PATH, "a", buffering=1)

    def log(msg):
        ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        out.write(line + "\n")

    log(f"watcher started; glob={LOG_GLOB} window={WINDOW_STEPS} interval={PRINT_EVERY_SEC}s")

    last_log_path = None
    while True:
        try:
            active = find_active_log()
            if active != last_log_path:
                log(f"tracking log: {active}")
                last_log_path = active

            if active is None:
                log("no log file found yet")
            else:
                rows = list(parse_log(active))
                if not rows:
                    log(f"no step rows in {active} yet")
                else:
                    latest_step, latest_lr, latest_loss = rows[-1]
                    mean, std, n = compute_rolling(rows, WINDOW_STEPS)
                    if mean is None:
                        log(f"step={latest_step:6d} lr={latest_lr:.2e} "
                            f"latest_loss={latest_loss:.4f} | "
                            f"rolling{WINDOW_STEPS}: warming up ({n}/{WINDOW_STEPS})")
                    else:
                        log(f"step={latest_step:6d} lr={latest_lr:.2e} "
                            f"latest_loss={latest_loss:.4f} | "
                            f"rolling{WINDOW_STEPS}: mean={mean:.4f} std={std:.4f} n={n}")
        except Exception as e:
            log(f"ERROR: {type(e).__name__}: {e}")

        time.sleep(PRINT_EVERY_SEC)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
