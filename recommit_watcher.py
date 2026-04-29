#!/usr/bin/env python3
"""Watch the SN3 dashboard; on king change, refresh king_hash in any
active verdict.json files and re-commit those submissions on chain.

This is useful only BEFORE the validator scans our hotkey for a given
queue cycle — once the entry is in the validator queue, the king_hash
is locked. We still rebroadcast in case the validator restarts or the
queue is replenished.

State file: /root/teutonic-mining/work/rolling/active_submissions.txt
  one line per active submission: HOTKEY|VERDICT_PATH|REPO
"""
from __future__ import annotations
import json, logging, subprocess, sys, time, urllib.request
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [watcher] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger()

ACTIVE = Path("/root/teutonic-mining/work/rolling/active_submissions.txt")
DASHBOARD = "https://s3.hippius.com/teutonic-sn3/dashboard.json"
SUBMIT_PY = "/root/teutonic-mining/submit_challenger.py"
POLL_SECONDS = 30


def fetch_king():
    raw = urllib.request.urlopen(DASHBOARD, timeout=10).read()
    k = json.loads(raw)["king"]
    return k["king_hash"], k["king_revision"], k["hf_repo"]


def read_active():
    if not ACTIVE.exists():
        return []
    out = []
    for line in ACTIVE.read_text().strip().split("\n"):
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) != 3:
            continue
        out.append(tuple(parts))
    return out


def patch_verdict(path: str, king_hash: str, king_revision: str, king_repo: str) -> bool:
    p = Path(path)
    if not p.exists():
        log.warning("verdict missing: %s", path)
        return False
    v = json.loads(p.read_text())
    if v.get("king_hash") == king_hash:
        return False
    v["king_hash"] = king_hash
    v["king_revision"] = king_revision
    v["king_repo"] = king_repo
    p.write_text(json.dumps(v, indent=2))
    return True


def recommit(verdict_path: str, hotkey: str) -> int:
    cmd = ["python", SUBMIT_PY,
           "--verdict", verdict_path,
           "--wallet-name", "subnet3",
           "--hotkey", hotkey,
           "--netuid", "3", "--network", "finney"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            log.warning("submit rc=%d for %s: %s", r.returncode, hotkey,
                        (r.stderr or r.stdout).splitlines()[-1] if (r.stderr or r.stdout) else "")
        return r.returncode
    except Exception as e:
        log.error("submit failed for %s: %s", hotkey, e)
        return -1


def main():
    log.info("watcher started; poll=%ds active=%s", POLL_SECONDS, ACTIVE)
    last_hash = None
    while True:
        try:
            kh, kr, krepo = fetch_king()
        except Exception as e:
            log.warning("dashboard fetch failed: %s", e)
            time.sleep(POLL_SECONDS); continue

        if kh == last_hash:
            time.sleep(POLL_SECONDS); continue

        log.info("king change: %s -> %s (%s)",
                 (last_hash or "none")[:16], kh[:16], krepo)
        last_hash = kh

        actives = read_active()
        if not actives:
            log.info("no active submissions; nothing to recommit")
            time.sleep(POLL_SECONDS); continue

        for hk, vpath, repo in actives:
            patched = patch_verdict(vpath, kh, kr, krepo)
            if not patched:
                continue
            log.info("recommit %s repo=%s", hk, repo)
            recommit(vpath, hk)

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
