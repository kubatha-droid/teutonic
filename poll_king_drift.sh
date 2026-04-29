#!/bin/bash
# Poll dashboard every 10 min; append current king repo+rev+loss to king_drift.log.
source /root/env.sh
OUT=/root/teutonic/distill_v1/king_drift.log
while :; do
  T=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  python3 -c "
import json, urllib.request
try:
    with urllib.request.urlopen(\"https://s3.hippius.com/teutonic-sn3/dashboard.json\", timeout=15) as r:
        d = json.loads(r.read())
    k = d.get(\"king\", {})
    hist = d.get(\"history\", [])
    last = hist[-1] if hist else {}
    print(f\"king={k.get(\"hf_repo\")}  rev={(k.get(\"king_revision\") or \"\")[:12]}  reign={k.get(\"reign_number\")}  king_hash={(k.get(\"king_hash\") or \"\")[:16]}  crowned_at={k.get(\"crowned_at\")}  last_eval_king_loss={last.get(\"avg_king_loss\")}\")
except Exception as e:
    print(f\"FAIL: {type(e).__name__}: {e}\")
" 2>&1 | sed "s|^|${T}  |" >> "$OUT"
  sleep 600
done
