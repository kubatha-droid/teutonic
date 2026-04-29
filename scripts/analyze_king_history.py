"""Analyze king_history.jsonl — ecosystem stability signals.

Reports:
  1. Total distinct kings seen since monitoring started
  2. Current king's loss + reign age
  3. Losses of up to last 10 kings (reverse chronological)
  4. Time-weighted average reign duration
  5. Linear fit of king loss vs wall time across observed reigns (nats/hr)
  6. Flag: racing (>0.05 nats/hr) / stabilizing (<0.02 nats/hr)
  7. Time since last king change (>6h = plateau signal)
  8. Unique repo-owners among crowned challengers

Usage:
    python3 analyze_king_history.py [path_to_king_history.jsonl]
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = "/root/teutonic/king_history.jsonl"


def parse_iso(s: str) -> datetime:
    """Robust ISO-8601 parse, tolerating +00:00 / Z suffix."""
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s)


def owner_of(repo: str | None) -> str | None:
    if not repo:
        return None
    return repo.split("/")[0] if "/" in repo else repo


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH)
    if not path.exists():
        print(f"not found: {path}")
        return 1

    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    ok_rows = [r for r in rows if r.get("ok")]
    if not ok_rows:
        print("no ok rows")
        return 1

    first_ts = parse_iso(ok_rows[0]["ts"])
    last_ts = parse_iso(ok_rows[-1]["ts"])
    window_h = (last_ts - first_ts).total_seconds() / 3600
    print("=" * 72)
    print(f"KING HISTORY — {path.name}")
    print("=" * 72)
    print(f"rows:                  {len(rows)} ({len(ok_rows)} ok, "
          f"{len(rows) - len(ok_rows)} failed-fetch)")
    print(f"monitoring window:     {first_ts.isoformat()} .. {last_ts.isoformat()}")
    print(f"                       = {window_h:.2f} hours")
    print()

    # 1. Distinct kings by (reign_number, hf_repo)
    seen_reigns: dict[int, dict] = {}
    for r in ok_rows:
        rn = r.get("reign_number")
        if rn is None:
            continue
        # Keep the EARLIEST observation of each reign (so "first seen" time
        # approximates crowning moment, bounded by poll cadence).
        if rn not in seen_reigns:
            seen_reigns[rn] = r
    reigns_sorted = sorted(seen_reigns.values(),
                           key=lambda r: r["reign_number"])

    print("=" * 72)
    print(f"1. Distinct kings seen during monitoring window: {len(reigns_sorted)}")
    print("=" * 72)
    # Also: king changes = transitions observed, = distinct reigns seen -1
    # (if monitoring started mid-reign of the first king we see)
    print(f"   King changes observed (transitions): "
          f"{max(0, len(reigns_sorted) - 1)}")
    print()

    # 2. Current king + reign age
    current = ok_rows[-1]
    crowned_at = parse_iso(current["crowned_at"])
    reign_age_h = (last_ts - crowned_at).total_seconds() / 3600
    print("=" * 72)
    print("2. Current king")
    print("=" * 72)
    print(f"   repo:       {current['hf_repo']}")
    print(f"   revision:   {current['hf_revision'][:12]}")
    print(f"   reign #:    {current['reign_number']}")
    print(f"   crowned at: {current['crowned_at']}")
    print(f"   reign age:  {reign_age_h:.2f} h "
          f"({int(reign_age_h)} h {int((reign_age_h % 1)*60)} min)")
    print(f"   king_loss:  {current['king_loss_from_history']:.4f} "
          f"(nats/token on validator eval)")
    if current.get("challenger_repo"):
        print(f"   current challenger: {current['challenger_repo']} "
              f"progress={current.get('challenger_progress')} "
              f"mu_hat={current.get('challenger_mu_hat')}")
    print()

    # 3. Last 10 kings in reverse chronological order
    print("=" * 72)
    print("3. Last 10 distinct kings (most recent first)")
    print("=" * 72)
    print(f"   {'reign':<8}{'repo':<40}{'king_loss':<12}{'first_seen_at':<25}")
    for r in reversed(reigns_sorted[-10:]):
        rn = r["reign_number"]
        repo = r["hf_repo"]
        loss = r.get("king_loss_from_history")
        loss_str = f"{loss:.4f}" if loss is not None else "(unknown)"
        seen = r["ts"][:19]
        print(f"   #{rn:<7}{repo:<40}{loss_str:<12}{seen}")
    print()

    # 4. Time-weighted average reign duration
    # For reigns we saw change, duration = transition_ts - previous_transition_ts.
    # For the current reign, duration = last_observed - crowned_at.
    print("=" * 72)
    print("4. Reign durations")
    print("=" * 72)
    durations_h = []
    transitions = []  # list of (reign_number, new_king_loss, transition_ts)
    for i, r in enumerate(reigns_sorted):
        crowned = parse_iso(r["crowned_at"])
        if i + 1 < len(reigns_sorted):
            next_crowned = parse_iso(reigns_sorted[i + 1]["crowned_at"])
            dur_h = (next_crowned - crowned).total_seconds() / 3600
            transitions.append((r["reign_number"], r.get("king_loss_from_history"),
                                crowned, next_crowned, dur_h, "ended"))
        else:
            # current king — use last observation
            dur_h = (last_ts - crowned).total_seconds() / 3600
            transitions.append((r["reign_number"], r.get("king_loss_from_history"),
                                crowned, last_ts, dur_h, "ongoing"))
        durations_h.append(dur_h)
    for rn, loss, cr, to, dur, status in transitions[-10:]:
        loss_str = f"{loss:.4f}" if loss is not None else "?"
        print(f"   reign #{rn:<4}  king_loss={loss_str}  "
              f"crowned={cr.strftime('%H:%M')}  "
              f"ended={to.strftime('%H:%M') if status=='ended' else '(ongoing)'}  "
              f"duration={dur:.2f}h  [{status}]")
    if durations_h:
        mean_dur = sum(durations_h) / len(durations_h)
        # Time-weighted: longer reigns weighted more heavily
        weighted_total = sum(d * d for d in durations_h)
        weight_sum = sum(durations_h)
        tw_avg = weighted_total / weight_sum if weight_sum > 0 else 0
        print()
        print(f"   arithmetic mean reign duration: {mean_dur:.2f} h")
        print(f"   time-weighted mean:             {tw_avg:.2f} h "
              f"(sum(d²)/sum(d) — longer reigns dominate)")

    # 5. Linear fit of king loss vs wall-time
    print()
    print("=" * 72)
    print("5. King-loss descent rate (linear fit across reign transitions)")
    print("=" * 72)
    xs = []  # hours from first reign
    ys = []  # king_loss
    for rn, loss, cr, to, dur, status in transitions:
        if loss is None:
            continue
        hours = (cr - transitions[0][2]).total_seconds() / 3600
        xs.append(hours)
        ys.append(loss)
    if len(xs) >= 2:
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        if den > 0:
            slope = num / den
            intercept = my - slope * mx
            print(f"   data points:   {n}")
            print(f"   span:          {xs[-1] - xs[0]:.2f} hours")
            print(f"   loss at start: {ys[0]:.4f} (reign #{transitions[0][0]})")
            print(f"   loss at end:   {ys[-1]:.4f} (reign #{transitions[-1][0]})")
            print(f"   total delta:   {ys[-1] - ys[0]:+.4f} nats")
            print(f"   slope:         {slope:+.6f} nats/hour")

            # 6. Regime flag
            rate = abs(slope)
            print()
            print("=" * 72)
            print("6. Regime flag")
            print("=" * 72)
            if rate > 0.05:
                print(f"   RACING — |slope|={rate:.4f} nats/hr > 0.05. "
                      f"Target moving fast.")
            elif rate < 0.02:
                print(f"   STABILIZING — |slope|={rate:.4f} nats/hr < 0.02. "
                      f"Target stable. Good for us.")
            else:
                print(f"   TRANSITIONAL — |slope|={rate:.4f} nats/hr "
                      f"(between 0.02 and 0.05). Mild movement.")
        else:
            print("   (not enough variation in x to fit)")
    else:
        print(f"   only {len(xs)} data point(s) — need >= 2 for slope")

    # 7. Time since last king change
    print()
    print("=" * 72)
    print("7. Time since last king change")
    print("=" * 72)
    print(f"   current reign age: {reign_age_h:.2f} hours")
    if reign_age_h > 6:
        print(f"   PLATEAU SIGNAL — current king has held > 6 hours. "
              f"Ecosystem may be converging at king_loss={current['king_loss_from_history']:.4f}.")
    else:
        print(f"   ACTIVE — recent change, ecosystem still churning.")

    # 8. Unique repo-owners
    print()
    print("=" * 72)
    print("8. Unique repo-owners among crowned challengers")
    print("=" * 72)
    owners = sorted({
        owner_of(r["hf_repo"])
        for r in reigns_sorted
        if r.get("hf_repo")
    })
    print(f"   distinct owners ({len(owners)}):")
    for o in owners:
        n = sum(1 for r in reigns_sorted if owner_of(r["hf_repo"]) == o)
        print(f"     {o:<30} crowned {n}x")

    return 0


if __name__ == "__main__":
    sys.exit(main())
