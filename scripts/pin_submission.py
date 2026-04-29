"""Pin a submission checkpoint so rolling cleanup won't evict it.

Usage:
  python scripts/pin_submission.py --out-dir /root/teutonic/main_run_50b \\
                                   --step 54000 \\
                                   --reason local_lcb_passed

Typical reasons:
  - local_lcb_passed  — submission cleared the local LCB gate vs. king
  - chain_submitted   — submission was sent to chain (auto-pinned by submit_trained.py)
  - manual            — any ad-hoc reason
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from checkpoint import pin_submission, is_pinned  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", required=True, help="Training output dir "
                   "(parent of submissions/).")
    p.add_argument("--step", type=int, required=True, help="Submission step number")
    p.add_argument("--reason", default="manual", help="Free-form reason string")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    sub = out_dir / "submissions" / f"step_{args.step:07d}.safetensors"
    if not sub.exists():
        print(f"WARNING: submission file does not exist: {sub}", file=sys.stderr)
        print("Pinning the marker anyway — cleanup will skip nonexistent files.",
              file=sys.stderr)

    if is_pinned(out_dir, args.step):
        print(f"already pinned: step_{args.step:07d}")
        return 0
    marker = pin_submission(out_dir, args.step, reason=args.reason)
    print(f"pinned: {marker}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
