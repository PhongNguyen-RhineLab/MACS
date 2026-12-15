"""
Noise-floor check for the MACS vs MACS-CLIP(budget) pair (batch
`clipnoise_cpu`). When the ceiling never binds (clip_frac 0 in every
block) the two arms perform the same update, so on a deterministic CPU run
their logs must agree exactly. Reports, per seed: max clip_frac, whether
eval_coverage and loss agree bit for bit, and the largest difference.

  python -m scripts.clipnoise_check --log-dir /kaggle/working/MACS_noise/clipnoise_cpu
"""

import argparse
import json
import sys
from pathlib import Path

from macs import runlog


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args(argv)
    runs = {}
    for p in sorted(Path(args.log_dir).glob("*.json")):
        try:
            d = runlog.load(p)
        except (json.JSONDecodeError, OSError):
            continue
        c = d["config"]
        if c["k"] != args.k:
            continue
        runs[(c["method"], c.get("clip", "none"), c["seed"])] = d
    seeds = sorted({s for (_, _, s) in runs})
    ok_all = True
    for s in seeds:
        a, b = runs.get(("MACS", "none", s)), runs.get(("MACS-CLIP",
                                                        "budget", s))
        if a is None or b is None:
            print(f"seed {s}: missing one arm")
            ok_all = False
            continue
        pa, pb = a["per_block"], b["per_block"]
        cf = [x for x in pb.get("clip_frac", []) if x is not None]
        n = min(len(pa["episode"]), len(pb["episode"]))
        out = []
        for key in ("eval_coverage", "coverage_mean", "loss"):
            xa, xb = pa[key][:n], pb[key][:n]
            same = xa == xb
            gap = max((abs(u - v) for u, v in zip(xa, xb)
                       if u is not None and v is not None), default=0.0)
            out.append(f"{key} {'identical' if same else 'DIFFER'}"
                       f" (max |d| {gap:.3g})")
            ok_all &= same
        print(f"seed {s}: {n} blocks, max clip_frac "
              f"{max(cf) if cf else 'n/a'}; " + "; ".join(out))
    print("\nAll identical" if ok_all else "\nNot identical: see above")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
