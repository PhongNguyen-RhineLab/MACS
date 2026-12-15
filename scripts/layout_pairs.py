"""
Pooled paired comparison for the layout check (batch `layouts`).

Each run's score is the mean greedy-evaluation F(S_T)/F(V) over the last
`--window` checkpoints, in percent. Runs are paired by (layout, seed), so
with layouts 1-3 and seeds 1-3 every pair has n = 9 differences. Exact
two-sided sign-flip p, Holm over the pairs asked for. Per-layout means are
printed too, so a result carried by one layout is visible.

  python -m scripts.layout_pairs --log-dir /kaggle/working/MACS_layouts/final_layouts \\
      --pairs MACS:SHARED MACS:VDN MACS:LOCAL MACS:DR --json layouts.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from macs import runlog
from macs.stats import paired_sign_flip_test


def holm(ps):
    order = np.argsort(ps)
    m, adj, run = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def load_scores(log_dir, window=10, k=None):
    """{method: {(layout, seed): score %}} from complete or partial logs."""
    out = {}
    for p in sorted(Path(log_dir).glob("*.json")):
        try:
            d = runlog.load(p)
        except (json.JSONDecodeError, OSError):
            continue
        cfg = d["config"]
        if k is not None and cfg["k"] != k:
            continue
        m = re.search(r" L(\d+)$", cfg["env_name"])
        layout = int(m.group(1)) if m else 0
        score = runlog.final_metric(p, window)
        if score is None:
            continue
        out.setdefault(cfg["method"], {})[(layout, cfg["seed"])] = (
            100.0 * score / cfg["F_total"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.
                                 RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", required=True, nargs="+")
    ap.add_argument("--pairs", nargs="+",
                    default=["MACS:SHARED", "MACS:VDN"])
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    scores = {}
    for ld in args.log_dir:
        for meth, v in load_scores(ld, args.window, args.k).items():
            scores.setdefault(meth, {}).update(v)

    print("Per arm, % of F(V) (mean over seeds per layout):")
    for meth in sorted(scores):
        lay = sorted({L for L, _ in scores[meth]})
        cells = []
        for L in lay:
            v = [s for (LL, _), s in scores[meth].items() if LL == L]
            cells.append(f"L{L} {np.mean(v):6.2f} (n={len(v)})")
        print(f"  {meth:<8} " + "  ".join(cells))

    rows = []
    for pair in args.pairs:
        a, b = pair.split(":")
        if a not in scores or b not in scores:
            print(f"  {pair}: missing arm, skipped")
            continue
        keys = sorted(set(scores[a]) & set(scores[b]))
        da = [scores[a][kk] for kk in keys]
        db = [scores[b][kk] for kk in keys]
        diff, p = paired_sign_flip_test(da, db)
        d = np.array(da) - np.array(db)
        per_layout = {L: float(np.mean([x for kk, x in zip(keys, d)
                                        if kk[0] == L]))
                      for L in sorted({kk[0] for kk in keys})}
        rows.append(dict(pair=pair, n=len(keys), diff=diff,
                         sd=float(d.std(ddof=1)) if len(d) > 1 else None,
                         wins=int((d > 0).sum()), p=p,
                         per_layout=per_layout))
    for r, pa in zip(rows, holm([r["p"] for r in rows]) if rows else []):
        r["p_holm"] = pa
    print("\nPaired by (layout, seed), exact sign-flip, Holm over the pairs:")
    for r in rows:
        pl = "  ".join(f"L{L} {v:+.2f}" for L, v in r["per_layout"].items())
        print(f"  {r['pair']:<12} n={r['n']:<2} diff {r['diff']:+6.2f} "
              f"(sd {r['sd'] if r['sd'] is None else round(r['sd'], 2)})  "
              f"A ahead {r['wins']}/{r['n']}  p={r['p']:.4f}  "
              f"Holm p={r['p_holm']:.4f}   [{pl}]")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(rows=rows, scores={m: {f"L{L}_s{s}": v for (L, s), v
                                                  in sc.items()}
                                              for m, sc in scores.items()}),
                      f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
