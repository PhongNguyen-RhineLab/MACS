"""Paired discounted-return comparison on the crowded suite (H3 follow-up).

Needs logs written by a trainer with patch 0004 (per_block.eval_jdisc: mean
discounted team return of the greedy policy over the 8 fixed evaluation maps,
gamma of the run). Reports, per k and pair, the mean over the last W
evaluations of J_disc in % of F(V), paired over seeds, with the exact
sign-flip p, wins and a bootstrap 95% CI; final undiscounted coverage
alongside, so the two can be read together.

  python crowded_disc.py LOG_DIR [LOG_DIR ...] [--window 10]
"""
import argparse, glob, itertools, json, os
import numpy as np

def signflip(d):
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean()); c = 0
    for s in itertools.product((1, -1), repeat=n):
        c += abs((d * s).mean()) >= obs - 1e-12
    return c / 2 ** n

def boot(d, n=20000, seed=0):
    d = np.asarray(d, float); r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def load(dirs, W):
    out = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "*seed*.json")):
            L = json.load(open(f)); c, pb = L["config"], L["per_block"]
            j = [x for x in pb.get("eval_jdisc", []) if x is not None]
            if not j:
                continue
            ev = [x for x in pb["eval_coverage"] if x is not None]
            F = float(c.get("F_total") or c["max_cells"])
            out.setdefault(int(c["k"]), {}).setdefault(c["method"], {})[int(c["seed"])] = (
                100 * np.mean(j[-W:]) / F, 100 * np.mean(ev[-W:]) / F)
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+")
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--pairs", nargs="+", default=["MACS:DR", "INT:DR", "MACS:INT"])
    a = ap.parse_args(); data = load(a.dirs, a.window)
    if not data:
        print("no logs with eval_jdisc found"); return
    rows = []
    for k in sorted(data):
        print(f"\n== crowded k={k}  arms {sorted(data[k])}")
        for m in sorted(data[k]):
            v = np.array([x[0] for x in data[k][m].values()])
            print(f"  {m:6s} J_disc {v.mean():6.2f} +- {v.std(ddof=1) if len(v)>1 else 0:.2f} (% of F(V), n={len(v)})")
        for p in a.pairs:
            A, B = p.split(":")
            if A not in data[k] or B not in data[k]:
                continue
            s = sorted(set(data[k][A]) & set(data[k][B]))
            if len(s) < 2:
                continue
            for i, name in ((0, "J_disc"), (1, "final cov")):
                d = np.array([data[k][A][x][i] - data[k][B][x][i] for x in s])
                lo, hi = boot(d); p_ = signflip(d)
                print(f"  {p:9s} {name:9s} {d.mean():+6.2f} [{lo:+.2f},{hi:+.2f}] "
                      f"wins {int((d>0).sum())}/{len(s)} p={p_:.3f}")
                rows.append(dict(k=k, pair=p, metric=name, diff=d.mean(), ci=[lo, hi],
                                 wins=int((d > 0).sum()), n=len(s), p=p_))
    json.dump(rows, open("crowded_disc_results.json", "w"), indent=1)

if __name__ == "__main__":
    main()
