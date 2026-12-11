"""Buffers, robustness and the max-min-gap plan for the Chapter 5 study.
Usage: python rerun_extra.py data/hsia2022_departures.csv buffer   (or robust, maxgap)"""
import sys, numpy as np, importlib.util, os
spec = importlib.util.spec_from_file_location("rr", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rerun.py"))
rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)
path = sys.argv[1]; what = sys.argv[2]
M = lambda rows, k: float(np.mean([r[k] for r in rows]))
if what == "buffer":
    base = None
    print("beta  gates  extra  first  idle")
    for beta in [0, 5, 10, 15, 20, 30, 45, 60]:
        rows = rr.run(path, beta=beta, rules=("first", "idle"))
        g = np.array([r["omega"] for r in rows], float); base = g if base is None else base
        print(f"{beta:4d}  {g.mean():5.2f}  {(g - base).mean():5.2f}  {M(rows,'first'):5.2f}  {M(rows,'idle'):5.2f}")
elif what == "robust":
    print("set            tau  occ     gates  first  random  idle   optP   hind   red(idle/first) CI  idle<=first")
    for tau, filt, occ in [(30, None, "shift"), (45, None, "shift"), (60, None, "shift"), (90, None, "shift"), (120, None, "shift"),
                           (45, "domestic", "shift"), (90, "international", "shift"), (60, None, "extend")]:
        rows = rr.run(path, tau=tau, filt=filt, occ=occ, rules=("first", "random", "idle", "optP", "hind"))
        red, ci = rr.boot(rows, "idle", "first", B=2000)
        le = np.mean([r["idle"] <= r["first"] for r in rows])
        print(f"{(filt or 'all'):13s} {tau:4d}  {occ:6s} {M(rows,'omega'):6.2f} {M(rows,'first'):6.2f} {M(rows,'random'):7.2f} {M(rows,'idle'):6.2f} "
              f"{M(rows,'optP'):6.2f} {M(rows,'hind'):6.2f}   {red:5.1%} [{ci[0]:.1%},{ci[1]:.1%}]  {le:.3f}")
elif what == "maxgap":
    days = rr.load(path); ts = []; cf = []; ci = []; same = 0
    for d in sorted(days):
        Ws, Wa = rr.wins(days[d], 60); k = rr.omega(Ws)
        lo, hi = 0.0, 600.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if rr.omega([(s, e + mid) for s, e in Ws]) <= k: lo = mid
            else: hi = mid
        ts.append(lo); We = [(s, e + lo) for s, e in Ws]
        gi = rr.sweep(Ws, k, "idle")                       # LE-idle on the scheduled windows
        gaps = [Ws[b][0] - Ws[a][1] for L in rr.chains(Ws, gi) for a, b in zip(L, L[1:])]
        same += abs(min(gaps, default=float("inf")) - lo) < 1e-6
        cf.append(rr.clashes(Ws, Wa, rr.sweep(We, k, "first"))); ci.append(rr.clashes(Ws, Wa, rr.sweep(We, k, "idle")))
    print(f"max-min-gap t*: median {np.median(ts):.1f}, mean {np.mean(ts):.1f}, share of days with t*=0: {np.mean(np.array(ts) < 0.5):.3f}")
    print(f"plan from extended windows: LE-first {np.mean(cf):.2f} clashes/day, LE-idle {np.mean(ci):.2f}")
    print(f"LE-idle's smallest gap equals t* on {same} of {len(ts)} days")
