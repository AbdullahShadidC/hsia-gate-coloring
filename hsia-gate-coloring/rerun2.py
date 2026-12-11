"""Further results of the Chapter 5 study (run rerun.py first, in the same folder).
Usage: python rerun2.py data/hsia2022_departures.csv main     (or bufrand)

main    : LE-risk scored with the delay *difference* (shift model), Ando-Lin with both
          ratios, Hoffman/Ando-Lin per connected component (real values and rounded up),
          week-block bootstrap for every comparison.
bufrand : the random free-gate rule with buffers (to price LE-idle in gates against random).
"""
import sys, csv, math, collections, numpy as np, importlib.util, os
from scipy.sparse.csgraph import connected_components
spec = importlib.util.spec_from_file_location("rr", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rerun.py"))
rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)

def sweep_risk2(Ws, m, al, P):
    """LE-risk: free gate minimising P(d_prev - d_cur > gap); unused gates first, then idle longest."""
    n = len(Ws); free = [-math.inf] * m; last = [None] * m; gate = [0] * n
    for i in sorted(range(n), key=lambda i: (Ws[i][0], i)):
        s, e = Ws[i]; fr = [g for g in range(m) if free[g] <= s]
        g = min(fr, key=lambda g: (0.0 if last[g] is None else P(last[g], al[i], s - free[g]), free[g], g))
        gate[i] = g; free[g] = e; last[g] = al[i]
    return gate

def weeks(rows):
    idx = np.arange(len(rows)); return np.minimum(idx // 7, len(rows) // 7 - 1)   # 52 blocks, last has 8 days

def boot_week(x, y, blk, B=5000, seed=1):
    x = np.asarray(x, float); y = np.asarray(y, float); nb = blk.max() + 1
    xs = np.bincount(blk, x, nb); ys = np.bincount(blk, y, nb)
    rng = np.random.default_rng(seed); red = []
    for _ in range(B):
        c = rng.integers(nb, size=nb); red.append(1 - xs[c].sum() / ys[c].sum())
    return 1 - x.sum() / y.sum(), np.percentile(red, [2.5, 97.5])

def boot_day(x, y, B=5000, seed=1):
    x = np.asarray(x, float); y = np.asarray(y, float); rng = np.random.default_rng(seed); n = len(x); red = []
    for _ in range(B):
        c = rng.integers(n, size=n); red.append(1 - x[c].sum() / y[c].sum())
    return 1 - x.sum() / y.sum(), np.percentile(red, [2.5, 97.5])

def spectral(Ws):
    n = len(Ws); A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if Ws[i][0] < Ws[j][1] and Ws[j][0] < Ws[i][1]: A[i, j] = A[j, i] = 1
    def vals(M):
        ev = np.linalg.eigvalsh(M); sp = float(np.sum(ev[ev > 1e-9] ** 2)); sm = float(np.sum(ev[ev < -1e-9] ** 2))
        return 1 + ev[-1] / abs(ev[0]), 1 + sp / sm, 1 + max(sp / sm, sm / sp), ev[-1]
    hG, a1G, aG, lm = vals(A)
    nc, lab = connected_components(A, directed=False)
    hC = aC = 1.0
    for c in range(nc):
        ix = np.where(lab == c)[0]
        if len(ix) < 2: continue
        h, _, a, _ = vals(A[np.ix_(ix, ix)]); hC = max(hC, h); aC = max(aC, a)
    return dict(hG=hG, a1G=a1G, aG=aG, hC=hC, aC=aC, ncomp=nc)

def main(path):
    days = rr.load(path); tau = 60
    old = {r["date"]: r for r in csv.DictReader(open("results_daily.csv"))}
    tot = rr.hist([m["sh"] for d in days.values() for m in d])
    totA = collections.defaultdict(lambda: np.zeros(rr.HI - rr.LO + 1)); dayA = {}
    for d, movs in days.items():
        hA = collections.defaultdict(lambda: np.zeros(rr.HI - rr.LO + 1))
        for m in movs: hA[m["al"]][min(max(m["sh"], rr.LO), rr.HI) - rr.LO] += 1
        dayA[d] = hA
        for a, h in hA.items(): totA[a] += h
    rows = []
    for di, day in enumerate(sorted(days)):
        movs = days[day]; Ws, Wa = rr.wins(movs, tau); k = rr.omega(Ws); al = [m["al"] for m in movs]
        hP = tot - rr.hist([m["sh"] for m in movs]); airl = {}
        def acc(a):
            if a not in airl:
                h = totA[a] - dayA[day].get(a, 0); airl[a] = h if h.sum() >= 30 else hP
            return airl[a]
        pairs = {}
        def P(a, b, g):
            if (a, b) not in pairs: pairs[(a, b)] = rr.ccdf_diff(acc(a), acc(b))
            return pairs[(a, b)][int(min(max(g, 0), rr.GMAX))]
        g2 = sweep_risk2(Ws, k, al, P)
        row = {key: float(v) for key, v in old[day].items() if key != "date"}
        row["date"] = day; row["risk2"] = rr.clashes(Ws, Wa, g2)
        row.update(spectral(Ws)); rows.append(row)
    with open("results_daily_extra.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    R = lambda k: np.array([r[k] for r in rows], float); blk = weeks(rows)
    print(f"days {len(rows)}; LE-risk old (one-sided) {R('risk').mean():.2f}/day, new (difference) {R('risk2').mean():.2f}/day, total {R('risk2').sum():.0f}")
    for a, b in [("idle", "first"), ("idle", "random"), ("idle", "lazy"), ("optA", "idle"), ("risk2", "idle"), ("risk", "idle"), ("hind", "idle"), ("optP", "idle")]:
        red, ciw = boot_week(R(a), R(b), blk); _, cid = boot_day(R(a), R(b))
        print(f"  {a} vs {b}: reduction {red:.1%}  week-block CI [{ciw[0]:.1%}, {ciw[1]:.1%}]  day CI [{cid[0]:.1%}, {cid[1]:.1%}]  "
              f"better {np.mean(R(a) < R(b)):.3f} worse {np.mean(R(a) > R(b)):.3f}")
    om = R("omega"); up = lambda v: np.ceil(v - 1e-9)
    for name, key in [("Hoffman whole", "hG"), ("Hoffman per comp", "hC"), ("AL s+/s- whole", "a1G"), ("AL max whole", "aG"), ("AL max per comp", "aC")]:
        b = up(R(key)); print(f"  {name:17s}: mean real {R(key).mean():.2f}, mean bound {b.mean():.2f}, exact {int(np.sum(b == om))} days, mean shortfall {np.mean(om - b):.2f}, max {b.max():.0f}")
    print(f"  per-comp Hoffman > whole (rounded) on {int(np.sum(up(R('hC')) > up(R('hG'))))} days; per-comp AL > whole AL on {int(np.sum(up(R('aC')) > up(R('aG'))))} days")
    print(f"  s-/s+ ratio larger on {int(np.sum(R('aG') > R('a1G') + 1e-12))} days")
    for tag, H, A in [("whole", "hG", "aG"), ("per comp", "hC", "aC")]:
        print(f"  AL vs Hoffman ({tag}): real AL>H on {int(np.sum(R(A) > R(H)))} days, rounded AL>H on {int(np.sum(up(R(A)) > up(R(H))))}, rounded equal {int(np.sum(up(R(A)) == up(R(H))))}, rounded AL<H {int(np.sum(up(R(A)) < up(R(H))))}")
    print(f"  components per day: mean {R('ncomp').mean():.2f}, range {R('ncomp').min():.0f}-{R('ncomp').max():.0f}")

def bufrand(path):
    print("beta  gates  extra  random")
    base = None
    for beta in [0, 5, 10, 15, 20, 30, 45, 60]:
        rows = rr.run(path, beta=beta, rules=("random",), verbose=False)
        g = np.array([r["omega"] for r in rows], float); base = g if base is None else base
        print(f"{beta:4d}  {g.mean():5.2f}  {(g - base).mean():5.2f}  {np.mean([r['random'] for r in rows]):6.2f}", flush=True)

if __name__ == "__main__":
    {"main": main, "bufrand": bufrand}[sys.argv[2]](sys.argv[1])
