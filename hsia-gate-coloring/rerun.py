"""Chapter 5: each day of 2022 is planned on its scheduled times and replayed on its
actual times. Usage: python rerun.py data/hsia2022_departures.csv

Data   : data/hsia2022_departures.csv (prepare_data.py): scheduled time and true shift
         (actual - scheduled, from full dates), filed under the scheduled date.
Windows: 'shift'  planned [d-tau, d), actual [d^-tau, d^)            (default)
         'extend' planned [d-tau, d), actual [d-tau, max(d^, d-tau))
Rules (all use exactly omega gates; sweep in order of planned start):
  first   lowest-numbered free gate (textbook left-edge)
  lazy    LE-idle with gates opened only when needed: idle-longest among gates opened so far
  idle    LE-idle: all omega gates open from the start, idle-longest free gate
  random  uniformly random free gate (mean of 20 seeds)
  risk    free gate minimising P(delay of its last airline > gap), airline delays of
          the other 364 days
  optP    exact minimum of the expected number of clashes, i.i.d. delays drawn from the
          pooled delays of the other 364 days (assignment problem)
  optA    the same with each airline's own delay distribution (other 364 days)
  hind    hindsight optimum: fewest clashes knowing the actual delays (assignment problem)
Metric : a clash is a pair of flights planned consecutively on one gate whose actual windows
         overlap ('planned'); 'phys' counts consecutive overlaps in actual order instead.
"""
import csv, sys, math, collections, numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
LO, HI, GMAX = -1500, 1800, 2400

def load(path, filt=None):
    days = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if filt and r["type"].lower() != filt: continue
        h, m = map(int, r["sched"].split(":")); s = 60 * h + m
        days[r["date"]].append(dict(s=s, sh=int(r["shift"]), al=r["airline"]))
    return days

def wins(movs, tau, occ="shift"):
    Ws = [(m["s"] - tau, m["s"]) for m in movs]
    if occ == "shift": Wa = [(m["s"] + m["sh"] - tau, m["s"] + m["sh"]) for m in movs]
    else: Wa = [(m["s"] - tau, max(m["s"] + m["sh"], m["s"] - tau)) for m in movs]
    return Ws, Wa

def omega(W):
    ev = sorted([(s, 1) for s, e in W] + [(e, -1) for s, e in W], key=lambda x: (x[0], x[1]))
    c = b = 0
    for _, d in ev: c += d; b = max(b, c)
    return b

def sweep(Ws, m, rule, rng=None, risk=None, al=None):
    n = len(Ws); free = [-math.inf] * m; last = [None] * m; gate = [0] * n
    for i in sorted(range(n), key=lambda i: (Ws[i][0], i)):
        s, e = Ws[i]; fr = [g for g in range(m) if free[g] <= s]
        if rule == "first": g = fr[0]
        elif rule == "idle": g = min(fr, key=lambda g: (free[g], g))
        elif rule == "random": g = fr[int(rng.integers(len(fr)))]
        else: g = min(fr, key=lambda g: (0.0 if last[g] is None else risk(last[g], s - free[g]), free[g], g))
        gate[i] = g; free[g] = e; last[g] = al[i] if al else None
    return gate

def sweep_lazy(Ws):
    n = len(Ws); free = []; gate = [0] * n
    for i in sorted(range(n), key=lambda i: (Ws[i][0], i)):
        s, e = Ws[i]; fr = [g for g in range(len(free)) if free[g] <= s]
        if not fr: free.append(e); gate[i] = len(free) - 1; continue
        g = min(fr, key=lambda g: (free[g], g)); free[g] = e; gate[i] = g
    return gate

def chains(Ws, gate):
    by = collections.defaultdict(list)
    for i, g in enumerate(gate): by[g].append(i)
    return [sorted(L, key=lambda i: (Ws[i][0], i)) for L in by.values()]

def clashes(Ws, Wa, gate):
    return sum(1 for L in chains(Ws, gate) for a, b in zip(L, L[1:]) if Wa[a][1] > Wa[b][0])

def phys(Wa, gate):
    by = collections.defaultdict(list)
    for i, g in enumerate(gate): by[g].append(Wa[i])
    c = 0
    for L in by.values():
        L.sort()
        c += sum(1 for x, y in zip(L, L[1:]) if y[0] < x[1])
    return c

def expected(Ws, gate, P):  # P[i, j] = clash probability if j follows i
    return sum(P[a, b] for L in chains(Ws, gate) for a, b in zip(L, L[1:]))

def assign(Ws, m, P):
    """Minimum total cost P[i, j] over all plans with at most m gates (rows: flights as
    successors; columns: flights as predecessors, then m gate starts of cost 0)."""
    n = len(Ws); BIG = 1e9
    S = np.array([w[0] for w in Ws]); E = np.array([w[1] for w in Ws])
    feas = E[:, None] <= S[None, :]                      # i before j on one gate
    C = np.full((n, n + m), BIG); C[:, :n] = np.where(feas, P, BIG).T; C[:, n:] = 0.0
    r, c = linear_sum_assignment(C); assert C[r, c].max() < BIG / 2
    pred = dict(zip(r.tolist(), c.tolist())); succ = {i: j for j, i in pred.items() if i < n}
    gate = [None] * n; g = 0
    for j in range(n):
        if pred[j] >= n:
            x = j
            while x is not None: gate[x] = g; x = succ.get(x)
            g += 1
    assert g <= m and None not in gate
    return gate

def hist(vals):
    h = np.zeros(HI - LO + 1)
    for v in vals: h[min(max(v, LO), HI) - LO] += 1
    return h

def ccdf_diff(ha, hb):
    """g -> P(da - db > g) for g = 0..GMAX, da ~ ha, db ~ hb independent."""
    pa = ha / ha.sum(); pb = hb / hb.sum()
    pd = np.clip(fftconvolve(pa, pb[::-1]), 0, None)       # index k <-> d = k - (HI-LO)
    off = HI - LO; tail = np.cumsum(pd[::-1])[::-1]         # tail[k] = P(D >= k - off)
    g = np.arange(GMAX + 1); k = g + 1 + off
    return np.where(k < len(tail), tail[np.minimum(k, len(tail) - 1)], 0.0)

def ccdf_one(h):
    """g -> P(d > g) for g = 0..GMAX."""
    p = h / h.sum(); tail = np.cumsum(p[::-1])[::-1]; g = np.arange(GMAX + 1); k = g + 1 - LO
    return np.where(k < len(tail), tail[np.minimum(k, len(tail) - 1)], 0.0)

def run(path, tau=60, occ="shift", filt=None, rules=("first", "lazy", "idle", "random", "risk", "optP", "optA", "hind"),
        beta=0, spectral=False, seeds=20, out=None, verbose=True):
    days = load(path, filt)
    tot = hist([m["sh"] for d in days.values() for m in d])
    totA = collections.defaultdict(lambda: np.zeros(HI - LO + 1))
    dayA = {}
    for d, movs in days.items():
        hA = collections.defaultdict(lambda: np.zeros(HI - LO + 1))
        for m in movs: hA[m["al"]][min(max(m["sh"], LO), HI) - LO] += 1
        dayA[d] = hA
        for a, h in hA.items(): totA[a] += h
    rows = []
    for di, day in enumerate(sorted(days)):
        movs = days[day]; Ws, Wa = wins(movs, tau, occ); n = len(Ws)
        Wp = [(s, e + beta) for s, e in Ws]                 # planning windows (buffer beta)
        k = omega(Wp); al = [m["al"] for m in movs]
        row = dict(date=day, n=n, omega=k)
        hP = tot - hist([m["sh"] for m in movs])                # leave this day out
        pool = ccdf_diff(hP, hP) if occ == "shift" else ccdf_one(hP)
        S = np.array([w[0] for w in Wp]); E = np.array([w[1] for w in Wp])
        gap = np.clip(S[None, :] - (E[:, None] - beta), 0, GMAX)  # gap between planned windows (no buffer)
        Ppool = pool[gap]
        airl = {}
        def acc(a):
            if a not in airl:
                h = totA[a] - dayA[day].get(a, 0)
                airl[a] = h if h.sum() >= 30 else hP
            return airl[a]
        if "risk" in rules or "optA" in rules:
            cdA = {a: ccdf_one(acc(a)) for a in set(al)}
        def risk(a, g): return cdA[a][int(min(max(g, 0), GMAX))]
        for r in rules:
            if r == "first": g = sweep(Wp, k, "first")
            elif r == "lazy": g = sweep_lazy(Wp)
            elif r == "idle": g = sweep(Wp, k, "idle")
            elif r == "risk": g = sweep(Wp, k, "risk", risk=risk, al=al)
            elif r == "random":
                rng = np.random.default_rng(1000 + di)
                vals = [clashes(Wp, Wa, sweep(Wp, k, "random", rng=rng)) for _ in range(seeds)]
                row["random"] = float(np.mean(vals)); continue
            elif r == "optP": g = assign(Wp, k, Ppool)
            elif r == "optA":
                if occ == "shift":
                    pairs = {}
                    PA = np.zeros((n, n))
                    for i in range(n):
                        for j in range(n):
                            key = (al[i], al[j])
                            if key not in pairs: pairs[key] = ccdf_diff(acc(al[i]), acc(al[j]))
                            PA[i, j] = pairs[key][gap[i, j]]
                else:
                    PA = np.array([[cdA[al[i]][gap[i, j]] for j in range(n)] for i in range(n)])
                g = assign(Wp, k, PA)
            elif r == "hind":
                Ea = np.array([w[1] for w in Wa]); Sa = np.array([w[0] for w in Wa])
                g = assign(Wp, k, (Ea[:, None] > Sa[None, :]).astype(float))
            assert max(g) + 1 <= k
            row[r] = clashes(Wp, Wa, g)
            if r in ("first", "lazy", "idle", "optP"): row["phys_" + r] = phys(Wa, g)
            if r in ("idle", "optP", "first"): row["exp_" + r] = expected(Wp, g, Ppool)
        if spectral:
            A = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    if Ws[i][0] < Ws[j][1] and Ws[j][0] < Ws[i][1]: A[i, j] = A[j, i] = 1
            ev = np.linalg.eigvalsh(A)
            row["hoffman"] = int(np.ceil(1 + ev[-1] / abs(ev[0]) - 1e-9)); row["wilf"] = int(np.floor(1 + ev[-1] + 1e-9))
            sp = float(np.sum(ev[ev > 1e-9] ** 2)); sm = float(np.sum(ev[ev < -1e-9] ** 2))
            row["andolin"] = int(np.ceil(1 + sp / sm - 1e-9)); row["lmax"] = float(ev[-1])
            row["omega_act"] = omega(Wa)
        rows.append(row)
    if out:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows

def boot(rows, a, b, B=5000, seed=1):
    x = np.array([r[a] for r in rows], float); y = np.array([r[b] for r in rows], float)
    rng = np.random.default_rng(seed); n = len(x); red = []
    for _ in range(B):
        idx = rng.integers(n, size=n); red.append(1 - x[idx].sum() / y[idx].sum())
    return 1 - x.sum() / y.sum(), np.percentile(red, [2.5, 97.5])

if __name__ == "__main__":
    path = sys.argv[1]
    rows = run(path, spectral=True, out="results_daily.csv")
    R = lambda k: np.array([r[k] for r in rows], float)
    print(f"days {len(rows)}  mean flights {R('n').mean():.1f}  mean gates {R('omega').mean():.2f}")
    for k in ["first", "lazy", "random", "idle", "risk", "optP", "optA", "hind"]:
        print(f"  {k:7s} clashes/day {R(k).mean():6.2f}  total {R(k).sum():7.0f}")
    for k in ["first", "lazy", "idle", "optP"]:
        print(f"  phys {k:6s} {R('phys_'+k).mean():6.2f}")
    print("  expected (pooled model): first %.2f idle %.2f optP %.2f; idle within %.4f of optP (max rel gap %.4f)" % (
        R('exp_first').mean(), R('exp_idle').mean(), R('exp_optP').mean(), (R('exp_idle') - R('exp_optP')).max(),
        np.max((R('exp_idle') - R('exp_optP')) / np.maximum(R('exp_optP'), 1e-9))))
    for a, b in [("idle", "first"), ("idle", "random"), ("idle", "lazy"), ("optA", "idle"), ("risk", "idle"), ("hind", "idle")]:
        red, ci = boot(rows, a, b)
        better = np.mean(R(a) < R(b)); worse = np.mean(R(a) > R(b))
        print(f"  {a} vs {b}: reduction {red:.1%}  95% CI [{ci[0]:.1%}, {ci[1]:.1%}]  better on {better:.3f}, worse on {worse:.3f} of days")
    om = R("omega"); wi = R("wilf"); ho = R("hoffman"); an_ = R("andolin")
    print(f"  chi range {om.min():.0f}-{om.max():.0f} mean {om.mean():.2f}")
    print(f"  Hoffman exact {int(np.sum(ho == om))} days, mean shortfall {np.mean(om - ho):.2f}; Ando-Lin exact {int(np.sum(an_ == om))}, mean shortfall {np.mean(om - an_):.2f}, Ando-Lin > Hoffman on {int(np.sum(an_ > ho))} days")
    print(f"  Wilf exact {int(np.sum(wi == om))} days ({np.mean(wi == om):.1%}), mean excess {np.mean(wi - om):.2f}, max ratio {np.max(wi / om):.2f}, "
          f"violations of 2chi-2: {int(np.sum(wi > 2 * om - 2))}, max lmax/(omega-1) {np.max(R('lmax') / (om - 1)):.3f}")
    oa = R("omega_act"); print(f"  omega(actual) != omega(sched) on {int(np.sum(oa != om))} days, diff range {int((oa - om).min())}..{int((oa - om).max())}")
