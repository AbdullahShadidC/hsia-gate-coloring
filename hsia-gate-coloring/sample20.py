"""20-flight HSIA sample (26 May 2026, 00:00-08:00 LT): every number in Chapter 4.
Usage: python sample20.py

Flights are numbered by the start of their gate window (time order).
Arrival window [t, t+60), departure window [t-60, t). Times in minutes after 00:00.
Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and PuLP 3.3.0 (bundled CBC).
PuLP 4 creates variables through the problem and ships no solver, so pin pulp==3.3.0.
"""
import itertools, math, numpy as np, pulp
from scipy.optimize import linear_sum_assignment

# (old ID, type, flight, airline, other airport, scheduled time)
RAW = [(1,'Arr','QR638','Qatar Airways','Doha (DOH)','00:10'),(2,'Arr','MH196','Malaysia Airlines','Kuala Lumpur (KUL)','00:55'),
       (3,'Arr','SV802','Saudia','Jeddah (JED)','00:55'),(4,'Arr','CX667','Cathay Pacific','Hong Kong (HKG)','01:00'),
       (5,'Arr','8D911','FitsAir','Colombo (CMB)','01:15'),(6,'Arr','KU283','Kuwait Airways','Kuwait (KWI)','01:15'),
       (7,'Arr','TG339','Thai Airways','Bangkok (BKK)','01:25'),(8,'Dep','FZ501','flydubai','Dubai (DXB)','05:10'),
       (9,'Dep','BS332','US-Bangla Airlines','Doha (DOH)','06:00'),(10,'Arr','QR642','Qatar Airways','Doha (DOH)','02:30'),
       (11,'Arr','BG344','Biman Airlines','Kuwait (KWI)','03:55'),(12,'Arr','J9531','Jazeera Airways','Kuwait (KWI)','04:00'),
       (13,'Dep','BG204','Biman Airlines','Sylhet (ZYL)','06:30'),(14,'Arr','OV497','SalamAir','Muscat (MCT)','04:45'),
       (15,'Arr','TK712','Turkish Airlines','Istanbul (IST)','05:15'),(16,'Arr','G9518','Air Arabia','Sharjah (SHJ)','05:20'),
       (17,'Arr','BG387','Biman Airlines','Kuala Lumpur (KUL)','06:10'),(18,'Arr','FZ501','flydubai','Dubai (DXB)','07:10'),
       (19,'Arr','BS334','US-Bangla Airlines','Doha (DOH)','07:30'),(20,'Arr','BG202','Biman Airlines','Sylhet (ZYL)','07:40')]
TAU = 60
def hm(s): h, m = s.split(':'); return int(h)*60 + int(m)
def fmt(t): return f"{t//60:02d}:{t%60:02d}"
fl = []
for old, typ, f, al, ap, t in RAW:
    t = hm(t); s, e = (t, t+TAU) if typ == 'Arr' else (t-TAU, t)
    fl.append(dict(old=old, typ=typ, f=f, al=al, ap=ap, t=t, s=s, e=e))
fl.sort(key=lambda d: (d['s'], d['old']))
for i, d in enumerate(fl, 1): d['id'] = i
n = len(fl); S = [d['s'] for d in fl]; E = [d['e'] for d in fl]
print("old->new:", {d['old']: d['id'] for d in fl})
print("\nTable 3 (time order)")
for d in fl: print(f"{d['id']:2d} {d['typ']} {d['f']:6s} {d['al']:18s} {d['ap']:20s} sched {fmt(d['t'])} window [{fmt(d['s'])}, {fmt(d['e'])})")

def ov(i, j): return S[i] < E[j] and S[j] < E[i]
A = np.array([[1 if i != j and ov(i, j) else 0 for j in range(n)] for i in range(n)])
edges = [(i, j) for i in range(n) for j in range(i+1, n) if A[i, j]]
deg = A.sum(1)
print("\n|E| =", len(edges), " degrees:", dict(zip(range(1, n+1), deg.tolist())), " Delta =", deg.max(), "at", [i+1 for i in range(n) if deg[i] == deg.max()])
print("neighbours:"); [print(f"  {i+1}: {[j+1 for j in range(n) if A[i,j]]}") for i in range(n)]
ev = np.sort(np.linalg.eigvalsh(A))[::-1]
print("eigenvalues:", np.round(ev, 4).tolist())
lmax, lmin = ev[0], ev[-1]
print(f"Hoffman 1+{lmax:.4f}/{abs(lmin):.4f} = {1+lmax/abs(lmin):.4f};  Wilf 1+lmax = {1+lmax:.4f}")
sp = sum(x*x for x in ev if x > 1e-9); sm = sum(x*x for x in ev if x < -1e-9)
print(f"Ando-Lin: s+ = {sp:.4f}, s- = {sm:.4f}, s+ + s- = {sp+sm:.1f} (=2|E|), bound 1+s+/s- = {1+sp/sm:.4f}")
L = np.diag(deg) - A; mu = np.sort(np.linalg.eigvalsh(L))
print("Laplacian eigenvalues:", np.round(mu, 4).tolist())
# components
comp, seen = [], set()
for v in range(n):
    if v in seen: continue
    st, c = [v], []
    while st:
        x = st.pop()
        if x in seen: continue
        seen.add(x); c.append(x); st += [y for y in range(n) if A[x, y]]
    comp.append(sorted(c))
print("components:", [[x+1 for x in c] for c in comp])

print("\nTable 4: flights on the ground at every window start")
starts = sorted(set(S))
load = {t: [i+1 for i in range(n) if S[i] <= t < E[i]] for t in starts}
for t in starts: print(f"  {fmt(t)} (min {t:3d}): {len(load[t])}  flights {load[t]}")
omega = max(len(v) for v in load.values())
print("omega =", omega)
cl = [set(v) for v in load.values()]
maxcl = []
for c in cl:
    if not any(c < d for d in cl) and c not in maxcl: maxcl.append(c)
print("maximal cliques:", [sorted(c) for c in maxcl], " count", len(maxcl))
print("omega per component:", [max(len(set(c1) & set(x-1 for x in v)) for v in load.values()) for c1 in comp])

def solve(prob):
    prob.solve(pulp.PULP_CBC_CMD(msg=0)); return pulp.LpStatus[prob.status]

def coloring_model(m, form, relax=False):
    cat = 'Continuous' if relax else 'Binary'
    P = pulp.LpProblem('gates', pulp.LpMinimize)
    x = {(i, k): pulp.LpVariable(f"x_{i}_{k}", 0, 1, cat) for i in range(n) for k in range(m)}
    y = {k: pulp.LpVariable(f"y_{k}", 0, 1, cat) for k in range(m)}
    P += pulp.lpSum(y.values())
    for i in range(n): P += pulp.lpSum(x[i, k] for k in range(m)) == 1
    ncons = n
    if form == 'edge':
        for (i, j) in edges:
            for k in range(m): P += x[i, k] + x[j, k] <= 1; ncons += 1
        for i in range(n):
            for k in range(m): P += x[i, k] <= y[k]; ncons += 1
    else:
        for Q in maxcl:
            for k in range(m): P += pulp.lpSum(x[i-1, k] for i in Q) <= y[k]; ncons += 1
    return P, x, y, ncons
for form in ['edge', 'clique']:
    P, x, y, nc = coloring_model(6, form, relax=True); st = solve(P)
    Pi, xi, yi, nc = coloring_model(6, form); st2 = solve(Pi)
    print(f"{form:6s}: constraints {nc}, LP bound {pulp.value(P.objective):.3f}, MILP {pulp.value(Pi.objective):.0f} ({st2})")
    if form == 'clique':
        cbc = {k: [i+1 for i in range(n) if xi[i, k].value() > 0.5] for k in range(6)}
        print("  CBC plan (clique form):", cbc)

# ---- plans and gaps
def chains_from_gate(gate, m):
    G = {k: sorted([i for i in range(n) if gate[i] == k], key=lambda i: S[i]) for k in range(m)}
    return G
def gaps(G): return [(a+1, b+1, S[b]-E[a]) for L in G.values() for a, b in zip(L, L[1:])]
def le(rule, m, seed=None):
    rng = np.random.default_rng(seed)
    free = [-math.inf]*m; gate = [None]*n
    for i in sorted(range(n), key=lambda i: (S[i], i)):
        fr = [k for k in range(m) if free[k] <= S[i]]
        if rule == 'first': k = fr[0]
        elif rule == 'idle': k = min(fr, key=lambda k: (free[k], k))
        else: k = fr[rng.integers(len(fr))]
        gate[i] = k; free[k] = E[i]
    return gate
old_plan = {1: [1, 5, 12, 17, 20], 2: [2, 8, 16, 19], 3: [3, 13, 18], 4: [4, 14], 5: [6, 9, 11], 6: [7, 10, 15]}
o2n = {d['old']: d['id'] for d in fl}
g_old = [None]*n
for k, L in old_plan.items():
    for o in L: g_old[o2n[o]-1] = k-1
plans = {'Table 8 (CBC)': g_old, 'LE-first': le('first', 6), 'LE-idle': le('idle', 6)}
mus = [20, 30, 40, 60]
def pclash(g, mu): return 0.5*math.exp(-g/mu)   # i.i.d. exponential delays: difference is Laplace
for name, g in plans.items():
    G = chains_from_gate(g, 6); gp = gaps(G)
    gs = sorted(x[2] for x in gp)
    print(f"\n{name}: gates {[[i+1 for i in L] for L in G.values()]}")
    print("   gaps (pred,succ,gap):", gp)
    print("   sorted gaps:", gs, " #gaps<15:", sum(1 for v in gs if v < 15))
    print("   expected clashes (Exp delays, mean mu):", {mu: round(sum(pclash(v, mu) for v in gs), 3) for mu in mus})
rnd = []
for sd in range(2000):
    gs = [x[2] for x in gaps(chains_from_gate(le('rand', 6, sd), 6))]
    rnd.append([sum(pclash(v, mu) for v in gs) for mu in mus])
print("\nrandom free gate (2000 seeds), mean expected clashes:", dict(zip(mus, np.round(np.mean(rnd, 0), 3))))
# exact optimum among 6-gate plans by the assignment problem
def assign_opt(cost_fn, m):
    BIG = 1e6; C = np.full((n, n+m), BIG)
    for j in range(n):
        for i in range(n):
            if E[i] <= S[j]: C[j, i] = cost_fn(S[j]-E[i])
        C[j, n:] = 0.0
    r, c = linear_sum_assignment(C); assert C[r, c].max() < BIG
    return C[r, c].sum()
for mu in mus:
    print(f"assignment optimum, mu={mu}: {assign_opt(lambda g: pclash(g, mu), 6):.3f}")

# ---- flexibility: every flight may move by at most f minutes (5-min steps); exact ILP
def flex(f, flights):
    sh = list(range(-f, f+1, 5)); P = pulp.LpProblem('flex', pulp.LpMinimize)
    z = {(i, d): pulp.LpVariable(f"z_{i}_{d+100}", cat='Binary') for i in flights for d in sh}
    Gv = pulp.LpVariable('G', lowBound=0)
    P += Gv
    for i in flights: P += pulp.lpSum(z[i, d] for d in sh) == 1
    T = range(min(S)-f-5, max(E)+f+5, 5)
    for t in T:
        terms = [z[i, d] for i in flights for d in sh if S[i]+d <= t < E[i]+d]
        if terms: P += pulp.lpSum(terms) <= Gv
    solve(P); best = round(pulp.value(Gv))
    # fewest moved flights achieving best
    P2 = pulp.LpProblem('flex2', pulp.LpMinimize)
    z2 = {(i, d): pulp.LpVariable(f"w_{i}_{d+100}", cat='Binary') for i in flights for d in sh}
    P2 += pulp.lpSum(z2[i, d] for i in flights for d in sh if d != 0)
    for i in flights: P2 += pulp.lpSum(z2[i, d] for d in sh) == 1
    for t in T:
        terms = [z2[i, d] for i in flights for d in sh if S[i]+d <= t < E[i]+d]
        if terms: P2 += pulp.lpSum(terms) <= best
    solve(P2)
    moves = {i+1: d for i in flights for d in sh if z2[i, d].value() > 0.5 and d != 0}
    return best, moves
print("\nFlexibility (exact ILP): f -> gates for whole sample; per component; fewest moves")
for f in [0, 5, 10, 15, 20, 25, 30]:
    b, mv = flex(f, list(range(n)))
    per = [flex(f, c)[0] for c in comp]
    print(f"  f={f:2d}: whole {b}, components {per}, moved {len(mv)}: {mv}")

# ---- remote stands: m contact gates, the rest of the flights go to remote stands
def max_kcol_greedy(m):
    acc, active = [], []
    for i in sorted(range(n), key=lambda i: (S[i], i)):
        active = [j for j in active if E[j] > S[i]] + [i]
        if len(active) > m:
            drop = max(active, key=lambda j: (E[j], j)); active.remove(drop)
            if drop != i: acc.remove(drop)
            if drop == i: continue
        acc.append(i)
    return sorted(acc)
def max_kcol_ilp(m):
    P = pulp.LpProblem('kcol', pulp.LpMaximize)
    u = {i: pulp.LpVariable(f"u_{i}", cat='Binary') for i in range(n)}
    P += pulp.lpSum(u.values())
    for Q in maxcl: P += pulp.lpSum(u[i-1] for i in Q) <= m
    solve(P); return round(pulp.value(P.objective))
print("\nRemote stands: contact gates m -> flights at contact gates (greedy / ILP), remote flights")
for m in range(6, 0, -1):
    acc = max_kcol_greedy(m); ilp = max_kcol_ilp(m)
    print(f"  m={m}: greedy {len(acc)}, ILP {ilp}, remote {[i+1 for i in range(n) if i not in acc]}")

# ---- buffers (extend the end of every window by beta)
print("\nBuffers: beta -> gates")
for beta in [0, 5, 10, 15, 20, 25, 30]:
    print(f"  beta={beta}: {max(sum(1 for i in range(n) if S[i] <= t < E[i]+beta) for t in starts)}")
