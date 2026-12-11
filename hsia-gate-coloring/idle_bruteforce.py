"""Brute-force check of Corollary 5.5 (Section 5.4). Usage: python idle_bruteforce.py

With all m gates open from T0 and idle periods counted before the first and after the
last flight of each gate, LE-idle's idle vector is majorized by every m-gate plan's."""
import itertools, random, math
def omega(W):
    ev=sorted([(s,1) for s,e in W]+[(e,-1) for s,e in W], key=lambda x:(x[0],x[1])); c=b=0
    for _,d in ev: c+=d; b=max(b,c)
    return b
def idle_vec(W, gate, m, T0, T1):
    by={g:[] for g in range(m)}
    for i,g in enumerate(gate): by[g].append(W[i])
    v=[]
    for g in range(m):
        L=sorted(by[g]); t=T0
        for s,e in L:
            if s<t: return None
            v.append(s-t); t=e
        v.append(T1-t)
    return v
def le_idle(W, m):
    free=[-math.inf]*m; gate=[0]*len(W)
    for i in sorted(range(len(W)), key=lambda i:(W[i][0],i)):
        s,e=W[i]; fr=[g for g in range(m) if free[g]<=s]; g=min(fr,key=lambda g:(free[g],g)); gate[i]=g; free[g]=e
    return gate
def majorized(x,y):  # x < y ?
    a=sorted(x,reverse=True); b=sorted(y,reverse=True); sa=sb=0
    assert len(a)==len(b) and abs(sum(a)-sum(b))<1e-9
    for p,q in zip(a,b):
        sa+=p; sb+=q
        if sa>sb+1e-9: return False
    return True
random.seed(7); fails=0; tests=0; mingap_fail=0
for trial in range(1500):
    n=random.randint(2,7); unit=random.random()<0.5
    W=[]
    for _ in range(n):
        s=random.randint(0,40); L=10 if unit else random.randint(3,20); W.append((s,s+L))
    w=omega(W); m=random.randint(w, w+2)
    if m**n>200000: continue
    T0=min(s for s,e in W)-random.randint(0,5); T1=max(e for s,e in W)+random.randint(0,5)
    x=idle_vec(W, le_idle(W,m), m, T0, T1); assert x is not None
    def inner(gate):
        by={g:[] for g in range(m)}
        for i,g in enumerate(gate): by[g].append(W[i])
        gaps=[b[0]-a[1] for g in by for a,b in zip(sorted(by[g]),sorted(by[g])[1:])]
        return min(gaps) if gaps else math.inf
    best_inner=-math.inf
    for gate in itertools.product(range(m), repeat=n):
        y=idle_vec(W, gate, m, T0, T1)
        if y is None: continue
        tests+=1
        if not majorized(x,y): fails+=1
        best_inner=max(best_inner, inner(gate))
    if inner(le_idle(W,m)) < best_inner: mingap_fail+=1
print("plans checked", tests, "majorization failures", fails, "instances where LE-idle misses the best smallest inner gap", mingap_fail)

# ---- Gaps-only check (Section 5.4): count only the gaps between
# consecutive flights on a gate, with m = omega gates (so every plan uses every gate).
import statistics
def gaps(W, gate):
    by={}
    for i,g in enumerate(gate): by.setdefault(g,[]).append(W[i])
    out=[]
    for L in by.values():
        L=sorted(L)
        for a,b in zip(L,L[1:]):
            if b[0]<a[1]: return None
            out.append(b[0]-a[1])
    return out
random.seed(11); inst=0; rng_fail=var_fail=min_fail=0
while inst<400:
    n=random.randint(3,7); W=[]
    for _ in range(n):
        s=random.randint(0,40); W.append((s,s+10))
    m=omega(W)
    if m**n>200000: continue
    le=gaps(W, le_idle(W,m))
    if len(le)<2: continue
    inst+=1; best_rng=best_var=math.inf; best_min=-math.inf
    for gate in itertools.product(range(m), repeat=n):
        g=gaps(W,gate)
        if g is None or len(g)<1: continue
        best_rng=min(best_rng, max(g)-min(g)); best_min=max(best_min, min(g))
        if len(g)>=2: best_var=min(best_var, statistics.pvariance(g))
    if max(le)-min(le) > best_rng+1e-9: rng_fail+=1
    if statistics.pvariance(le) > best_var+1e-9: var_fail+=1
    if min(le) < best_min-1e-9: min_fail+=1
print(f"gaps only, {inst} instances: a plan beats LE-idle on the range of gaps in {rng_fail}, on the variance in {var_fail}, on the smallest gap in {min_fail}")
