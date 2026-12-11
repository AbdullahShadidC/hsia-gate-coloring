# Tested: Python 3.13, NumPy 2.5, SciPy 1.18, PuLP 3.3.0 with CBC.
# PuLP 4 creates variables differently and ships no solver:
#   pip install "pulp==3.3.0"
import numpy as np
from scipy.linalg import eigvalsh
import pulp as pl

# Flights in Table 3 order: (type, scheduled minute after 00:00).
# 'A': arrival, window [t, t+60); 'D': departure, window [t-60, t).
flights = [('A', 10), ('A', 55), ('A', 55), ('A', 60),
           ('A', 75), ('A', 75), ('A', 85), ('A', 150),
           ('A', 235), ('A', 240), ('D', 310), ('A', 285),
           ('D', 360), ('A', 315), ('A', 320), ('D', 390),
           ('A', 370), ('A', 430), ('A', 450), ('A', 460)]
n = len(flights)
start = np.array([t if k == 'A' else t - 60 for k, t in flights])
end = start + 60
assert all(np.diff(start) >= 0)    # IDs follow the window starts

# Adjacency matrix: conflict if the half-open windows overlap
A = np.zeros((n, n), dtype=int)
for i in range(n):
    for j in range(i + 1, n):
        if start[i] < end[j] and start[j] < end[i]:
            A[i, j] = A[j, i] = 1
print('Flights:', n, ' conflict edges:', A.sum() // 2)

# Spectral bounds
ev = eigvalsh(A)
lmax, lmin = ev[-1], ev[0]
sp, sm = np.sum(ev[ev > 1e-9] ** 2), np.sum(ev[ev < -1e-9] ** 2)
print(f'lambda_max = {lmax:.4f}, lambda_min = {lmin:.4f}')
print(f'Hoffman:  chi >= {1 + lmax / abs(lmin):.4f}')
print(f'Ando-Lin: chi >= {1 + max(sp / sm, sm / sp):.4f}')
print(f'Wilf:     chi <= {1 + lmax:.4f}')
L = np.diag(A.sum(axis=1)) - A
print('Components:', int(np.sum(np.abs(eigvalsh(L)) < 1e-9)))

# Maximal cliques: the maximal sets of flights at a window start
cover = {frozenset(i for i in range(n) if start[i] <= t < end[i])
         for t in start}
cliques = [Q for Q in cover if not any(Q < R for R in cover)]
print('Maximal cliques:',
      sorted(sorted(i + 1 for i in Q) for Q in cliques))

# Clique MILP: (C0)-(C3)
G = range(6)
prob = pl.LpProblem('Gate_Assignment', pl.LpMinimize)
x = {(i, g): pl.LpVariable(f'x_{i}_{g}', cat='Binary')
     for i in range(n) for g in G}
y = {g: pl.LpVariable(f'y_{g}', cat='Binary') for g in G}
prob += pl.lpSum(y.values())
for i in range(n):
    prob += pl.lpSum(x[i, g] for g in G) == 1
for Q in cliques:
    for g in G:
        prob += pl.lpSum(x[i, g] for i in Q) <= y[g]
prob.solve(pl.PULP_CBC_CMD(msg=0))
print('Status:', pl.LpStatus[prob.status],
      ' gates:', int(pl.value(prob.objective)))
milp = [next(g for g in G if x[i, g].value() > 0.5)
        for i in range(n)]

# LE-idle: all six gates open; take the free gate idle longest
free = [-np.inf] * 6
idle = [None] * n
for i in range(n):                 # flights are already in order
    ok = [g for g in G if free[g] <= start[i]]
    g = min(ok, key=lambda g: (free[g], g))
    idle[i], free[g] = g, end[i]

# Verify both plans: no two conflicting flights share a gate
for name, plan in [('MILP', milp), ('LE-idle', idle)]:
    bad = [(i + 1, j + 1) for i in range(n) for j in range(i + 1, n)
           if A[i, j] and plan[i] == plan[j]]
    print(name, 'conflict-free' if not bad else bad)
for g in G:
    print(f'G{g + 1}:', [i + 1 for i in range(n) if idle[i] == g])
