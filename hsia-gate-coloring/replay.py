"""Recovery replay for Chapter 5 (Section 5.8). Usage: python replay.py data/hsia2022_departures.csv

Each day is replayed in order of actual readiness (shift model: the aircraft needs a gate for
tau minutes from actual departure - tau). A flight takes its planned gate if it is free;
otherwise it moves to a free gate (the one whose next planned flight is due latest, then the
one free longest); if no gate is free it waits for the first gate that frees up, and its
departure is pushed back by the wait. Gates: the omega gates of the scheduled plan.
Reports moves, flights that waited and waiting minutes per day for each planning rule.
"""
import sys, math, collections, numpy as np, importlib.util, os
spec = importlib.util.spec_from_file_location("rr", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rerun.py"))
rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)
spec2 = importlib.util.spec_from_file_location("r2", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rerun2.py"))
r2 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(r2)

def replay(Ws, Wa, gate, m, tau=60):
    n = len(Ws); planned = collections.defaultdict(list)
    for i in sorted(range(n), key=lambda i: (Ws[i][0], i)): planned[gate[i]].append(i)
    done = [False] * n; free = [-math.inf] * m
    moves = waits = 0; wmin = wmax = 0.0
    for i in sorted(range(n), key=lambda i: (Wa[i][0], Ws[i][0], i)):
        r = Wa[i][0]; p = gate[i]
        if free[p] <= r: g, start = p, r
        else:
            fr = [g for g in range(m) if free[g] <= r]
            if fr:
                def nxt(g):
                    for j in planned[g]:
                        if not done[j] and j != i: return Ws[j][0]
                    return math.inf
                g = max(fr, key=lambda g: (nxt(g), -free[g], -g)); start = r
            else:
                g = min(range(m), key=lambda g: (free[g], g != p, g)); start = free[g]
        moves += g != p; w = start - r
        if w > 0: waits += 1; wmin += w; wmax = max(wmax, w)
        free[g] = start + tau; done[i] = True
    return moves, waits, wmin, wmax

def replay_stay(Ws, Wa, gate, m, tau=60):
    """No moves: each flight waits for its own planned gate (first come, first served)."""
    free = [-math.inf] * m; waits = 0; wmin = 0.0
    for i in sorted(range(len(Ws)), key=lambda i: (Wa[i][0], Ws[i][0], i)):
        r = Wa[i][0]; p = gate[i]; start = max(r, free[p]); w = start - r
        if w > 0: waits += 1; wmin += w
        free[p] = start + tau
    return waits, wmin

def main(path, tau=60, seeds=20):
    days = rr.load(path); tot = rr.hist([m["sh"] for d in days.values() for m in d])
    rules = ["first", "lazy", "random", "idle", "optP"]; res = {r: [] for r in rules}; cl = {r: [] for r in rules}
    for di, day in enumerate(sorted(days)):
        movs = days[day]; Ws, Wa = rr.wins(movs, tau); k = rr.omega(Ws)
        hP = tot - rr.hist([m["sh"] for m in movs]); pool = rr.ccdf_diff(hP, hP)
        S = np.array([w[0] for w in Ws]); E = np.array([w[1] for w in Ws]); gap = np.clip(S[None, :] - E[:, None], 0, rr.GMAX)
        plans = {"first": [rr.sweep(Ws, k, "first")], "lazy": [rr.sweep_lazy(Ws)], "idle": [rr.sweep(Ws, k, "idle")],
                 "optP": [rr.assign(Ws, k, pool[gap])]}
        rng = np.random.default_rng(1000 + di); plans["random"] = [rr.sweep(Ws, k, "random", rng=rng) for _ in range(seeds)]
        for r in rules:
            out = np.array([list(replay(Ws, Wa, g, k, tau)) + list(replay_stay(Ws, Wa, g, k, tau)) for g in plans[r]], float)
            res[r].append(out.mean(axis=0)); cl[r].append(np.mean([rr.clashes(Ws, Wa, g) for g in plans[r]]))
    blk = np.minimum(np.arange(len(days)) // 7, len(days) // 7 - 1)
    print(f"days {len(days)}, gates = omega of the schedule (mean {np.mean([rr.omega(rr.wins(days[d], tau)[0]) for d in days]):.2f})")
    print("rule    clashes  moves  waited  wait-min  max-wait | stay: waited  wait-min")
    for r in rules:
        a = np.array(res[r]); print(f"{r:7s} {np.mean(cl[r]):7.2f} {a[:,0].mean():6.2f} {a[:,1].mean():7.2f} {a[:,2].mean():9.1f} {a[:,3].mean():8.1f} | {a[:,4].mean():7.2f} {a[:,5].mean():8.1f}")
    for a_, b_ in [("idle", "first"), ("idle", "random"), ("idle", "lazy"), ("optP", "idle")]:
        for j, name in [(0, "moves"), (2, "wait-min"), (4, "stay-waited"), (5, "stay-wait-min")]:
            x = np.array(res[a_])[:, j]; y = np.array(res[b_])[:, j]
            red, ci = r2.boot_week(x, y, blk)
            print(f"  {a_} vs {b_} {name}: reduction {red:.1%} week CI [{ci[0]:.1%}, {ci[1]:.1%}]  better {np.mean(x < y):.3f} worse {np.mean(x > y):.3f}")

if __name__ == "__main__":
    main(sys.argv[1])
