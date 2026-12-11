"""Real-data study for the MTH 490 project.

Input : movements.csv with columns
        kind (arr/dep), date (YYYY-MM-DD), sched (HH:MM), actual (HH:MM or empty),
        iata, flight, airline
Output: per-day spectral table and algorithm comparison (printed + CSV).

Gate occupancy model (two versions, both reported):
  M1 'unit'   : every movement occupies a gate for tau minutes
                (arrival [a, a+tau), departure [d-tau, d)) -> unit interval graph
  M2 'paired' : an arrival and the departure of the same airline whose
                flight number differs by 1 (e.g. QR640 -> QR641) within 6 h
                form one turnaround [arr, dep); unpaired movements use M1.
Algorithms (all sweep flights by scheduled start and open at most omega gates):
  LE-first : left-edge, lowest-numbered free gate (textbook)
  LE-idle  : free gate that has been idle longest (maximises the gap)
  LE-risk  : free gate with the smallest estimated probability that the
             previous flight there is still present, using the airline's
             delay distribution learnt on the OTHER days (leave-one-day-out)
Evaluation: plans are built on scheduled times and replayed on actual times;
a conflict is a pair of consecutive flights on one gate whose actual windows overlap.
"""
import csv, sys, re, collections
import numpy as np

TAU = 60

def hm(s):
    h, m = s.split(":"); return int(h) * 60 + int(m)

def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    days = collections.defaultdict(list)
    for r in rows:
        r["s"] = hm(r["sched"])
        r["a"] = hm(r["actual"]) if r["actual"] else None
        if r["a"] is not None:  # handle day wrap: actual far from sched
            d = r["a"] - r["s"]
            if d < -720: r["a"] += 1440
            if d > 720: r["a"] -= 1440
        days[r["date"]].append(r)
    return days

def windows(movs, model, key):
    """Return list of (start, end, airline, tag) using times from key ('s' or 'a')."""
    out, used = [], set()
    if model == "paired":
        arrs = [m for m in movs if m["kind"] == "arr"]
        deps = [m for m in movs if m["kind"] == "dep"]
        for a in arrs:
            na = re.match(r"([A-Z0-9]{2})(\d+)", a["flight"])
            if not na: continue
            for d in deps:
                if id(d) in used: continue
                nd = re.match(r"([A-Z0-9]{2})(\d+)", d["flight"])
                if nd and nd.group(1) == na.group(1) and abs(int(nd.group(2)) - int(na.group(2))) == 1 \
                        and 30 <= d["s"] - a["s"] <= 360:
                    ta, td = a[key], d[key]
                    if ta is None or td is None: break
                    out.append((ta, td, a["airline"], (id(a), id(d))))
                    used.add(id(a)); used.add(id(d)); break
    for m in movs:
        if id(m) in used or m[key] is None: continue
        t = m[key]
        out.append((t, t + TAU, m["airline"], (id(m),)) if m["kind"] == "arr" else (t - TAU, t, m["airline"], (id(m),)))
    return out

def adjacency(W):
    n = len(W); A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if W[i][0] < W[j][1] and W[j][0] < W[i][1]: A[i, j] = A[j, i] = 1
    return A

def omega(W):
    ev = sorted([(s, 1) for s, e, *_ in W] + [(e, -1) for s, e, *_ in W], key=lambda x: (x[0], x[1]))
    c = best = 0
    for _, d in ev: c += d; best = max(best, c)
    return best

def plan(W, rule, delay_cdf=None):
    """Left-edge sweep. Returns gate index per window (same order as W)."""
    order = sorted(range(len(W)), key=lambda i: W[i][0])
    free_at, last = [], []          # per gate: end time of last flight, its airline
    gate = [None] * len(W)
    for i in order:
        s, e, al, _ = W[i]
        free = [g for g in range(len(free_at)) if free_at[g] <= s]
        if not free:
            free_at.append(e); last.append(al); gate[i] = len(free_at) - 1; continue
        if rule == "first": g = free[0]
        elif rule == "idle": g = min(free, key=lambda g: free_at[g])
        else:  # risk: P(previous flight's delay exceeds the gap)
            g = min(free, key=lambda g: 1 - delay_cdf(last[g], s - free_at[g]))
        free_at[g] = e; last[g] = al; gate[i] = g
    return gate

def conflicts(Wact, gate):
    by = collections.defaultdict(list)
    for i, g in enumerate(gate): by[g].append(Wact[i])
    c = 0
    for g, L in by.items():
        L.sort()
        for x, y in zip(L, L[1:]):
            if y[0] < x[1]: c += 1
    return c

def make_cdf(delays):
    allv = np.array([d for v in delays.values() for d in v] or [0])
    def cdf(al, gap):
        v = np.array(delays.get(al) or allv)
        if len(v) < 5: v = allv
        return float(np.mean(v <= gap))
    return cdf

def main(path, model, out=None):
    days = load(path)
    print(f"model={model}  tau={TAU}")
    print("date        n  edges  comps  omega  Hoffman  Wilf  lmax/(omega-1)")
    res = []
    day_delays = {}
    for d2 in days:
        m2 = [m for m in days[d2] if m["a"] is not None]
        per = collections.defaultdict(list)
        for w_s, w_a in zip(windows(m2, model, "s"), windows(m2, model, "a")):
            per[w_s[2]].append(max(0, w_a[1] - w_s[1]))
        day_delays[d2] = per
    for day in sorted(days):
        movs = [m for m in days[day] if m["a"] is not None]
        Ws = windows(movs, model, "s"); Wa = windows(movs, model, "a")
        A = adjacency(Ws); ev = np.linalg.eigvalsh(A); om = omega(Ws)
        L = np.diag(A.sum(1)) - A; comps = int(np.sum(np.linalg.eigvalsh(L) < 1e-8))
        hof = int(np.ceil(1 + ev[-1] / abs(ev[0]) - 1e-9)); wilf = int(np.floor(1 + ev[-1]))
        print(f"{day}  {len(Ws):3d}  {int(A.sum()//2):5d}  {comps:5d}  {om:5d}  {hof:7d}  {wilf:4d}  {ev[-1]/max(om-1,1):.2f}")
        # leave-one-day-out delay model (gate-release delay = actual end - scheduled end)
        delays = collections.defaultdict(list)
        for d2, per in day_delays.items():
            if d2 == day: continue
            for al, v in per.items(): delays[al].extend(v)
        cdf = make_cdf(delays)
        row = {"date": day, "n": len(Ws), "omega": om, "hoffman": hof, "wilf": wilf}
        for rule in ["first", "idle", "risk"]:
            g = plan(Ws, rule, cdf)
            assert max(g) + 1 == om, "plan must use exactly omega gates"
            row[rule] = conflicts(Wa, g)
        res.append(row)
    print("\nconflicts when replayed on actual times (same number of gates):")
    print("date        omega  LE-first  LE-idle  LE-risk")
    for r in res: print(f"{r['date']}  {r['omega']:5d}  {r['first']:8d}  {r['idle']:7d}  {r['risk']:7d}")
    tot = {k: sum(r[k] for r in res) for k in ["first", "idle", "risk"]}
    print("total", tot)
    if out:
        with open(out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(res[0].keys())); wr.writeheader(); wr.writerows(res)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "unit", sys.argv[3] if len(sys.argv) > 3 else None)
