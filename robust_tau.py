"""Robustness: repeat the rule comparison and bound checks for other occupancy times
and separately for domestic / international departures."""
import sys, os, csv, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location("an", os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyse.py"))
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)
rows = list(csv.DictReader(open(sys.argv[1])))
def run(tau, filt):
    an.TAU = tau
    days = {}
    for r in rows:
        if filt and r["type"].lower() != filt: continue
        days.setdefault(r["date"], []).append(r)
    tmp = "/tmp/_sub.csv"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for d in days.values(): w.writerows(d)
    D = an.load(tmp); out = {"first": [], "idle": [], "om": [], "wilf": [], "hof": []}
    for d in sorted(D):
        m = [x for x in D[d] if x["a"] is not None]
        Ws = an.windows(m, "unit", "s"); Wa = an.windows(m, "unit", "a")
        k = an.omega(Ws); A = an.adjacency(Ws); ev = np.linalg.eigvalsh(A)
        out["om"].append(k); out["wilf"].append(int(np.floor(1 + ev[-1])))
        out["hof"].append(int(np.ceil(1 + ev[-1] / abs(ev[0]) - 1e-9)) if ev[0] < -1e-9 else 1)
        out["first"].append(an.conflicts(Wa, an.plan(Ws, "first"))); out["idle"].append(an.conflicts(Wa, an.plan(Ws, "idle")))
    o = {k: np.array(v) for k, v in out.items()}
    red = 1 - o["idle"].sum() / max(1, o["first"].sum())
    print(f"{filt or 'all':13s} tau={tau:3d}  gates {o['om'].mean():5.2f}  first {o['first'].mean():5.1f}  idle {o['idle'].mean():5.1f}  "
          f"reduction {red:5.1%}  idle<=first on {np.mean(o['idle']<=o['first']):.3f}  "
          f"max wilf/chi {np.max(o['wilf']/o['om']):.2f}  wilf>2chi-1: {int(np.sum(o['wilf']>2*o['om']-1))}  hoffman gap {np.mean(o['om']-o['hof']):.2f}")
for tau in [30, 45, 60, 90, 120]: run(tau, None)
run(45, "domestic"); run(90, "international")
