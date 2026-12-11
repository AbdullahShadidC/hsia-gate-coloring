"""Section 5.1: size of the 2022 departures data and its delay statistics.
Usage: python data_summary.py data/hsia2022_departures.csv"""
import csv, sys, collections
import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
per_day = collections.Counter(r["date"] for r in rows)
types = collections.Counter(r["type"].lower() for r in rows)
shift = np.array([int(r["shift"]) for r in rows])   # actual - scheduled, minutes
print(f"departures {len(rows)} on {len(per_day)} days ({min(per_day.values())} to {max(per_day.values())} per day)")
print(f"international {types['international']}, domestic {types['domestic']}")
print(f"delay: median {np.median(shift):.0f} min, 90th percentile {np.percentile(shift, 90):.0f} min, "
      f"mean with early departures counted as zero {np.maximum(shift, 0).mean():.1f} min, "
      f"more than 15 min late {np.mean(shift > 15):.1%}")
