"""Build data/hsia2022_departures.csv from the CSV file of the Mendeley dataset.

Usage: python prepare_data.py <dataset.csv> data/hsia2022_departures.csv

shift = actual - scheduled departure in minutes, computed from the full dates, so a
departure after midnight of the next day is not mistaken for an early one (year 2022;
a December flight that leaves in January is moved to 2023). Each departure is filed
under the date of its scheduled time (41 rows of the source are filed under the
previous day), 9 exact duplicates are dropped and 1 row that cannot be read is skipped,
which leaves 31,567 departures."""
import csv, sys, datetime as dt, collections
MON = {m: i for i, m in enumerate(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"], 1)}
def parse(s, year=2022):
    d, mon, t = s.split(); h, m = map(int, t.split(":"))
    return dt.datetime(year, MON[mon], int(d), h, m)
r = csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))
w = csv.writer(open(sys.argv[2], "w", newline=""))
w.writerow(["kind", "date", "sched", "actual", "iata", "flight", "airline", "type", "delay", "shift"])
n = bad = 0; diff = collections.Counter(); seen = set()
for x in r:
    try:
        S = parse(x["Scheduled Departure Local Time"]); A = parse(x["Actual Departure"])
    except Exception:
        bad += 1; continue
    if S.month == 12 and A.month == 1: A = A.replace(year=2023)
    if S.month == 1 and A.month == 12: A = A.replace(year=2021)
    sh = int((A - S).total_seconds() // 60)
    key = (x["Airline IATA Code"] + x["FlightNo"], S)
    if key in seen: diff["duplicate dropped"] += 1; continue
    seen.add(key)
    w.writerow(["dep", S.date().isoformat(), S.strftime("%H:%M"), A.strftime("%H:%M"), x["DestinationAirportIATACode"],
                x["Airline IATA Code"] + x["FlightNo"], x["Airline IATA Code"], x["FlightType"],
                x["Delay Duration Local(minutes)"], sh])
    n += 1
    if S.date() != dt.date.fromisoformat(x["Date"]): diff["sched date != Date column"] += 1
print(n, "rows", bad, "bad", dict(diff))
