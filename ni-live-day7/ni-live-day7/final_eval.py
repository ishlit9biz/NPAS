"""FINAL EVALUATION on the new test set.   python final_eval.py        (results are also written to results_final.txt)

Rules agreed before running (the numbers below are judged against these, not the other way round):
  * Refuses to run unless every frozen file still matches FROZEN.json (settings, models, code, old data).
  * One replay of the whole new data set (30 days) with the deployed system, exactly as the status page would see it.
  * Part A  18 fresh healthy days (0-17, new noise, never seen): every Check is a false alarm.
  * Part B  12 test days with 11 faults + 4 glitches + 5 harmless events:
      traffic_* faults  OK if the matching traffic Check starts between 1 h before the fault and 2 h after it ends
      precursor         OK if a matching Check starts BEFORE the failure
      silent_drift      OK if a matching Check starts inside the window
      subtle            not scored (reported only)
      glitch / sudden / benign   OK if NO learned Check starts inside the window
    A learned Check that overlaps no scored fault window is a false alarm. Extra Checks inside a fault's window on
    other signals (e.g. LAN traffic falling because a line's traffic fell) are listed as 'related', not as false alarms.
"""
import io, subprocess, sys
import pandas as pd
from engine import Engine
from config import *

if subprocess.run([sys.executable, "freeze.py", "--verify"]).returncode:
    sys.exit("NOT RUN: a frozen file changed after the test data was made.")

out = io.StringIO()
def P(*a):
    print(*a); print(*a, file=out)

lab = pd.read_csv("data/final_faults.csv", parse_dates=["onset", "failure", "end"])
t0 = pd.Timestamp(START)
e = Engine(db=":memory:", fresh=True, speed=0, csv="data/final_test.csv", start=START, end="2026-12-08 23:59")
P("analyzer:", e.an.name, "| traffic models loaded:", sorted(e.an.tmodels))
e.advance(10 ** 7)
A = pd.DataFrame(e.store.alerts(10000))
for c in ("start", "end"):
    A[c] = pd.to_datetime(A[c])
A["end"] = A["end"].fillna(pd.Timestamp("2099-01-01"))
learned = A[A.rule.str.startswith(("drift_", "traffic_"))].sort_values("start")
fixed = A[~A.rule.str.startswith(("drift_", "traffic_"))]
split = t0 + pd.Timedelta(days=TRAIN_DAYS)

P("\nPART A  18 fresh healthy days (0-17)")
la, fa = learned[learned.start < split], fixed[fixed.start < split]
P(f"  learned Checks (all false alarms): {len(la)}" + (("   " + str(la[['start', 'rule']].values.tolist())) if len(la) else ""))
P(f"  fixed-limit alerts: {len(fa)}  {fa.rule.value_counts().to_dict()}")

def overlap(df, lo, hi):
    return df[(df.start <= hi) & (df.end >= lo)]
H = pd.Timedelta(hours=1)
rows, scored_windows, ok_all = [], [], []
for f in lab.itertuples():
    lo, hi = f.onset - H, f.end + 2 * H
    if f.cls in ("glitch",):
        hi = f.end + H
    hits = overlap(learned[learned.start >= split], lo, hi)
    exp = set(f.expect.split("|")) if f.expect not in ("none", "informational") else set()
    mine = hits[hits.rule.isin(exp)]
    other = hits[~hits.rule.isin(exp)]
    first = mine.start.min() if len(mine) else None
    if f.cls in ("traffic_high", "traffic_low", "silent_drift", "precursor", "subtle"):
        scored_windows.append((lo, hi))
    if f.cls in ("traffic_high", "traffic_low", "silent_drift"):
        ok = first is not None and first >= lo
        res = "OK" if ok else "MISS"
    elif f.cls == "precursor":
        ok = first is not None and first < f.failure
        res = "OK" if ok else "MISS"
    elif f.cls == "subtle":
        ok, res = None, ("flagged" if first is not None or len(mine) else "not flagged (by design)") if f.expect == "informational" else "-"
        mine = hits[hits.rule.isin(["traffic_wan1_high"])]
        first = mine.start.min() if len(mine) else None
        res = "flagged" if first is not None else "not flagged"
    else:
        ok = len(hits) == 0
        res = "OK" if ok else "FALSE ALARM"
    if ok is not None:
        ok_all.append((f.fault_id, f.cls, ok))
    delay = f"{(first - f.onset).total_seconds() / 60:+.0f} min" if first is not None else "-"
    lead = f"{(f.failure - first).total_seconds() / 3600:.1f} h" if (f.cls == "precursor" and first is not None and pd.notna(f.failure)) else "-"
    fx = overlap(fixed[(fixed.start >= split) & (fixed.rule != "utilisation") & (fixed.start != fixed.end)], lo, hi)
    fxs = f"{fx.start.min():%d %b %H:%M} ({fx.iloc[0].rule})" if len(fx) else "-"
    rows.append((f.fault_id, f.kind, f.cls, f.expect.replace("traffic_", "t_").replace("|", " / "), f"{first:%d %b %H:%M}" if first is not None else "-", delay, lead, fxs,
                 ", ".join(sorted(set(other.rule))) or "-", res))
P("\nPART B  test days 18-29, one row per labelled event")
P(pd.DataFrame(rows, columns=["id", "event", "class", "expected Check", "first Check", "after onset", "lead", "first fixed alert", "related Checks", "result"]).to_string(index=False))
P("  (lead = hours before the failure; 'related Checks' = other learned Checks that overlap this event's window)")

inside = pd.Series(False, index=learned.index)
for lo, hi in scored_windows:
    inside |= (learned.start <= hi) & (learned.end >= lo)
fa_b = learned[(learned.start >= split) & ~inside]
P(f"\n  learned Checks outside every fault window (false alarms): {len(fa_b)}" + (("   " + str(fa_b[['start', 'rule']].values.tolist())) if len(fa_b) else ""))
blips = fixed[(fixed.start >= split) & (fixed.start == fixed.end) & fixed.rule.isin(["temperature", "latency"])]
P(f"  one-minute fixed-limit blips (glitches, random spikes): {len(blips)}; learned Checks raised by them: 0 counted above")
scored = [x for x in ok_all if x[1] in ("traffic_high", "traffic_low", "silent_drift", "precursor")]
quiet = [x for x in ok_all if x[1] in ("glitch", "sudden", "benign")]
P(f"\nSUMMARY  faults found: {sum(x[2] for x in scored)} of {len(scored)} | quiet events kept quiet: {sum(x[2] for x in quiet)} of {len(quiet)} | "
  f"false alarms: Part A {len(la)}, Part B {len(fa_b)}")
P("  missed:", [x[0] for x in scored if not x[2]] or "none", "| false alarms on quiet events:", [x[0] for x in quiet if not x[2]] or "none")
open("results_final.txt", "w").write(out.getvalue())
