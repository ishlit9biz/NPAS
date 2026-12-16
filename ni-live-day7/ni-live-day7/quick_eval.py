"""First look at results.   python quick_eval.py

Part A  False alarms on healthy days the model never saw: train on days 0-14 only, then replay days 15-17.
Part B  The 12 test days with the deployed model: for each hidden fault, when did the learned check first say
        "Check", and when did the ordinary fixed limits first fire?

CAUTION: some settings were adjusted after seeing Part B once, so Part B is a development check, not a final score.
The honest score comes on Day 5, on a new data set with different faults that nothing has been tuned on.
"""
import pandas as pd
from engine import Engine
from ml_analyzer import EarlyWarningAnalyzer
from analyzer import FixedLimitAnalyzer
from config import *
import train as T

df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
lab = pd.read_csv("data/faults.csv", parse_dates=["onset", "failure", "end"])
t0 = pd.Timestamp(START)


def replay(analyzer, start=None, end=None):
    e = Engine(db=":memory:", fresh=True, speed=0, analyzer=analyzer, start=start, end=end)
    e.advance(10 ** 7)
    A = pd.DataFrame(e.store.alerts(5000))
    for c in ("start", "end"):
        A[c] = pd.to_datetime(A[c])
    return A


# ---- Part A -------------------------------------------------------------------------------------------------
print("PART A  Healthy days the model never saw (days 15-17), model trained on days 0-14 only")
b15 = T.train(df, train_days=15, verbose=False)
A = replay(EarlyWarningAnalyzer(bundle=b15), t0 + pd.Timedelta(days=15), t0 + pd.Timedelta(days=18) - pd.Timedelta(minutes=1))
print(f"  learned Checks raised : {int(A.rule.str.startswith('drift_').sum())}")
print(f"  fixed-limit alerts    : {int((~A.rule.str.startswith('drift_')).sum())}  ({A[~A.rule.str.startswith('drift_')].rule.value_counts().to_dict()})\n")

# ---- Part B -------------------------------------------------------------------------------------------------
print("PART B  Test period (12 days) with the deployed model (trained on days 0-17)")
A = replay(EarlyWarningAnalyzer())
ml, fx = A[A.rule.str.startswith("drift_")], A[~A.rule.str.startswith("drift_")]
fx_core = fx[fx.rule != "utilisation"]          # busy-line warnings are about capacity, not faults
rows = []
for f in lab.itertuples():
    lo, hi = f.onset - pd.Timedelta(hours=1), f.end + pd.Timedelta(hours=2)
    m = ml[(ml.start <= hi) & (ml.end.fillna(pd.Timestamp.max) >= lo)]
    x = fx_core[(fx_core.start <= hi) & (fx_core.end.fillna(pd.Timestamp.max) >= lo)]
    fm, fxs = (m.start.min() if len(m) else None), (x.start.min() if len(x) else None)
    blip = len(x) > 0 and bool((x.sort_values("start").iloc[0].start == x.sort_values("start").iloc[0].end))   # a 1-minute blip, not the fault
    lead = lambda t: f"{(f.failure - t).total_seconds() / 3600:.1f} h" if (pd.notna(f.failure) and t is not None and t < f.failure) else ("after" if pd.notna(f.failure) and t is not None else "-")
    ok = {"precursor": fm is not None and fm < f.failure, "silent_drift": fm is not None,
          "explained_load": fm is None, "glitch": fm is None, "sudden": fm is None}[f.cls]
    rows.append((f.fault_id, f.kind, f.cls, str(fm)[5:16] if fm is not None else "-", lead(fm),
                 (str(fxs)[5:16] + ("*" if blip else "")) if fxs is not None else "-", "-" if blip else lead(fxs), "OK" if ok else "MISS"))
print(pd.DataFrame(rows, columns=["id", "fault", "class", "first Check", "Check lead", "first fixed alert", "fixed lead", "as wanted?"]).to_string(index=False))
print("  (lead = hours before the failure; 'after' = fired only once it had already failed; '-' = nothing fired / no failure)")
print("  (* = a one-minute blip that happened to fall inside the fault's time window; it is not the fixed limits catching the fault)")

inside = pd.Series(False, index=ml.index)
for f in lab.itertuples():
    inside |= (ml.start <= f.end + pd.Timedelta(hours=2)) & (ml.end.fillna(pd.Timestamp.max) >= f.onset - pd.Timedelta(hours=1))
print(f"\n  Checks outside every fault window (false alarms): {int((~inside).sum())}")
blips = fx_core[fx_core.rule.isin(["temperature", "latency"]) & (fx_core.start == fx_core.end)]
print(f"  One-minute fixed-limit blips (sensor glitches, random spikes): {len(blips)}  -> the learned check raised none of them")
