"""Does an Isolation Forest add anything to the current learned check?   python experiment_iforest.py

Idea: look at the four gaps (temperature, WAN 1, WAN 2, router latency; each in units of its normal spread,
bad direction only) TOGETHER. The Isolation Forest learns what a normal combination looks like on the healthy days
and scores how isolated a new combination is. It could catch several small deviations that are individually
below the Check threshold.

KEEP-OR-DROP RULE (fixed before running):
  keep  only if  (1) it raises no false alert on the unseen healthy days or outside the fault windows, AND
                 (2) it either fires at least 1 hour BEFORE the current check on some fault, or catches a fault the current check misses.
  otherwise drop it and say so.
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from engine import Engine
from config import *
import features
import train as T

df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
lab = pd.read_csv("data/faults.csv", parse_dates=["onset", "failure", "end"])
t0 = pd.Timestamp(START)
SIG = list(SIGNALS)


def z_matrix(bundle, d):
    """Gap of each signal in units of its normal spread, bad direction only; 0 where the check would be paused."""
    X = np.array(features.matrix(d.to_dict("records")))
    Z = np.zeros((len(d), len(SIG)))
    for j, s in enumerate(SIG):
        y = d[SIGNALS[s][1]].values
        gap = y - bundle["models"][s].predict(X)
        z = np.clip(gap / bundle["sigma"][s], 0, None)
        z[np.isnan(y)] = 0
        for drv in DRIVERS[s]:
            z[X[:, features.NAMES.index(drv)] > bundle["ranges"][drv]] = 0
        Z[:, j] = z
    return Z


def healthy_z(bundle):
    G = np.column_stack([np.nan_to_num(bundle["gaps"][s], nan=0.0) / bundle["sigma"][s] for s in SIG])
    return np.clip(G, 0, None)


def iforest(Zh):
    m = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(Zh)
    return m, float(np.quantile(m.decision_function(Zh), 0.001))      # alarm line: rarest 0.1 % of healthy readings


def alerts(times, flag, need=ML["need"], window=ML["window"], merge_min=60):
    pers = pd.Series(flag.astype(int)).rolling(window).sum().values >= need
    out, cur = [], None
    for t, p in zip(pd.DatetimeIndex(times), pers):
        if p:
            if cur and (t - cur[1]).total_seconds() / 60 <= merge_min:
                cur[1] = t
            else:
                cur = [t, t]; out.append(cur)
    return out


# ---- Part A: unseen healthy days -----------------------------------------------------------------------------------------
b15 = T.train(df, train_days=15, verbose=False)
m15, thr15 = iforest(healthy_z(b15))
d = df[df.timestamp < t0 + pd.Timedelta(days=18)].reset_index(drop=True)
Zd = z_matrix(b15, d)
unseen = (d.timestamp >= t0 + pd.Timedelta(days=15)).values
sc = m15.decision_function(Zd)
A = alerts(d.timestamp[unseen].values, (sc < thr15)[unseen])
print(f"PART A  unseen healthy days 15-17: Isolation Forest alerts = {len(A)}  (share of single readings over the line: {(sc[unseen] < thr15).mean() * 100:.2f}%)\n")

# ---- Part B: the test period -------------------------------------------------------------------------------------------------
bundle = joblib.load(MODEL_PATH)
mi, thr = iforest(healthy_z(bundle))
Zt = z_matrix(bundle, df)
test = (df.timestamp >= t0 + pd.Timedelta(days=TRAIN_DAYS)).values
sc = mi.decision_function(Zt)
IF = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in alerts(df.timestamp[test].values, (sc < thr)[test])]

e = Engine(db=":memory:", fresh=True, speed=0); e.advance(10 ** 7)
RF = [(pd.Timestamp(a["start"]), pd.Timestamp(a["end"]) if a["end"] else pd.Timestamp.max) for a in e.store.alerts(2000) if a["rule"].startswith("drift_")]

rows, keep_early, keep_extra = [], False, False
for f in lab.itertuples():
    lo, hi = f.onset - pd.Timedelta(hours=1), f.end + pd.Timedelta(hours=2)
    r = [s for s, en in RF if s <= hi and en >= lo]
    i = [s for s, en in IF if s <= hi and en >= lo]
    rf_t, if_t = (min(r) if r else None), (min(i) if i else None)
    note = ""
    if if_t is not None and rf_t is None and f.cls in ("precursor", "silent_drift"):
        note, keep_extra = "IF finds what the check misses", True
    elif if_t is not None and rf_t is not None and (rf_t - if_t) >= pd.Timedelta(hours=1):
        note, keep_early = f"IF earlier by {(rf_t - if_t).total_seconds() / 3600:.1f} h", True
    elif if_t is not None and f.cls in ("explained_load", "glitch", "sudden"):
        note = "IF fires where nothing should"
    rows.append((f.fault_id, f.kind, f.cls, str(rf_t)[5:16] if rf_t is not None else "-", str(if_t)[5:16] if if_t is not None else "-", note))
print(pd.DataFrame(rows, columns=["id", "fault", "class", "current check", "Isolation Forest", "note"]).to_string(index=False))
outside = [s for s, en in IF if not any(s <= f.end + pd.Timedelta(hours=2) and en >= f.onset - pd.Timedelta(hours=1) for f in lab.itertuples())]
bad_class = [r for r in rows if r[5] == "IF fires where nothing should"]
print(f"\n  Isolation Forest alerts outside every fault window: {len(outside)}; where nothing should fire: {len(bad_class)}")
clean = len(A) == 0 and not outside and not bad_class
print(f"\nVERDICT: clean={clean}, earlier-by-1h={keep_early}, finds-extra={keep_extra}  ->  " +
      ("KEEP" if clean and (keep_early or keep_extra) else "DROP (adds nothing the current check lacks)"))
