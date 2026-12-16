"""Learn what normal TRAFFIC looks like (time of day + weekend only) and the limits of 'normal'.   python train_traffic.py

Uses ONLY the healthy days 0-17 of data/synthetic.csv. Same discipline as train.py: every healthy block of 3 days is predicted by
a model that never saw it. The smoothed ratio (or, for LAN-high, the smoothed gap) of those out-of-sample predictions tells how far
healthy traffic ever strays; the limits are that extreme x a margin (config.TRAFFIC). Writes models/traffic.joblib.
"""
import json, os
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestRegressor
from config import *
import features

T = TRAFFIC
IDX = [features.NAMES.index(n) for n in ("hour_sin", "hour_cos", "weekend")]
A = 2 / (T["smooth"] + 1)


def ewma(x):
    out, m = np.empty(len(x)), x[0]
    for i, v in enumerate(x):
        m += A * (v - m)
        out[i] = m
    return out


def typical(X, y):
    """Rows to learn from: drops stretches that are far from typical (e.g. a 2-hour backup), as train.py does for one-sample spikes."""
    m = RandomForestRegressor(n_estimators=20, min_samples_leaf=20, n_jobs=-1, random_state=0).fit(X, y)
    r = y - m.predict(X)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    return np.abs(r) <= 6 * max(mad, 1e-6)


def rf():
    return RandomForestRegressor(n_estimators=40, min_samples_leaf=20, n_jobs=-1, random_state=0)


def train_traffic(df, train_days=TRAIN_DAYS, verbose=True):
    t0 = pd.Timestamp(START)
    h = df[df.timestamp < t0 + pd.Timedelta(days=train_days)].reset_index(drop=True)
    X = np.array(features.matrix(h.to_dict("records")))[:, IDX]
    blk = ((h.timestamp - t0).dt.days // CV_BLOCK_DAYS).values
    out = {"models": {}, "limits": {}}
    for s, (comp, col, label, _) in TRAFFIC_SIGNALS.items():
        y = h[col].values
        learn = typical(X, y)
        pred = np.zeros(len(y))
        for b in np.unique(blk):
            te = blk == b
            tr = ~te & learn
            pred[te] = rf().fit(X[tr], y[tr]).predict(X[te])
        f = T["floor"][s]
        ratio = ewma((y + f) / (pred + f))
        gap = ewma(y - pred)
        hi = max(ratio.max() * T["margin"], T["min_high"])
        lo = min(ratio.min() / T["margin"], T["max_low"])
        lim = {"hi": float(hi), "lo": float(lo), "healthy_max_ratio": float(ratio.max()), "healthy_min_ratio": float(ratio.min()),
               "gap_hi": float(gap.max() * T["margin"]), "healthy_max_gap": float(gap.max())}
        out["limits"][s] = lim
        out["models"][s] = rf().fit(X[learn], y[learn])
        if verbose:
            print(f"{label:14} healthy smoothed ratio {ratio.min():.2f} .. {ratio.max():.2f}  ->  low limit {lo:.2f}, high limit {hi:.2f}"
                  + (f";  LAN high is judged by gap: healthy max {gap.max():.0f} Mbps -> limit {lim['gap_hi']:.0f} Mbps" if s == "lan" else ""))
    out["trained_days"] = train_days
    return out


if __name__ == "__main__":
    b = train_traffic(pd.read_csv(CSV_PATH, parse_dates=["timestamp"]))
    joblib.dump(b, TRAFFIC_MODEL_PATH, compress=3)
    json.dump(b["limits"], open("models/traffic_limits.json", "w"), indent=1)
    print("saved", TRAFFIC_MODEL_PATH)
