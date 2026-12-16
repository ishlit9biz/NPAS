"""Learn what 'normal' looks like from the healthy days.   Run:  python train.py

For four signals (router temperature, WAN 1 latency, WAN 2 latency, router latency) a Random Forest learns the
value to expect given current traffic and time of day. Steps:
  1. Mark rare one-off spikes in the healthy data (rows whose error is huge) so they are not learned.
  2. Cut the 18 healthy days into blocks of 3. Each block is predicted by a model that never saw it.
     How far reality strays from those predictions, over ALL 18 days (so day-to-day room-temperature
     swings are included), is the 'normal spread' (robust sigma). Everything later is judged against it.
  3. Compare with two naive guesses, so we can see whether the learning adds anything.
  4. Fit on all 18 healthy days and save.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from config import *
import features

TARGETS = {s: v[1] for s, v in SIGNALS.items()}


def rows_of(df):
    return df.to_dict("records")


def fit_one(X, y, seed=0):
    """Random Forest, then drop rows with a huge error (one-off spikes) and refit."""
    def rf():
        return RandomForestRegressor(n_estimators=60, min_samples_leaf=15, n_jobs=-1, random_state=seed)
    m = rf().fit(X, y)
    r = y - m.predict(X)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    keep = np.abs(r) <= 6 * max(mad, 1e-6)
    m = rf().fit(X[keep], y[keep])
    return m, int((~keep).sum())


def spike_mask(X, y):
    """True for rows to learn from. A quick forest flags rows whose error is huge (one-off spikes)."""
    m = RandomForestRegressor(n_estimators=20, min_samples_leaf=15, n_jobs=-1, random_state=0).fit(X, y)
    r = y - m.predict(X)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    return np.abs(r) <= 6 * max(mad, 1e-6)


def new_rf(seed=0):
    return RandomForestRegressor(n_estimators=40, min_samples_leaf=20, n_jobs=-1, random_state=seed)


def train(df, train_days=TRAIN_DAYS, block=CV_BLOCK_DAYS, verbose=True):
    t0 = pd.Timestamp(START)
    healthy = df[df.timestamp < t0 + pd.Timedelta(days=train_days)].reset_index(drop=True)
    X = np.array(features.matrix(rows_of(healthy)))
    blk = ((healthy.timestamp - t0).dt.days // block).values
    hh = healthy.assign(h=healthy.timestamp.dt.hour, w=(healthy.timestamp.dt.dayofweek >= 5))
    report, sigma, models, gaps, exp_peak, exp_profile = {}, {}, {}, {}, {}, {}
    for sig, col in TARGETS.items():
        y = healthy[col].values
        ok = ~np.isnan(y)
        learn = ok.copy()
        learn[ok] = spike_mask(X[ok], y[ok])
        res, naive_h, naive_c = np.full(len(y), np.nan), np.full(len(y), np.nan), np.full(len(y), np.nan)
        for b in np.unique(blk):
            te, tr = (blk == b) & ok, (blk != b) & learn
            m = new_rf().fit(X[tr], y[tr])
            res[te] = y[te] - m.predict(X[te])
            by_hour = hh[tr].groupby(["w", "h"])[col].median()
            naive_h[te] = y[te] - np.array([by_hour[(w, h)] for w, h in zip(hh.w[te], hh.h[te])])
            naive_c[te] = y[te] - np.median(y[tr])
        r = res[ok]
        gaps[sig] = res.copy()
        exp_peak[sig] = float(np.quantile((y - res)[ok], 0.99))     # expected value at the busiest times of the healthy days
        prof = np.zeros((2, 24))                                      # usual expected value by [weekend][hour of day]
        pred = pd.Series((y - res)[ok]); g = hh[ok].reset_index(drop=True)
        for w in (0, 1):
            for hr in range(24):
                sel = (g.w == bool(w)) & (g.h == hr)
                prof[w, hr] = float(pred[sel.values].median()) if sel.any() else float(pred.median())
        exp_profile[sig] = prof
        mad = np.median(np.abs(r - np.median(r))) * 1.4826
        report[sig] = {"mae_model": float(np.mean(np.abs(r))), "mae_time_of_day_only": float(np.mean(np.abs(naive_h[ok]))),
                       "mae_constant": float(np.mean(np.abs(naive_c[ok]))), "sigma": float(mad),
                       "p999_error": float(np.quantile(r, 0.999)), "bias": float(np.median(r)),
                       "spikes_ignored": int((ok & ~learn).sum())}
        sigma[sig] = float(mad)
        models[sig] = new_rf().fit(X[learn], y[learn])        # final model: all healthy days
    if verbose:
        print(f"Trained on {len(healthy):,} healthy readings (days 0-{train_days - 1}). "
              f"Errors below are out-of-sample: each block of {block} days predicted by a model that never saw it.\n")
        print(f"{'signal':9} {'model error':>12} {'time-of-day only':>17} {'constant guess':>15} {'normal spread':>14} {'99.9% of errors <':>18}")
        for s, r in report.items():
            u = SIGNALS[s][3]
            print(f"{s:9} {r['mae_model']:9.2f} {u:>3} {r['mae_time_of_day_only']:14.2f} {u:>3} {r['mae_constant']:12.2f} {u:>3} {r['sigma']:11.2f} {u:>3} {r['p999_error']:15.2f} {u:>3}")
    ranges = {n: float(np.quantile(X[:, features.NAMES.index(n)], ML["coverage_q"])) for n in sorted({d for v in DRIVERS.values() for d in v})}
    if verbose:
        print("\nLoad level above which there is too little history to judge (99.5th percentile):", {k: round(v) for k, v in ranges.items()})
    return {"models": models, "sigma": sigma, "ranges": ranges, "exp_peak": exp_peak, "exp_profile": exp_profile, "gaps": gaps, "features": features.NAMES, "report": report,
            "trained_days": train_days, "rows": len(healthy)}


if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    bundle = train(df)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"\nsaved {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB)")
    json.dump({"sigma": bundle["sigma"], "report": bundle["report"]}, open("models/training_report.json", "w"), indent=1)
