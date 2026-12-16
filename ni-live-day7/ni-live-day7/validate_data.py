"""Sanity checks on the synthetic data. Prints a report and saves data/overview.png."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *

df = pd.read_csv("data/synthetic.csv", parse_dates=["timestamp"])
lab = pd.read_csv("data/faults.csv", parse_dates=["onset", "failure", "end"])
split = pd.Timestamp(START) + pd.Timedelta(days=TRAIN_DAYS)
train, test = df[df.timestamp < split], df[df.timestamp >= split]

print("== Training period (healthy) ==")
cols = [c for c in COLUMNS[1:8]]
print(train[cols].describe(percentiles=[.5, .99]).loc[["min", "50%", "99%", "max"]].round(1).T.to_string())
print("WAN utilisation 99th pct: WAN1 %.0f%%  WAN2 %.0f%%" % (train.wan1_bw_mbps.quantile(.99), train.wan2_bw_mbps.quantile(.99)))

# fixed-threshold alert flags (what an ordinary tool would raise)
F = FIXED
def fixed_flags(d):
    u1 = d.wan1_bw_mbps / WAN_CAP_MBPS * 100
    u2 = d.wan2_bw_mbps / WAN_CAP_MBPS * 100
    run = lambda s: s.rolling(F["util_minutes"]).min().fillna(0) > 0
    return pd.DataFrame({
        "timestamp": d.timestamp,
        "temp": d.router_temp_c >= F["temp_warn_c"],
        "wan1_lat": d.wan1_latency_ms >= F["wan_latency_ms"],
        "wan2_lat": d.wan2_latency_ms >= F["wan_latency_ms"],
        "rtr_lat": d.router_latency_ms >= F["router_latency_ms"],
        "util": run(u1 >= F["util_pct"]) | run(u2 >= F["util_pct"]),
        "down": d.wan1_up == 0}).set_index("timestamp")

ff = fixed_flags(df)
print("\n== Fixed-threshold alerts in the training period (should be few: one-sample noise) ==")
print(ff[ff.index < split].sum().to_string())

print("\n== Per fault: do fixed limits fire inside the fault window? ==")
rows = []
for _, f in lab.iterrows():
    w = ff[(ff.index >= f.onset) & (ff.index <= f.end)]
    fired = w.sum()
    fired = fired[fired > 0].to_dict()
    first = w.any(axis=1)
    first_t = first[first].index.min() if first.any() else None
    lead = (f.failure - first_t) if (pd.notna(f.failure) and first_t is not None) else None
    rows.append((f.fault_id, f.cls, fired or "none", str(first_t)[:16] if first_t is not None else "-",
                 str(lead)[:12] if lead is not None else "-"))
print(pd.DataFrame(rows, columns=["fault", "class", "fixed limits fired (readings)", "first fire", "lead before failure"]).to_string(index=False))

# does temperature really follow traffic? (the premise of 'expected vs actual')
h = train.copy()
h["traffic"] = h.wan1_bw_mbps + h.wan2_bw_mbps
print("\ncorrelation temp~traffic (training): %.2f" % h.router_temp_c.corr(h.traffic))

# ---- picture for a quick look ----------------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
ax[0].plot(df.timestamp, df.router_temp_c, lw=.5); ax[0].axhline(F["temp_warn_c"], c="r", ls="--", lw=.8); ax[0].set_ylabel("router temp C")
ax[1].plot(df.timestamp, df.wan1_latency_ms, lw=.5, label="WAN1"); ax[1].plot(df.timestamp, df.wan2_latency_ms, lw=.5, label="WAN2"); ax[1].set_ylim(0, 150); ax[1].legend(loc="upper left"); ax[1].set_ylabel("WAN latency ms")
ax[2].plot(df.timestamp, df.router_latency_ms, lw=.5, c="g"); ax[2].set_ylim(0, 30); ax[2].set_ylabel("router latency ms")
ax[3].plot(df.timestamp, df.wan1_bw_mbps + df.wan2_bw_mbps, lw=.5, label="WAN total"); ax[3].plot(df.timestamp, df.lan_bw_mbps, lw=.5, label="LAN"); ax[3].legend(loc="upper left"); ax[3].set_ylabel("Mbps")
for a in ax:
    a.axvline(split, c="k", lw=1)
    for _, f in lab.iterrows():
        a.axvspan(f.onset, f.end + pd.Timedelta(hours=1), color={"precursor": "orange", "silent_drift": "purple", "explained_load": "gray", "glitch": "red", "sudden": "black"}[f.cls], alpha=.15)
plt.tight_layout(); plt.savefig("data/overview.png", dpi=90)
print("\nsaved data/overview.png")
