"""Synthetic router data with labelled faults.

Run:  python3 generator.py            -> data/synthetic.csv, data/faults.csv

Design rules
  * Days 0..TRAIN_DAYS-1 contain only healthy behaviour (plus harmless busy periods and one-sample noise),
    so a model trained there has never seen a fault.
  * Later days contain faults of five kinds (column `cls` in faults.csv):
      precursor      builds up quietly, then ends in a failure   -> should be warned about early
      silent_drift   builds up, never fails, never crosses a fixed limit -> should be flagged "Check"
      explained_load looks bad but is explained by heavy traffic -> should NOT be called unexplained
      glitch         one-sample sensor error                      -> should NOT raise an alert
      sudden         cut or power loss, no warning                -> can only be detected, not predicted
  * Router temperature follows traffic with a lag. Room temperature is NOT a recorded column; a slowly
    changing day-to-day offset stands in for it, so the model cannot explain everything.
"""
import numpy as np
import pandas as pd
from config import *

SEED = 7
PER_DAY = 24 * 60 // STEP_MIN


def at(day, hour=0.0):
    """Sample index of a given day (can be fractional) and hour."""
    return int(round((day + hour / 24.0) * PER_DAY))


def window(n, i0, i1, soft=30):
    w = np.zeros(n)
    w[i0:i1] = 1.0
    if soft > 1:
        k = np.ones(soft) / soft
        w = np.convolve(w, k, mode="same")
    return w


def ramp(n, i0, i1, power=1.0):
    r = np.zeros(n)
    L = i1 - i0
    r[i0:i1] = (np.arange(L) / L) ** power
    r[i1:] = 0.0
    return r


def ar1(rng, n, phi, sigma):
    e = rng.normal(0, sigma, n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def build(seed=SEED):
    rng = np.random.default_rng(seed)
    n = DAYS * PER_DAY
    ts = pd.date_range(START, periods=n, freq=f"{STEP_MIN}min")
    hod = ts.hour.values + ts.minute.values / 60.0
    dow = ts.dayofweek.values
    faults = []

    # ---- demand: working-hours plateau, small evening bump, quieter weekends -------------------
    shape = 0.15 + 0.85 * np.exp(-((hod - 14) ** 2) / (2 * 3.5 ** 2)) + 0.25 * np.exp(-((hod - 21) ** 2) / (2 * 1.5 ** 2))
    shape /= shape.max()
    demand = shape * np.where(dow >= 5, 0.45, 1.0) * (1 + ar1(rng, n, 0.97, 0.012))

    surge = np.zeros(n)           # harmless busy periods: both lines get busier
    for d, h, dur in [(4, 14, 3), (9, 14, 3), (13, 14, 3), (28, 14, 3)]:
        surge += window(n, at(d, h), at(d, h + dur))
    lan_burst = np.zeros(n)       # harmless internal transfers (backups): LAN gets busy
    for d, h, dur in [(6, 2, 2), (12, 3, 2), (16, 1, 2)]:
        lan_burst += window(n, at(d, h), at(d, h + dur))

    # ---- faults: shapes -------------------------------------------------------------------------
    # F01 fan degradation: temperature climbs for ~40 h until thermal shutdown (precursor)
    f01_i0, f01_i1 = at(24, 0), at(25, 16)
    fan_eff = ramp(n, f01_i0, f01_i1, 1.5) * 30.0
    # F02 dust / airflow: slow +10 C over 3 days, never fails (silent drift)
    f02_i0, f02_i1 = at(27, 0), at(30, 0)
    dust_eff = ramp(n, f02_i0, f02_i1, 1.0) * 10.0
    dust_eff[f02_i1 - 1:] = 0
    # F03 WAN 1 degrading: latency x1 -> x3 over 12 h, then the line drops for 5 min (precursor)
    f03_i0, f03_i1 = at(20, 0), at(20, 12)
    w1_deg = ramp(n, f03_i0, f03_i1, 1.3) * 2.0
    # F04 WAN 2 congestion: demand on WAN 2 x1.7 for 36 h (explained load)
    f04_i0, f04_i1 = at(21, 0), at(22, 12)
    w2_cong = window(n, f04_i0, f04_i1) * 0.7
    # F05 router overload: router latency x4.5 and +4 C for 6 h (silent drift)
    f05_i0, f05_i1 = at(26, 12), at(26, 18)
    rtr_over = window(n, f05_i0, f05_i1, soft=60)
    # F06 LAN overload: 700 Mbps internal transfer for 4 h (explained load)
    f06_i0, f06_i1 = at(23, 2), at(23, 6)
    lan_over = window(n, f06_i0, f06_i1, soft=20)
    # F10 WAN 2 latency step x1.8 for 8 h (silent drift, unseen shape)
    f10_i0, f10_i1 = at(26, 0), at(26, 8)
    w2_step = window(n, f10_i0, f10_i1, soft=5)

    # ---- traffic ----------------------------------------------------------------------------------
    d1 = demand * (1 + 0.45 * surge)
    d2 = demand * (1 + 0.45 * surge) * (1 + w2_cong)
    wan1_dem = 0.55 * 130 * d1 * (1 + 0.05 * rng.standard_normal(n))
    wan2_dem = 0.45 * 130 * d2 * (1 + 0.05 * rng.standard_normal(n))
    cap = 0.995 * WAN_CAP_MBPS
    wan1_bw = np.clip(wan1_dem, 0.5, cap)
    wan2_bw = np.clip(wan2_dem, 0.5, cap)
    u1, u2 = wan1_bw / WAN_CAP_MBPS, wan2_bw / WAN_CAP_MBPS
    lan = (1.25 * (wan1_bw + wan2_bw) * (1 + 0.05 * rng.standard_normal(n))
           + 40 * demand * (1 + 0.2 * rng.standard_normal(n))
           + 450 * lan_burst + 700 * lan_over)
    lan = np.clip(lan, 1, LAN_CAP_MBPS)

    # ---- latency ----------------------------------------------------------------------------------
    def wan_lat(base, u, mult):
        return base * (1 + 25 * np.maximum(0, u - 0.75) ** 2) * mult * (1 + 0.04 * rng.standard_normal(n)) + np.abs(0.3 * rng.standard_normal(n))

    lat1 = wan_lat(12, u1, 1 + w1_deg)
    lat2 = wan_lat(18, u2, 1 + 0.8 * w2_step)
    rlat = (1.0 + 0.012 * (wan1_bw + wan2_bw) + 0.004 * lan) * (1 + 0.06 * rng.standard_normal(n)) * (1 + 3.5 * rtr_over)

    # harmless one-sample spikes, about 1.2 per day per series
    for arr in (lat1, lat2, rlat):
        k = rng.poisson(1.2 * DAYS)
        idx = rng.choice(n, k, replace=False)
        arr[idx] *= rng.uniform(3, 6, k)

    # ---- temperature (sequential: first-order lag, and fan fault can end in a shutdown) --------------
    day_off = np.repeat(ar1(rng, DAYS + 1, 0.6, 0.9), PER_DAY)[:n]      # hidden room temperature
    target = (40 + 0.075 * (wan1_bw + wan2_bw) + 0.010 * lan + 1.5 * np.sin(2 * np.pi * (hod - 15) / 24)
              + day_off + dust_eff + 4.0 * rtr_over)
    T = np.zeros(n)
    T[0] = target[0]
    gone = np.zeros(n, dtype=bool)        # rows with no reading at all (router off / power loss)
    fan_fail = None
    fan_on = True
    for i in range(1, n):
        tg = target[i] + (fan_eff[i] if fan_on else 0.0)
        T[i] = T[i - 1] + (tg - T[i - 1]) / 12.0
        if fan_on and f01_i0 <= i < f01_i1 and T[i] >= FIXED["temp_crit_c"]:
            fan_fail = i
            fan_on = False                # fan replaced after the shutdown
            gone[i:i + 20] = True
            T[i:i + 20] = target[i:i + 20]
    T = T + 0.25 * rng.standard_normal(n)
    assert fan_fail is not None, "fan fault never reached the shutdown temperature"

    # ---- status and sudden events -------------------------------------------------------------------
    up1 = np.ones(n, dtype=int)
    up2 = np.ones(n, dtype=int)
    # F03 ends with a 5-minute drop of WAN 1
    up1[f03_i1:f03_i1 + 5] = 0
    # F08 sudden WAN 1 cut, 45 min
    f08_i0 = at(19, 12)
    up1[f08_i0:f08_i0 + 45] = 0
    # F09 power loss: nothing is reported for 20 min
    f09_i0 = at(23, 12)
    gone[f09_i0:f09_i0 + 20] = True

    # ---- glitches: single wrong sensor readings -------------------------------------------------------
    g_idx = [at(18, 7), at(18, 17), at(19, 5)]
    for j, gi in enumerate(g_idx):
        T[gi] = [90.5, 94.0, 88.5][j]
    lat2[at(22, 20)] = 850.0

    df = pd.DataFrame({
        "timestamp": ts,
        "wan1_latency_ms": lat1, "wan2_latency_ms": lat2, "router_latency_ms": rlat,
        "wan1_bw_mbps": wan1_bw, "wan2_bw_mbps": wan2_bw, "lan_bw_mbps": lan,
        "router_temp_c": T, "wan1_up": up1, "wan2_up": up2})
    down1 = df["wan1_up"] == 0
    df.loc[down1, ["wan1_latency_ms"]] = np.nan
    df.loc[down1, "wan1_bw_mbps"] = 0.0

    # a few random single-row dropouts in healthy-looking time (0.05 %), as real collectors have
    drop = rng.random(n) < 0.0005
    gone |= drop

    # ---- labels -------------------------------------------------------------------------------------
    t = lambda i: ts[i]
    F = faults.append
    F(dict(fault_id="G1-G3", kind="sensor_glitch", component="Router", cls="glitch", shape="one-sample",
           onset=t(g_idx[0]), failure="", end=t(g_idx[2]), note="three isolated temperature readings of 88-94 C"))
    F(dict(fault_id="G4", kind="latency_glitch", component="WAN2", cls="glitch", shape="one-sample",
           onset=t(at(22, 20)), failure="", end=t(at(22, 20)), note="one WAN 2 latency reading of 850 ms"))
    F(dict(fault_id="F08", kind="wan1_cut", component="WAN1", cls="sudden", shape="step",
           onset=t(f08_i0), failure=t(f08_i0), end=t(f08_i0 + 45), note="WAN 1 down 45 min with no warning"))
    F(dict(fault_id="F03", kind="wan1_degrading", component="WAN1", cls="precursor", shape="ramp",
           onset=t(f03_i0), failure=t(f03_i1), end=t(f03_i1 + 5), note="WAN 1 latency rises x1 to x3 over 12 h, then drops 5 min"))
    F(dict(fault_id="F04", kind="wan2_congestion", component="WAN2", cls="explained_load", shape="window",
           onset=t(f04_i0), failure="", end=t(f04_i1), note="WAN 2 demand x1.7 for 36 h; latency is high because the line is full"))
    F(dict(fault_id="F06", kind="lan_overload", component="LAN", cls="explained_load", shape="window",
           onset=t(f06_i0), failure="", end=t(f06_i1), note="700 Mbps internal transfer for 4 h"))
    F(dict(fault_id="F09", kind="power_loss", component="Router", cls="sudden", shape="step",
           onset=t(f09_i0), failure=t(f09_i0), end=t(f09_i0 + 20), note="no readings at all for 20 min"))
    F(dict(fault_id="F01", kind="fan_degradation", component="Router", cls="precursor", shape="ramp",
           onset=t(f01_i0), failure=t(fan_fail), end=t(fan_fail + 20), note="temperature climbs for ~40 h until thermal shutdown"))
    F(dict(fault_id="F10", kind="wan2_latency_step", component="WAN2", cls="silent_drift", shape="step",
           onset=t(f10_i0), failure="", end=t(f10_i1), note="WAN 2 latency x1.8 for 8 h, below any fixed limit"))
    F(dict(fault_id="F05", kind="router_overload", component="Router", cls="silent_drift", shape="window",
           onset=t(f05_i0), failure="", end=t(f05_i1), note="router latency x4.5 and +4 C for 6 h, below fixed limits"))
    F(dict(fault_id="F02", kind="dust_airflow", component="Router", cls="silent_drift", shape="ramp",
           onset=t(f02_i0), failure="", end=t(f02_i1 - 1), note="temperature drifts +10 C over 3 days, never fails"))
    lab = pd.DataFrame(faults).sort_values("onset").reset_index(drop=True)

    out = df.loc[~gone].reset_index(drop=True)
    for c in COLUMNS[1:8]:
        out[c] = out[c].round(2)
    return out, lab


if __name__ == "__main__":
    data, labels = build()
    data.to_csv("data/synthetic.csv", index=False)
    labels.to_csv("data/faults.csv", index=False)
    print(f"{len(data):,} rows written ({data.timestamp.min()} -> {data.timestamp.max()})")
    print(labels[["fault_id", "kind", "cls", "onset", "failure", "end"]].to_string(index=False))
