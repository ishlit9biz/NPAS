"""The NEW test set for the final evaluation.   python generator_test.py  ->  data/final_test.csv, data/final_faults.csv

Different seed, different harmless busy periods, different faults and timings from generator.py. Days 0-17 are healthy again
(new noise), days 18-29 hold the faults. The `expect` column says in advance what a correct system does; it was written
before the system was ever run on this data (see FROZEN.json for what was frozen first).

  cls            what it is                                                 expect (rule that should fire)
  traffic_high   traffic far above usual, nothing near a fixed limit        traffic_<line>_high
  traffic_low    traffic far below usual, line still answers                traffic_<line>_low
  precursor      builds up, ends in a failure                              drift_*  BEFORE the failure
  silent_drift   builds up quietly, never fails                           drift_*
  subtle         a change smaller than the +50 % the system ignores by design   not scored (either outcome is reported)
  benign         harmless busy period / backup, seen in healthy history   nothing
  glitch         one-sample sensor error                                   nothing
  sudden         cut or power loss                                         nothing learned (fixed limits only)
"""
import numpy as np
import pandas as pd
from config import *
from generator import at, window, ramp, ar1

SEED = 2024
PER_DAY = 24 * 60 // STEP_MIN


def build(seed=SEED):
    rng = np.random.default_rng(seed)
    n = DAYS * PER_DAY
    ts = pd.date_range(START, periods=n, freq=f"{STEP_MIN}min")
    hod = ts.hour.values + ts.minute.values / 60.0
    dow = ts.dayofweek.values
    L = []

    shape = 0.15 + 0.85 * np.exp(-((hod - 14) ** 2) / (2 * 3.5 ** 2)) + 0.25 * np.exp(-((hod - 21) ** 2) / (2 * 1.5 ** 2))
    shape /= shape.max()
    demand = shape * np.where(dow >= 5, 0.45, 1.0) * (1 + ar1(rng, n, 0.97, 0.012))

    SURGES = [(2, 15, 2), (7, 13, 4), (11, 14, 3), (16, 11, 2), (23, 14, 3)]      # harmless busy periods (+45 % on both lines)
    BACKUPS = [(3, 1, 2), (8, 2, 3), (13, 3, 2), (24, 2, 2)]                       # harmless internal transfers (+450 Mbps on the LAN)
    surge = sum(window(n, at(d, h), at(d, h + u)) for d, h, u in SURGES)
    backup = sum(window(n, at(d, h), at(d, h + u)) for d, h, u in BACKUPS)

    # ---- the faults (day 18 = Fri 27 Nov) -----------------------------------------------------------------------
    w = lambda d, h0, d2, h1, soft=30: window(n, at(d, h0), at(d2, h1), soft)
    t_n5 = w(21, 10, 21, 16)           # T05 both lines drop to 30 %
    t_n1 = w(21, 23, 22, 5)            # T01 WAN 1 traffic x4 overnight
    t_n2 = w(22, 9, 22, 17)            # T02 WAN 2 traffic falls to 12 %
    t_n4 = w(23, 8, 23, 13)            # T04 LAN traffic falls to 10 %
    t_n3 = w(25, 10, 25, 13, 20)       # T03 +650 Mbps internal storm
    t_n6 = w(26, 8, 26, 16)            # T06 WAN 1 traffic x1.35 (below the +50 % the system ignores)
    f_i0, f_i1 = at(28, 4), at(29, 12)  # T07 fan degradation (ends in shutdown)
    fan_eff = ramp(n, f_i0, f_i1, 1.3) * 30.0
    d_i0, d_i1 = at(24, 6), at(24, 16)  # T08 WAN 2 degrading: latency x1 -> x2.6 over 10 h, then drops 4 min
    w2_deg = ramp(n, d_i0, d_i1, 1.2) * 1.6
    t_n9 = w(20, 14, 20, 19, 60)       # T09 router overload (light): latency x3, +3 C
    cut_i0 = at(19, 15)                # T10 WAN 2 cut, 30 min
    pl_i0 = at(27, 20)                 # T11 power loss, 15 min

    fac1 = (1 + 3.0 * t_n1) * (1 - 0.70 * t_n5) * (1 + 0.35 * t_n6)
    fac2 = (1 - 0.88 * t_n2) * (1 - 0.70 * t_n5)
    d1 = demand * (1 + 0.45 * surge) * fac1
    d2 = demand * (1 + 0.45 * surge) * fac2
    cap = 0.995 * WAN_CAP_MBPS
    w1 = np.clip(0.55 * 130 * d1 * (1 + 0.05 * rng.standard_normal(n)), 0.5, cap)
    w2 = np.clip(0.45 * 130 * d2 * (1 + 0.05 * rng.standard_normal(n)), 0.5, cap)
    u1, u2 = w1 / WAN_CAP_MBPS, w2 / WAN_CAP_MBPS
    lan = (1.25 * (w1 + w2) * (1 + 0.05 * rng.standard_normal(n)) + 40 * demand * (1 + 0.2 * rng.standard_normal(n))
           + 450 * backup + 650 * t_n3)
    lan = np.clip(lan * (1 - 0.90 * t_n4), 1, LAN_CAP_MBPS)

    def wan_lat(base, u, mult):
        return base * (1 + 25 * np.maximum(0, u - 0.75) ** 2) * mult * (1 + 0.04 * rng.standard_normal(n)) + np.abs(0.3 * rng.standard_normal(n))
    lat1 = wan_lat(12, u1, 1.0)
    lat2 = wan_lat(18, u2, 1 + w2_deg)
    rlat = (1.0 + 0.012 * (w1 + w2) + 0.004 * lan) * (1 + 0.06 * rng.standard_normal(n)) * (1 + 2.0 * t_n9)
    for arr in (lat1, lat2, rlat):
        k = rng.poisson(1.2 * DAYS)
        idx = rng.choice(n, k, replace=False)
        arr[idx] *= rng.uniform(3, 6, k)

    day_off = np.repeat(ar1(rng, DAYS + 1, 0.6, 0.9), PER_DAY)[:n]
    target = (40 + 0.075 * (w1 + w2) + 0.010 * lan + 1.5 * np.sin(2 * np.pi * (hod - 15) / 24) + day_off + 3.0 * t_n9)
    T = np.zeros(n); T[0] = target[0]
    gone = np.zeros(n, dtype=bool)
    fan_fail, fan_on = None, True
    for i in range(1, n):
        tg = target[i] + (fan_eff[i] if fan_on else 0.0)
        T[i] = T[i - 1] + (tg - T[i - 1]) / 12.0
        if fan_on and f_i0 <= i < f_i1 and T[i] >= FIXED["temp_crit_c"]:
            fan_fail, fan_on = i, False
            gone[i:i + 20] = True
            T[i:i + 20] = target[i:i + 20]
    T = T + 0.25 * rng.standard_normal(n)
    assert fan_fail is not None, "fan fault never reached the shutdown temperature"

    up1, up2 = np.ones(n, dtype=int), np.ones(n, dtype=int)
    up2[d_i1:d_i1 + 4] = 0
    up2[cut_i0:cut_i0 + 30] = 0
    gone[pl_i0:pl_i0 + 15] = True

    g_temp = [at(18, 13), at(19, 2)]                  # glitches: one wrong reading each
    T[g_temp[0]], T[g_temp[1]] = 91.0, 87.5
    g_lat = at(20, 3); lat1[g_lat] = 640.0
    g_bw1, g_lan = at(19, 11), at(20, 22)
    w1[g_bw1] = 0.0                                   # one reading of "no traffic" on a line that is up
    lan[g_lan] = 1000.0                               # one reading of "LAN full"

    df = pd.DataFrame({"timestamp": ts, "wan1_latency_ms": lat1, "wan2_latency_ms": lat2, "router_latency_ms": rlat,
                       "wan1_bw_mbps": w1, "wan2_bw_mbps": w2, "lan_bw_mbps": lan, "router_temp_c": T, "wan1_up": up1, "wan2_up": up2})
    for k in (1, 2):
        d = df[f"wan{k}_up"] == 0
        df.loc[d, f"wan{k}_latency_ms"] = np.nan
        df.loc[d, f"wan{k}_bw_mbps"] = 0.0
    gone |= rng.random(n) < 0.0005

    t = lambda i: ts[i]
    def F(fid, kind, comp, cls, expect, onset, end, note, failure=""):
        L.append(dict(fault_id=fid, kind=kind, component=comp, cls=cls, expect=expect, onset=onset, failure=failure, end=end, note=note))
    F("T01", "wan1_night_surge", "WAN1", "traffic_high", "traffic_wan1_high", t(at(21, 23)), t(at(22, 5)), "WAN 1 traffic x4 for 6 h overnight (about 45 Mbps instead of 11); no limit near")
    F("T02", "wan2_traffic_drop", "WAN2", "traffic_low", "traffic_wan2_low", t(at(22, 9)), t(at(22, 17)), "WAN 2 traffic falls to 12 % for 8 h; line up, latency normal")
    F("T03", "lan_storm", "LAN", "traffic_high", "traffic_lan_high", t(at(25, 10)), t(at(25, 13)), "+650 Mbps internal traffic for 3 h")
    F("T04", "lan_uplink_failing", "LAN", "traffic_low", "traffic_lan_low", t(at(23, 8)), t(at(23, 13)), "LAN traffic falls to 10 % for 5 h on a weekday morning")
    F("T05", "both_wan_low", "WAN1+WAN2", "traffic_low", "traffic_wan1_low|traffic_wan2_low", t(at(21, 10)), t(at(21, 16)), "both lines fall to 30 % for 6 h on a weekday")
    F("T06", "wan1_mild_rise", "WAN1", "subtle", "informational", t(at(26, 8)), t(at(26, 16)), "WAN 1 traffic x1.35 for 8 h (smaller than the +50 % the system ignores by design)")
    F("T07", "fan_degradation", "Router", "precursor", "drift_temp", t(f_i0), t(fan_fail + 20), "temperature climbs for ~32 h until thermal shutdown", failure=t(fan_fail))
    F("T08", "wan2_degrading", "WAN2", "precursor", "drift_wan2_lat", t(d_i0), t(d_i1 + 4), "WAN 2 latency x1 to x2.6 over 10 h, then drops 4 min", failure=t(d_i1))
    F("T09", "router_overload_light", "Router", "silent_drift", "drift_rtr_lat|drift_temp", t(at(20, 14)), t(at(20, 19)), "router latency x3 and +3 C for 5 h (Sunday)")
    F("T10", "wan2_cut", "WAN2", "sudden", "none", t(cut_i0), t(cut_i0 + 30), "WAN 2 down 30 min with no warning", failure=t(cut_i0))
    F("T11", "power_loss", "Router", "sudden", "none", t(pl_i0), t(pl_i0 + 15), "no readings for 15 min", failure=t(pl_i0))
    F("G5", "temp_glitch", "Router", "glitch", "none", t(g_temp[0]), t(g_temp[0]), "one temperature reading of 91 C")
    F("G6", "temp_glitch", "Router", "glitch", "none", t(g_temp[1]), t(g_temp[1]), "one temperature reading of 87.5 C")
    F("G7", "latency_glitch", "WAN1", "glitch", "none", t(g_lat), t(g_lat), "one WAN 1 latency reading of 640 ms")
    F("G8", "traffic_glitch", "WAN1", "glitch", "none", t(g_bw1), t(g_bw1), "one WAN 1 traffic reading of 0 Mbps while the line is up")
    F("G9", "lan_glitch", "LAN", "glitch", "none", t(g_lan), t(g_lan), "one LAN reading of 1000 Mbps")
    for k, (d, h, u) in enumerate(SURGES):
        if d >= TRAIN_DAYS:
            F(f"B{k + 1}", "busy_period", "WAN1+WAN2", "benign", "none", t(at(d, h)), t(at(d, h + u)), "both lines +45 % for 3 h; also present in the healthy history")
    for k, (d, h, u) in enumerate(BACKUPS):
        if d >= TRAIN_DAYS:
            F(f"K{k + 1}", "backup", "LAN", "benign", "none", t(at(d, h)), t(at(d, h + u)), "+450 Mbps internal transfer for 2 h; also present in the healthy history")
    lab = pd.DataFrame(L).sort_values("onset").reset_index(drop=True)
    out = df.loc[~gone].reset_index(drop=True)
    for c in COLUMNS[1:8]:
        out[c] = out[c].round(2)
    return out, lab


if __name__ == "__main__":
    data, lab = build()
    data.to_csv("data/final_test.csv", index=False)
    lab.to_csv("data/final_faults.csv", index=False)
    print(f"{len(data):,} rows ({data.timestamp.min()} -> {data.timestamp.max()})")
    print(lab[["fault_id", "kind", "cls", "expect", "onset", "end"]].to_string(index=False))
