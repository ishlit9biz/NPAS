"""Shared settings for the router early-warning prototype.

Everything that is a judgement call lives here so it can be explained and tuned in one place.
"""

# ---- Data layout ------------------------------------------------------------------------------
COLUMNS = [
    "timestamp",
    "wan1_latency_ms", "wan2_latency_ms", "router_latency_ms",
    "wan1_bw_mbps", "wan2_bw_mbps", "lan_bw_mbps",
    "router_temp_c",
    "wan1_up", "wan2_up",
]

STEP_MIN = 1            # sampling interval of the simulated router (minutes)
DAYS = 30               # length of the synthetic data set
TRAIN_DAYS = 18         # first 18 days: healthy behaviour only (the model learns "normal" here)
START = "2026-11-09 00:00"

WAN_CAP_MBPS = 100      # both lines are assumed to have the same capacity
LAN_CAP_MBPS = 1000

# ---- Fixed-threshold baseline -----------------------------------------------------------------
# What an ordinary monitoring tool would alert on. Our system is compared against exactly these.
FIXED = {
    "wan_latency_ms": 100,
    "router_latency_ms": 20,
    "temp_warn_c": 70,
    "temp_crit_c": 75,
    "util_pct": 90,          # WAN utilisation
    "util_minutes": 5,       # ...for this many consecutive minutes
}

# ---- Live pipeline ----------------------------------------------------------------------------
SILENCE_MIN = 3          # no reading for this many minutes -> "router silent" alert
CLEAR_AFTER = 5          # an alert closes after this many consecutive readings back within limits
DEFAULT_SPEED = 24       # simulated minutes per real second (24 = one simulated day per real minute)
DB_PATH = "data/live.db"
CSV_PATH = "data/synthetic.csv"
MERGE_GAP_MIN = {"traffic_wan1_high": 60, "traffic_wan1_low": 60, "traffic_wan2_high": 60, "traffic_wan2_low": 60, "traffic_lan_high": 60, "traffic_lan_low": 60,
                 "utilisation": 15, "drift_temp": 60, "drift_wan1_lat": 60, "drift_wan2_lat": 60, "drift_rtr_lat": 60}
# ^ a repeat of the same alert within this many minutes re-opens the previous one (slow drifts hover around their line, so they get longer)...
MERGE_RULES = ("traffic_wan1_high", "traffic_wan1_low", "traffic_wan2_high", "traffic_wan2_low", "traffic_lan_high", "traffic_lan_low", "utilisation", "drift_temp", "drift_wan1_lat", "drift_wan2_lat", "drift_rtr_lat")   # ...for these rules (busy lines hover around the limit and would otherwise flap)

# ---- Learned expectations (Day 3) -----------------------------------------------------------------
MODEL_PATH = "models/expected.joblib"
CV_BLOCK_DAYS = 3        # healthy days are cut into blocks of 3; each block is predicted by a model that never saw it
ML = {
    "k": 4.0,            # the gap must exceed k x the normal spread (robust sigma measured on held-back healthy days)
    "min_abs": {"temp": 3.0, "wan1_lat": 2.0, "wan2_lat": 3.0, "rtr_lat": 0.5},   # ...and this many units (C or ms)
    "min_rel": {"temp": 0.0, "wan1_lat": 0.15, "wan2_lat": 0.15, "rtr_lat": 0.15},   # ...and at least this fraction of the expected value (not meaningful for degrees C)
    "window": 10,        # persistence: look at the last 10 readings...
    "need": 8,           # ...and require at least 8 of them to be 'too high'
    "clear_after": 10,   # a Check clears after 10 consecutive readings that no longer pass the test
    "warmup": 30,        # readings to ignore after a (re)start while the smoothed traffic settles
    # Temperature has a slow hidden confounder (room temperature), which persistence over minutes cannot filter,
    # so its gap must also beat this multiple of the largest normal gap seen in the healthy days.
    "tail_margin": {"temp": 1.5},
    "trend_window": 120,         # readings used to judge whether a Check is getting worse (2 hours)
    "trend_min_points": 60,
    "trend_min_rise_sigma": 1.5, # the gap must have risen by at least this many normal spreads between the two halves
    "trend_max_hours": 72,       # do not show estimates further away than this
    "coverage_q": 0.995, # judge only where there is plenty of history: load above what 99.5 % of healthy readings stayed under = "outside experience"
}
# the load that drives each signal; if it is higher than ever seen while learning, the learned check pauses
DRIVERS = {"temp": ["total_bw", "total_ewm12", "lan_bw", "lan_ewm12"], "rtr_lat": ["total_bw", "total_ewm12", "lan_bw", "lan_ewm12"],
           "wan1_lat": ["wan1_bw"], "wan2_lat": ["wan2_bw"]}
# signal -> (component, column, label, unit)
SIGNALS = {
    "temp":     ("Router", "router_temp_c",     "Router temperature", "°C"),
    "wan1_lat": ("WAN1",   "wan1_latency_ms",   "WAN 1 latency",      "ms"),
    "wan2_lat": ("WAN2",   "wan2_latency_ms",   "WAN 2 latency",      "ms"),
    "rtr_lat":  ("Router", "router_latency_ms", "Router latency",     "ms"),
}

# the limit an ordinary monitor would alert at, per signal (used for the time-to-limit estimate)
LIMITS = {"temp": FIXED["temp_warn_c"], "wan1_lat": FIXED["wan_latency_ms"], "wan2_lat": FIXED["wan_latency_ms"],
          "rtr_lat": FIXED["router_latency_ms"]}

# ---- Traffic check: unusually high or low traffic (Day 5) --------------------------------------------
# Expected traffic = Random Forest on time of day + weekend only (traffic cannot explain itself).
# All limits below are fixed BEFORE the final test data was made; train_traffic.py derives the two learned numbers
# per signal from the 18 healthy days only. See FROZEN.json for the hashes of everything that was frozen.
TRAFFIC_MODEL_PATH = "models/traffic.joblib"
TRAFFIC = {
    "smooth": 30,          # readings: the ratio is smoothed over about 30 minutes (EWMA) so minute noise and one-sample glitches vanish
    "floor": {"wan1": 5.0, "wan2": 5.0, "lan": 20.0},   # Mbps added to actual and expected, so a quiet night does not make ratios explode
    "margin": 1.15,        # high limit = largest healthy value x 1.15 ; low limit = smallest healthy value x 0.85
    "min_high": 1.5,       # but never call a change smaller than +50 % ...
    "max_low": 0.67,       # ... or -33 % unusual: not worth a person's attention
    "hold": 15,            # the smoothed value must stay beyond the limit for this many consecutive readings
    "clear_after": 15,     # and the Check closes after this many consecutive readings back inside
    "warmup": 30,          # readings to ignore after a (re)start while the smoothing settles
    "lan_high_mode": "gap",   # LAN has additive internal transfers (backups), so its HIGH side is judged in Mbps above expected, not as a ratio
}
TRAFFIC_SIGNALS = {   # signal -> (alert component, column, label, expected-key)
    "wan1": ("WAN1", "wan1_bw_mbps", "WAN 1 traffic", "traf_wan1"),
    "wan2": ("WAN2", "wan2_bw_mbps", "WAN 2 traffic", "traf_wan2"),
    "lan":  ("LAN",  "lan_bw_mbps",  "LAN traffic",   "traf_lan"),
}
