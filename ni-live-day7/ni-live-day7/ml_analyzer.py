"""Fixed limits + learned expectations.

On top of the ordinary fixed-limit rules, each reading is compared with what the model expects for the
current traffic and time of day. A reading is 'too high' when the gap is
    - at least k x the normal spread (measured on healthy days),
    - at least a minimum number of degrees / milliseconds, and
    - for latency, at least 15 % of the expected value.
Only the BAD direction counts (hotter, slower). One odd reading never raises anything: at least `need` of the
last `window` readings must be too high (persistence). The result is a "Check", shown only while no fixed
limit is already broken. The message says what is unusual; it does not claim a cause.
"""
import collections
import os
from datetime import datetime, timedelta
import joblib
import numpy as np
from config import *
import features
from analyzer import FixedLimitAnalyzer, _num


_EPOCH = datetime(2000, 1, 1)
_TIDX = [features.NAMES.index(n) for n in ("hour_sin", "hour_cos", "weekend")]     # the traffic models see time of day only
_TA = 2 / (TRAFFIC["smooth"] + 1)
_TRAFFIC_HINT = {
    ("wan", "high"): "Find out what is using the line: a new backup or upload, a download, a device or user behaving differently. If the load is expected (an event, a new service) no action is needed.",
    ("wan", "low"): "Traffic that normally flows here has dropped while the line still answers. Check whether a service or site that uses it is down, or whether routing sent the traffic somewhere else.",
    ("lan", "high"): "Look for a large internal transfer (backup, file copy) or a loop / broadcast storm: find the busiest switch port.",
    ("lan", "low"): "Internal traffic is far below normal. Check the switch and its uplink, and whether the devices that usually talk are online.",
}


def _fmt(sig, v):
    return f"{v:.0f}" if sig in ("wan1_lat", "wan2_lat") else f"{v:.1f}"


class EarlyWarningAnalyzer(FixedLimitAnalyzer):
    name = "Fixed limits + learned expectations"

    def __init__(self, model_path=MODEL_PATH, bundle=None, traffic_bundle=None, traffic_path=TRAFFIC_MODEL_PATH):
        super().__init__()
        b = bundle or joblib.load(model_path)
        tb = traffic_bundle or (joblib.load(traffic_path) if os.path.exists(traffic_path) else None)
        self.tmodels, self.tlimits = (tb["models"], tb["limits"]) if tb else ({}, {})
        for m in self.tmodels.values():
            m.n_jobs = 1
        self._tinit()
        self.models, self.sigma, self.ranges = b["models"], b["sigma"], b["ranges"]
        self.p999 = {k: v["p999_error"] for k, v in b["report"].items()}
        self.exp_peak = b["exp_peak"]
        self.profile = b["exp_profile"]
        for m in self.models.values():
            m.n_jobs = 1                      # tiny batches: threads would only add overhead
        self.fs = features.FeatureState()
        self.win = {s: collections.deque(maxlen=ML["window"]) for s in SIGNALS}
        self.hist = {s: collections.deque(maxlen=ML["window"]) for s in SIGNALS}   # (actual, expected) of the same readings
        self.paused = set()                   # signals whose load is outside anything seen while learning
        self.gaps = {s: collections.deque(maxlen=ML["trend_window"]) for s in SIGNALS}   # (seconds, gap), for the trend
        self.trend = {}                       # signal -> {"hours": ..., "slope": ...} while a Check is open and rising
        self.warm = ML["warmup"]
        self.expected = {}
        self.live = {}                        # (component, rule) -> message about the CURRENT reading
        self._stash = {}

    def _tinit(self):
        self.t_r = {k: None for k in TRAFFIC_SIGNALS}          # smoothed ratio (actual+floor)/(expected+floor)
        self.t_g = {k: None for k in TRAFFIC_SIGNALS}          # smoothed gap in Mbps (used for LAN high)
        self.t_run = {f"{k}|{d}": 0 for k in TRAFFIC_SIGNALS for d in ("high", "low")}
        self.t_warm = TRAFFIC["warmup"]

    # ---- prediction (batched) ------------------------------------------------------------------------
    def _prime(self, rows):
        X = np.array([self.fs.update(r) for r in rows])        # smoothing state moves in time order
        preds = {s: m.predict(X) for s, m in self.models.items()}
        for k, m in self.tmodels.items():
            preds[TRAFFIC_SIGNALS[k][3]] = m.predict(X[:, _TIDX])
        for i, r in enumerate(rows):
            self._stash[r["timestamp"]] = ({s: float(p[i]) for s, p in preds.items()}, X[i])

    def process(self, steps):
        rows = [r for _, r in steps if r is not None]
        if rows:
            self._prime(rows)
        super().process(steps)

    # ---- one reading ------------------------------------------------------------------------------------
    def ingest(self, row):
        super().ingest(row)
        t = row["timestamp"]
        if t not in self._stash:
            self._prime([row])
        self.expected, x = self._stash.pop(t)
        self._traffic(row, t)
        if self.warm > 0:
            self.warm -= 1
            return
        self.paused = set()
        for sig, (comp, col, label, unit) in SIGNALS.items():
            actual = _num(row[col])
            if actual is None:                                  # e.g. line down: nothing to judge
                continue
            if any(x[features.NAMES.index(d)] > self.ranges[d] for d in DRIVERS[sig]):
                self.paused.add(sig)                            # heavier load than ever seen: the model cannot say what is normal
                continue
            e = self.expected[sig]
            gap = actual - e
            thr = max(ML["k"] * self.sigma[sig], ML["min_abs"][sig], ML["min_rel"][sig] * e,
                      ML["tail_margin"].get(sig, 0) * self.p999[sig])
            w, h = self.win[sig], self.hist[sig]
            w.append(gap >= thr)
            h.append((actual, e))
            self.gaps[sig].append(((t - _EPOCH).total_seconds(), gap))
            rule, key = "drift_" + sig, (comp, "drift_" + sig)
            if sum(w) >= ML["need"]:
                a_med, e_med = float(np.median([a for a, _ in h])), float(np.median([ee for _, ee in h]))
                g_med = float(np.median([a - ee for a, ee in h]))      # medians, so one stray spike cannot distort the message
                if sig == "temp":
                    msg = f"{label} is {g_med:.1f} {unit} above what is expected for the current traffic (now {a_med:.1f}, expected {e_med:.1f})."
                else:
                    msg = f"{label} is {_fmt(sig, a_med)} {unit}, about {a_med / e_med:.1f}x the {_fmt(sig, e_med)} {unit} expected for the current traffic."
                self._hit(t, comp, rule, "check", msg, g_med)
                self.live[key] = msg
                tr = self._trend(sig, g_med, t)
                if tr:
                    self.trend[sig] = tr
                else:
                    self.trend.pop(sig, None)
            else:
                self._miss(comp, rule, after=ML["clear_after"])
                if key not in self.open:
                    self.live.pop(key, None)
                    self.trend.pop(sig, None)

    def _traffic(self, row, t):
        """Is traffic unusually high or low for this time of day? Smoothed over ~30 min, and it must stay beyond the limit for `hold` readings."""
        if not self.tmodels:
            return
        for k, (comp, col, label, key) in TRAFFIC_SIGNALS.items():
            a = _num(row[col])
            if k in ("wan1", "wan2") and row[f"{k}_up"] == 0:          # a line that is down is already a Problem; nothing to judge, restart the smoothing
                self.t_r[k] = self.t_g[k] = None
                for d in ("high", "low"):
                    self.t_run[f"{k}|{d}"] = 0
                    self._miss(comp, f"traffic_{k}_{d}", after=1)
                continue
            if a is None:
                continue
            e, f = self.expected[key], TRAFFIC["floor"][k]
            r, g = (a + f) / (e + f), a - e
            self.t_r[k] = r if self.t_r[k] is None else self.t_r[k] + _TA * (r - self.t_r[k])
            self.t_g[k] = g if self.t_g[k] is None else self.t_g[k] + _TA * (g - self.t_g[k])
            if self.t_warm > 0:
                continue
            L, R, G = self.tlimits[k], self.t_r[k], self.t_g[k]
            lan_gap = k == "lan" and TRAFFIC["lan_high_mode"] == "gap"
            cond = {"high": (G >= L["gap_hi"]) if lan_gap else (R >= L["hi"]), "low": R <= L["lo"]}
            for d in ("high", "low"):
                rule, rk = f"traffic_{k}_{d}", f"{k}|{d}"
                self.t_run[rk] = self.t_run[rk] + 1 if cond[d] else 0
                if self.t_run[rk] >= TRAFFIC["hold"]:
                    if d == "high":
                        msg = (f"{label} is {a:.0f} Mbps, {G:.0f} Mbps above the {e:.0f} Mbps usual for this time of day." if lan_gap else
                               f"{label} is {a:.0f} Mbps, about {R:.1f}x the {e:.0f} Mbps usual for this time of day.")
                        val = G if lan_gap else R
                    else:
                        msg = f"{label} is {a:.0f} Mbps, only {R * 100:.0f}% of the {e:.0f} Mbps usual for this time of day."
                        val = 1.0 / max(R, 0.01)
                    self._hit(t, comp, rule, "check", msg, val)
                    self.live[(comp, rule)] = msg
                else:
                    self._miss(comp, rule, after=TRAFFIC["clear_after"])
                    if (comp, rule) not in self.open:
                        self.live.pop((comp, rule), None)
        if self.t_warm > 0:
            self.t_warm -= 1

    def _trend(self, sig, g_now, t):
        """Is the gap clearly growing? If so, when would the usual limit be reached, in the worst case (busiest time of day)?
        Robust and cheap: compare the median gap of the older half of the last 2 hours with the newer half."""
        g = self.gaps[sig]
        if len(g) < ML["trend_min_points"]:
            return None
        arr = np.array(g)
        half = len(arr) // 2
        dt = (np.median(arr[half:, 0]) - np.median(arr[:half, 0])) / 3600.0
        rise = float(np.median(arr[half:, 1]) - np.median(arr[:half, 1]))
        if dt <= 0 or rise < max(ML["trend_min_rise_sigma"] * self.sigma[sig], ML["min_abs"][sig] / 3):
            return None
        slope = rise / dt                                           # gap units per hour
        if sig != "temp":                                           # a latency "limit" is only a monitoring threshold, not a physical one
            return {"hours": None, "slope": slope}
        # Temperature: follow the usual daily traffic pattern forward and find the first time (expected + gap) reaches the limit.
        for step in range(1, int(ML["trend_max_hours"] * 4) + 1):
            when = t + timedelta(hours=step / 4)
            proj = self.profile[sig][1 if when.weekday() >= 5 else 0][when.hour] + g_now + slope * step / 4
            if proj >= LIMITS[sig]:
                return {"hours": step / 4, "slope": slope}
        return None

    def _hint(self):
        """What to look at first, from WHICH readings are unusual together. A hypothesis, never a diagnosis."""
        G = {k[1][6:] for k in self.open if k[1].startswith("drift_")}
        if not G:
            return None
        router = G & {"temp", "rtr_lat"}
        if G == {"temp"}:
            return "Check cooling first: fan, vents, dust and room temperature."
        if G == {"rtr_lat"}:
            return "Check what the router is busy with: processor load, running services, recent changes."
        if router == {"temp", "rtr_lat"} and not G & {"wan1_lat", "wan2_lat"}:
            return "The router itself looks strained. Check its cooling and the load on it."
        if G == {"wan1_lat"} or G == {"wan2_lat"}:
            return f"The {'WAN 1' if 'wan1_lat' in G else 'WAN 2'} line or its provider is the likely place. Note the times and contact the provider."
        if G == {"wan1_lat", "wan2_lat"}:
            return "Both lines are slower than expected while the router is normal. Look at what they share (the router's WAN side, power, cabling) before blaming either provider."
        return "More than one reading is unusual at once. Start with the router (cooling, load), then each line."

    def _trend_text(self, comp):
        best = None
        for sig, tr in self.trend.items():
            if SIGNALS[sig][0] == comp and (best is None or (tr["hours"] or 1e9) < (best[1]["hours"] or 1e9)):
                best = (sig, tr)
        if not best:
            return None
        sig, tr = best
        _, _, label, unit = SIGNALS[sig]
        rate = f"{tr['slope']:.1f}" if tr["slope"] >= 0.1 else f"{tr['slope']:.2f}"
        txt = f"Still getting worse: the gap is growing by about {rate} {unit} per hour."
        if tr["hours"] is not None:
            h = tr["hours"]
            when = "within the hour" if h < 1 else (f"in about {h:.1f} hours" if h < 10 else f"in about {h:.0f} hours")
            txt += f" If that continues, {label.lower()} could reach the {LIMITS[sig]:g} {unit} limit {when}, following the usual daily traffic pattern."
        return txt

    # ---- view ---------------------------------------------------------------------------------------------
    def components(self):
        out = super().components()
        E = self.expected
        for c, v in out.items():
            m = v["metrics"]
            if c == "Router":
                m["temp_expected"], m["latency_expected"] = E.get("temp"), E.get("rtr_lat")
            else:
                m["latency_expected"] = E.get("wan1_lat" if c == "WAN1" else "wan2_lat")
            for sig, field in (("temp", "temp_expected"), ("rtr_lat", "latency_expected" if c == "Router" else None),
                               ("wan1_lat", "latency_expected" if c == "WAN1" else None),
                               ("wan2_lat", "latency_expected" if c == "WAN2" else None)):
                if field and sig in self.paused and SIGNALS[sig][0] == c:
                    m[field] = None                      # no expected value is shown where the model is not judging
            m["bw_expected"] = E.get("traf_wan1" if c == "WAN1" else "traf_wan2") if c != "Router" else None
            if c == "Router":
                m["lan_expected"] = E.get("traf_lan")
            tk = [(k, a) for k, a in self.open.items() if k[1].startswith("traffic_") and (k[0] == c or (c == "Router" and k[0] == "LAN"))]
            tk.sort(key=lambda ka: ka[1]["start"])
            tmsgs = [self.live.get(k, a["message"]) for k, a in tk]
            v["traffic"] = " ".join(tmsgs) if tmsgs and v["state"] != "No data" else None
            v["note"] = ("The learned check is paused: traffic is higher than the healthy history covers well, "
                         "so there is no basis to say what is normal.") if any(SIGNALS[p][0] == c for p in self.paused) else None
            hint = self._hint()
            has_drift = any(k[0] == c and k[1].startswith("drift_") for k in self.open)
            v["trend"] = self._trend_text(c) if has_drift and v["state"] != "No data" else None
            v["hint"] = hint if has_drift and v["state"] != "No data" else None
            if v["state"] == "Good":
                ds = [(k, a) for k, a in self.open.items() if k[0] == c and k[1].startswith("drift_")]
                if ds:
                    k, a = max(ds, key=lambda ka: ka[1]["peak"] / self.sigma[ka[0][1][6:]])
                    v["state"] = "Check"
                    v["reason"] = self.live.get(k, a["message"]) + (f" (+{len(ds) - 1} more)" if len(ds) > 1 else "")
            if v["state"] == "Good" and v["traffic"]:
                v["state"], v["reason"] = "Check", v["traffic"]
            if tk and v["hint"] is None and v["state"] in ("Check", "Problem"):
                k0 = tk[0][0]
                kind = "lan" if k0[0] == "LAN" else "wan"
                v["hint"] = _TRAFFIC_HINT[(kind, "high" if k0[1].endswith("_high") else "low")]
        return out

    # ---- saving and restoring -----------------------------------------------------------------------------
    def get_state(self):
        s = super().get_state()
        s["ml"] = {"fs": self.fs.get(), "win": {k: list(v) for k, v in self.win.items()}, "warm": self.warm,
                   "expected": self.expected, "hist": {k: list(v) for k, v in self.hist.items()},
                   "gaps": {k: list(v) for k, v in self.gaps.items()}, "trend": self.trend}
        s["traffic"] = {"r": self.t_r, "g": self.t_g, "run": self.t_run, "warm": self.t_warm}
        return s

    def restore(self, state, open_alerts, closed_alerts=()):
        super().restore(state, open_alerts, closed_alerts)
        ml = (state or {}).get("ml")
        if ml:
            self.fs = features.FeatureState(ml["fs"])
            self.win = {k: collections.deque(v, maxlen=ML["window"]) for k, v in ml["win"].items()}
            self.warm, self.expected = ml["warm"], ml["expected"]
            self.hist = {k: collections.deque((tuple(p) for p in v), maxlen=ML["window"]) for k, v in ml.get("hist", {}).items()} or self.hist
            self.gaps = {k: collections.deque((tuple(p) for p in v), maxlen=ML["trend_window"]) for k, v in ml.get("gaps", {}).items()} or self.gaps
            self.trend = ml.get("trend", {})
        tr = (state or {}).get("traffic")
        if tr:
            self.t_r, self.t_g, self.t_run, self.t_warm = tr["r"], tr["g"], tr["run"], tr["warm"]
            for (comp, rule), a in self.open.items():
                if rule.startswith("traffic_"):
                    self.live[(comp, rule)] = a["message"]

    def reset_continuity(self, t):
        super().reset_continuity(t)
        self.fs = features.FeatureState()
        self.win = {s: collections.deque(maxlen=ML["window"]) for s in SIGNALS}
        self.hist = {s: collections.deque(maxlen=ML["window"]) for s in SIGNALS}
        self.gaps = {s: collections.deque(maxlen=ML["trend_window"]) for s in SIGNALS}
        self.trend = {}
        self.warm, self.live = ML["warmup"], {}
        self._tinit()
