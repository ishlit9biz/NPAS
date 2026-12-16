"""Streaming analyzer. Receives one reading at a time and keeps a small amount of state.

Today it only contains the ordinary fixed-limit rules (the baseline we will compare against).
The ML checks (expected vs actual, persistence, trend) are added to this same class on Days 3-4.

Alert life cycle
  open   : the first reading that breaks a rule
  update : later readings that still break it (peak value / severity can grow)
  close  : after CLEAR_AFTER consecutive readings back within limits (hold-off, so a signal that hovers
           around a limit gives one alert, not fifty)
Silence
  If no reading arrives for SILENCE_MIN minutes, a "silent" alert is raised. The feed calls tick() for
  every minute that has no reading, exactly as a real collector's timer would.
"""
import math
from datetime import datetime
from config import *

TS_FMT = "%Y-%m-%d %H:%M:%S"
SEV = {"check": 0, "warning": 1, "critical": 2}
COMPONENTS = ("WAN1", "WAN2", "Router")


def fmt(t):
    return t.strftime(TS_FMT)


def parse(s):
    return datetime.strptime(s, TS_FMT)


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


class FixedLimitAnalyzer:
    name = "Fixed limits"

    def __init__(self):
        self.open = {}          # (component, rule) -> alert dict
        self.clear = {}         # (component, rule) -> consecutive readings back within limits
        self.util_run = {"WAN1": 0, "WAN2": 0}
        self.last_time = None
        self.latest = None
        self.silence = None     # the open silence alert, if any
        self.next_id = 1
        self.changed = {}       # alert id -> alert dict, to be saved by the engine
        self.last_closed = {}   # (component, rule) -> most recent closed alert of a mergeable rule

    # ---- alert helpers -------------------------------------------------------------------------
    def _hit(self, t, comp, rule, sev, msg, val):
        k = (comp, rule)
        a = self.open.get(k)
        prev = self.last_closed.get(k) if a is None else None
        if prev is not None and (t - parse(prev["end"])).total_seconds() / 60 <= MERGE_GAP_MIN[rule]:
            a = self.last_closed.pop(k)                    # same busy period: carry on the earlier alert
            a["end"], a["active"], a["last_true"] = None, 1, fmt(t)
            a["severity"] = max(sev, a["severity"], key=SEV.get)
            if val > a["peak"]:
                a["peak"], a["message"] = val, msg
            self.open[k] = a
            self.changed[a["id"]] = a
        elif a is None:
            a = dict(id=self.next_id, component=comp, rule=rule, severity=sev, start=fmt(t), end=None,
                     active=1, message=msg, peak=val, last_true=fmt(t))
            self.next_id += 1
            self.open[k] = a
            self.changed[a["id"]] = a
        else:
            a["last_true"] = fmt(t)
            if SEV[sev] > SEV[a["severity"]] or val > a["peak"]:
                a["severity"] = max(sev, a["severity"], key=SEV.get)
                a["peak"] = max(val, a["peak"])
                a["message"] = msg
            self.changed[a["id"]] = a
        self.clear[k] = 0

    def _miss(self, comp, rule, after=None):
        k = (comp, rule)
        a = self.open.get(k)
        if a is None:
            return
        self.clear[k] = self.clear.get(k, 0) + 1
        if self.clear[k] >= (after or CLEAR_AFTER):
            a["end"] = a["last_true"]
            a["active"] = 0
            del self.open[k]
            self.clear.pop(k, None)
            self.changed[a["id"]] = a
            if rule in MERGE_RULES:
                self.last_closed[k] = a

    def process(self, steps):
        """steps: list of (time, reading-or-None). None means the router sent nothing that minute."""
        for t, row in steps:
            if row is not None:
                self.ingest(row)
            else:
                self.tick(t)

    # ---- one reading ---------------------------------------------------------------------------
    def ingest(self, row):
        t = row["timestamp"]
        if self.silence is not None:                       # readings are back
            a = self.silence
            mins = int(round((t - self.last_time).total_seconds() / 60)) - 1      # minutes with no reading
            a["end"] = fmt(t)
            a["active"] = 0
            a["message"] = f"No readings for {mins} min (last at {self.last_time:%H:%M}, back at {t:%H:%M})."
            self.open.pop(("Router", "silence"), None)
            self.changed[a["id"]] = a
            self.silence = None
        self.last_time = t
        self.latest = {k: (fmt(v) if k == "timestamp" else _num(v)) for k, v in row.items()}

        for comp, up in (("WAN1", row["wan1_up"]), ("WAN2", row["wan2_up"])):
            if up == 0:
                self._hit(t, comp, "down", "critical", f"{comp} is down.", 1)
            else:
                self._miss(comp, "down")

        lim = FIXED["wan_latency_ms"]
        for comp, v in (("WAN1", row["wan1_latency_ms"]), ("WAN2", row["wan2_latency_ms"])):
            if _num(v) is not None and v >= lim:
                self._hit(t, comp, "latency", "warning", f"{comp} latency reached {v:.0f} ms (limit {lim} ms).", v)
            else:
                self._miss(comp, "latency")

        v, lim = row["router_latency_ms"], FIXED["router_latency_ms"]
        if v >= lim:
            self._hit(t, "Router", "latency", "warning", f"Router latency reached {v:.0f} ms (limit {lim} ms).", v)
        else:
            self._miss("Router", "latency")

        v = row["router_temp_c"]
        if v >= FIXED["temp_warn_c"]:
            crit = v >= FIXED["temp_crit_c"]
            lim = FIXED["temp_crit_c"] if crit else FIXED["temp_warn_c"]
            self._hit(t, "Router", "temperature", "critical" if crit else "warning",
                      f"Router temperature reached {v:.1f} °C (limit {lim} °C).", v)
        else:
            self._miss("Router", "temperature")

        for comp, bw in (("WAN1", row["wan1_bw_mbps"]), ("WAN2", row["wan2_bw_mbps"])):
            u = bw / WAN_CAP_MBPS * 100
            self.util_run[comp] = self.util_run[comp] + 1 if u >= FIXED["util_pct"] else 0
            if self.util_run[comp] >= FIXED["util_minutes"]:
                self._hit(t, comp, "utilisation", "warning",
                          f"{comp} line reached {u:.0f}% full (limit {FIXED['util_pct']}% for {FIXED['util_minutes']} min).", u)
            else:
                self._miss(comp, "utilisation")

    # ---- a minute with no reading ------------------------------------------------------------------
    def tick(self, t):
        if self.last_time is None or self.silence is not None:
            return
        if (t - self.last_time).total_seconds() / 60 >= SILENCE_MIN:
            a = dict(id=self.next_id, component="Router", rule="silence", severity="critical", start=fmt(t), end=None,
                     active=1, message=f"No readings since {self.last_time:%H:%M}.", peak=1, last_true=fmt(t))
            self.next_id += 1
            self.open[("Router", "silence")] = a
            self.silence = a
            self.changed[a["id"]] = a

    # ---- view for the status page -------------------------------------------------------------------
    def components(self):
        L = self.latest or {}
        metrics = {
            "WAN1": {"latency_ms": L.get("wan1_latency_ms"), "bw_mbps": L.get("wan1_bw_mbps"),
                     "util_pct": (L["wan1_bw_mbps"] / WAN_CAP_MBPS * 100) if L else None},
            "WAN2": {"latency_ms": L.get("wan2_latency_ms"), "bw_mbps": L.get("wan2_bw_mbps"),
                     "util_pct": (L["wan2_bw_mbps"] / WAN_CAP_MBPS * 100) if L else None},
            "Router": {"latency_ms": L.get("router_latency_ms"), "temp_c": L.get("router_temp_c"),
                       "lan_bw_mbps": L.get("lan_bw_mbps")},
        }
        out = {}
        for c in COMPONENTS:
            acts = sorted((a for (cc, r), a in self.open.items() if cc == c and r != "silence" and not r.startswith(("drift_", "traffic_"))),
                          key=lambda a: (-SEV[a["severity"]], a["start"]))
            if self.silence is not None:
                state, reason = "No data", self.silence["message"]
            elif acts:
                state = "Problem"
                reason = acts[0]["message"] + (f" (+{len(acts) - 1} more)" if len(acts) > 1 else "")
            else:
                state, reason = "Good", "Within the fixed limits."
            out[c] = {"state": state, "reason": reason, "metrics": metrics[c], "stale": self.silence is not None}
        return out

    # ---- saving and restoring -------------------------------------------------------------------------
    def pop_changed(self):
        ch = list(self.changed.values())
        self.changed = {}
        return ch

    def get_state(self):
        return {"last_time": fmt(self.last_time) if self.last_time else None, "util_run": self.util_run,
                "clear": {f"{c}|{r}": n for (c, r), n in self.clear.items()}, "next_id": self.next_id,
                "latest": self.latest}

    def restore(self, state, open_alerts, closed_alerts=()):
        if state:
            self.last_time = parse(state["last_time"]) if state.get("last_time") else None
            self.util_run = state["util_run"]
            self.clear = {tuple(k.split("|")): n for k, n in state["clear"].items()}
            self.next_id = state["next_id"]
            self.latest = state.get("latest")
        for a in closed_alerts:
            self.last_closed[(a["component"], a["rule"])] = a
        for a in open_alerts:
            self.open[(a["component"], a["rule"])] = a
            if a["rule"] == "silence":
                self.silence = a

    def reset_continuity(self, t):
        """Used when the demo jumps in time: close what is open and forget the previous reading."""
        for k, a in list(self.open.items()):
            a["end"] = a["last_true"] if a["rule"] != "silence" else fmt(t)
            a["active"] = 0
            self.changed[a["id"]] = a
        self.open, self.clear, self.silence, self.last_closed = {}, {}, None, {}
        self.util_run = {"WAN1": 0, "WAN2": 0}
        self.last_time = None
