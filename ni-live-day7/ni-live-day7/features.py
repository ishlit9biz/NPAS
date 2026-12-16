"""Inputs to the 'expected value' models. Used identically for training and for the live feed.

The router heats up with a delay and latency follows load, so besides the current traffic we give the
models smoothed recent traffic (about 12 and 60 minutes), the time of day and whether it is a weekend.
We deliberately do NOT give them the router's own recent temperature or latency: that would let a slow
drift hide itself ("it was already warm a minute ago, so warm is expected").
"""
import math

NAMES = ["wan1_bw", "wan2_bw", "lan_bw", "total_bw", "total_ewm12", "lan_ewm12", "total_ewm60",
         "hour_sin", "hour_cos", "weekend"]
A12, A60 = 2 / 13, 2 / 61          # smoothing constants for ~12 and ~60 minute averages


class FeatureState:
    def __init__(self, s=None):
        self.e12 = self.l12 = self.e60 = None
        if s:
            self.e12, self.l12, self.e60 = s["e12"], s["l12"], s["e60"]

    def get(self):
        return {"e12": self.e12, "l12": self.l12, "e60": self.e60}

    def update(self, row):
        total = row["wan1_bw_mbps"] + row["wan2_bw_mbps"]
        lan = row["lan_bw_mbps"]
        if self.e12 is None:
            self.e12, self.l12, self.e60 = total, lan, total
        else:
            self.e12 += A12 * (total - self.e12)
            self.l12 += A12 * (lan - self.l12)
            self.e60 += A60 * (total - self.e60)
        t = row["timestamp"]
        h = (t.hour + t.minute / 60.0) * 2 * math.pi / 24
        return [row["wan1_bw_mbps"], row["wan2_bw_mbps"], lan, total, self.e12, self.l12, self.e60,
                math.sin(h), math.cos(h), 1.0 if t.weekday() >= 5 else 0.0]


def matrix(rows):
    """Feature matrix for a time-ordered list of reading dicts (training)."""
    fs = FeatureState()
    return [fs.update(r) for r in rows]
