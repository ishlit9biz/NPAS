"""Feed + analyzer + storage, run as one background loop.

The feed plays the test period minute by minute. A minute with no row in the file is a minute the
router sent nothing, and the analyzer's silence watchdog is told about it, as a real timer would be.
Swap `Feed` for a real SNMP/ping collector later and nothing else changes.
"""
import bisect
import os
import threading
import time
import pandas as pd
from config import *
from analyzer import FixedLimitAnalyzer, fmt
from store import Store


class Feed:
    def __init__(self, csv_path=CSV_PATH, start=None, end=None):
        df = pd.read_csv(csv_path, parse_dates=["timestamp"])
        first = pd.Timestamp(START) + pd.Timedelta(days=TRAIN_DAYS)       # the test period starts here
        start = pd.Timestamp(start) if start else first
        end = pd.Timestamp(end) if end else df.timestamp.max()
        df = df[(df.timestamp >= start) & (df.timestamp <= end)]
        self.rows = {r["timestamp"].to_pydatetime(): r for r in df.to_dict("records")}
        for t, r in self.rows.items():
            r["timestamp"] = t
        self.times = [t.to_pydatetime() for t in pd.date_range(start, end, freq=f"{STEP_MIN}min")]
        self.start = start.to_pydatetime()


class Engine:
    def __init__(self, db=DB_PATH, csv=CSV_PATH, fresh=False, speed=DEFAULT_SPEED, start=None, end=None, paused=False,
                 mode="auto", analyzer=None):
        self.store = Store(db)
        if fresh:
            self.store.reset()
        self.feed = Feed(csv, start, end)
        if analyzer is not None:
            self.an = analyzer
        elif mode == "fixed" or (mode == "auto" and not os.path.exists(MODEL_PATH)):
            self.an = FixedLimitAnalyzer()
        else:
            from ml_analyzer import EarlyWarningAnalyzer
            self.an = EarlyWarningAnalyzer()
        self.idx = 0
        self.lock = threading.RLock()
        self.buf = []
        self.speed, self.paused, self.stop = float(speed), paused, False
        state = self.store.load_state()
        if state and state.get("feed_start") == fmt(self.feed.start) and state.get("mode") == self.an.name:
            self.an.restore(state["analyzer"], self.store.open_alerts(), self.store.last_closed(MERGE_RULES))
            self.idx = state["idx"]
        elif state:                                  # data from a different run: start clean
            self.store.reset()

    # ---- progress ---------------------------------------------------------------------------------
    @property
    def done(self):
        return self.idx >= len(self.feed.times)

    def _flush(self):
        state = {"feed_start": fmt(self.feed.start), "mode": self.an.name, "idx": self.idx, "analyzer": self.an.get_state()}
        self.store.save_batch(self.buf, self.an.pop_changed(), state)
        self.buf = []

    def advance(self, n):
        """Process up to n simulated minutes."""
        with self.lock:
            steps = []
            while len(steps) < n and not self.done:
                t = self.feed.times[self.idx]
                steps.append((t, self.feed.rows.get(t)))
                self.idx += 1
            self.an.process(steps)
            self.buf.extend(r for _, r in steps if r is not None)
            self._flush()

    # ---- background loop ------------------------------------------------------------------------------
    def start(self):
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        prev, carry = time.monotonic(), 0.0
        while not self.stop:
            now = time.monotonic()
            dt, prev = now - prev, now
            if self.paused or self.done:
                time.sleep(0.1)
                continue
            if self.speed <= 0:
                n = 2000
            else:
                carry += dt * self.speed
                n, carry = int(carry), carry - int(carry)
            if n:
                self.advance(n)
            time.sleep(0.05 if self.speed > 0 else 0.001)

    # ---- controls ---------------------------------------------------------------------------------------
    def jump(self, ts):
        with self.lock:
            target = bisect.bisect_left(self.feed.times, pd.Timestamp(ts).to_pydatetime())
            target = min(max(target, 0), len(self.feed.times) - 1)
            self.an.reset_continuity(self.feed.times[self.idx - 1] if self.idx else self.feed.start)
            self._flush()
            self.store.purge_from(fmt(self.feed.times[target]))
            self.idx = target
            self._flush()

    def snapshot(self, alert_limit=10):
        with self.lock:
            comps = self.an.components()
            t = self.feed.times[min(self.idx, len(self.feed.times) - 1)]
            snap = {"sim_time": fmt(t), "progress": self.idx / len(self.feed.times), "speed": self.speed,
                    "paused": self.paused, "done": self.done, "mode": self.an.name,
                    "components": comps, "active_alerts": len(self.an.open)}
        snap["alerts"] = self.store.alerts(alert_limit, before=snap["sim_time"])
        snap["counts"] = self.store.counts()
        return snap
