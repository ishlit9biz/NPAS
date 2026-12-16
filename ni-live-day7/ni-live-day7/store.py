"""SQLite storage: readings, alerts and the analyzer's saved state (so a restart carries on where it stopped)."""
import json
import sqlite3
import threading
from config import COLUMNS
from analyzer import fmt

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings(
  ts TEXT PRIMARY KEY, wan1_latency_ms REAL, wan2_latency_ms REAL, router_latency_ms REAL,
  wan1_bw_mbps REAL, wan2_bw_mbps REAL, lan_bw_mbps REAL, router_temp_c REAL, wan1_up INTEGER, wan2_up INTEGER);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY, component TEXT, rule TEXT, severity TEXT, start TEXT, end TEXT,
  active INTEGER, message TEXT, peak REAL, last_true TEXT);
CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT);
"""
ALERT_COLS = ["id", "component", "rule", "severity", "start", "end", "active", "message", "peak", "last_true"]


class Store:
    def __init__(self, path):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def reset(self):
        with self.lock:
            self.db.executescript("DELETE FROM readings; DELETE FROM alerts; DELETE FROM state;")
            self.db.commit()

    def save_batch(self, rows, alerts, state):
        """One transaction: readings + changed alerts + state, so they can never disagree after a crash."""
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO readings VALUES(?,?,?,?,?,?,?,?,?,?)",
                [(fmt(r["timestamp"]),) + tuple(None if r[c] != r[c] else r[c] for c in COLUMNS[1:]) for r in rows])
            self.db.executemany(
                "INSERT OR REPLACE INTO alerts VALUES(?,?,?,?,?,?,?,?,?,?)",
                [tuple(a[c] for c in ALERT_COLS) for a in alerts])
            self.db.execute("INSERT OR REPLACE INTO state VALUES('main', ?)", (json.dumps(state),))
            self.db.commit()

    def load_state(self):
        with self.lock:
            r = self.db.execute("SELECT value FROM state WHERE key='main'").fetchone()
            return json.loads(r["value"]) if r else None

    def open_alerts(self):
        with self.lock:
            return [dict(r) for r in self.db.execute("SELECT * FROM alerts WHERE active=1")]

    def last_closed(self, rules):
        out = []
        with self.lock:
            for comp in ("WAN1", "WAN2", "Router", "LAN"):
                for rule in rules:
                    r = self.db.execute("SELECT * FROM alerts WHERE component=? AND rule=? AND active=0 "
                                        "ORDER BY end DESC LIMIT 1", (comp, rule)).fetchone()
                    if r:
                        out.append(dict(r))
        return out

    def alerts(self, limit=50, rule=None, active_only=False, before=None):
        q, args = "SELECT * FROM alerts WHERE 1=1", []
        if before:
            q += " AND start<=?"; args.append(before)
        if rule:
            q += " AND rule=?"; args.append(rule)
        if active_only:
            q += " AND active=1"
        q += " ORDER BY start DESC, id DESC LIMIT ?"; args.append(limit)
        with self.lock:
            return [dict(r) for r in self.db.execute(q, args)]

    def purge_from(self, ts):
        """Forget everything at or after ts (used when the demo jumps back in time)."""
        with self.lock:
            self.db.execute("DELETE FROM readings WHERE ts>=?", (ts,))
            self.db.execute("DELETE FROM alerts WHERE start>=?", (ts,))
            self.db.execute("UPDATE alerts SET end=?, active=0 WHERE end IS NULL OR end>=?", (ts, ts))
            self.db.commit()

    def counts(self):
        with self.lock:
            rows = self.db.execute("SELECT rule, COUNT(*) n FROM alerts GROUP BY rule").fetchall()
            n_read = self.db.execute("SELECT COUNT(*) n FROM readings").fetchone()["n"]
        return {"readings": n_read, "alerts_by_rule": {r["rule"]: r["n"] for r in rows}}
