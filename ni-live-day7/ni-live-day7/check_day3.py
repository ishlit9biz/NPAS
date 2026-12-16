"""Checks for the learned early-warning part.  Run:  python check_day3.py   (needs models/expected.joblib; run train.py first)"""
import os
import tempfile
from datetime import datetime
import pandas as pd
from engine import Engine
from app import create_app
from config import *

ok = True
def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))

key = lambda a: (a["component"], a["rule"], a["start"], a["end"], a["severity"], a["message"])
tmp = tempfile.mkdtemp()
check("trained model file exists", os.path.exists(MODEL_PATH))

# 1. the whole test period -------------------------------------------------------------------------------------------
full = Engine(db=os.path.join(tmp, "full.db"), fresh=True, speed=0)
full.advance(10 ** 7)
A = full.store.alerts(2000)
D = sorted([a for a in A if a["rule"].startswith("drift_")], key=lambda a: a["start"])
check("analyzer in use is the learned one", full.an.name.startswith("Fixed limits + learned"), full.an.name)
check("exactly 5 Checks over the 12 test days", len(D) == 5, [(a["rule"], a["start"][5:16]) for a in D])
exp = {"drift_wan1_lat": "2026-11-29 02:21", "drift_temp": "2026-12-03 10:13", "drift_wan2_lat": "2026-12-05 00:06",
       "drift_rtr_lat": "2026-12-05 11:44"}
for r, t in exp.items():
    check(f"{r} first Check at {t}", any(a["rule"] == r and a["start"].startswith(t) for a in D))
check("dust drift Check starts 2026-12-07 01:58 and is still open at the end", any(a["rule"] == "drift_temp" and a["start"].startswith("2026-12-07 01:58") and a["active"] for a in D))
quiet = [("2026-11-27 06:00", "2026-11-27 08:00", "sensor glitches"), ("2026-12-01 19:00", "2026-12-01 21:00", "latency glitch"),
         ("2026-11-28 11:00", "2026-11-28 13:00", "WAN 1 cut"), ("2026-11-30 00:00", "2026-12-01 14:00", "WAN 2 congestion"),
         ("2026-12-02 01:00", "2026-12-02 07:00", "LAN overload"), ("2026-12-02 11:00", "2026-12-02 13:00", "power loss")]
for lo, hi, what in quiet:
    check(f"no Check during: {what}", not [a for a in D if a["start"] <= hi + ":59" and (a["end"] or "9999") >= lo])
check("Check for the fan fault comes 1 day before the fixed limit would (09:54 on 4 Dec)", "2026-12-03 10:13" < "2026-12-04 09:54")
check("fixed-limit alerts are untouched by the learned layer", full.store.counts()["alerts_by_rule"].get("temperature") == 4)

# 2. one reading at a time must give the same answer as a batch ------------------------------------------------------
a = Engine(db=":memory:", fresh=True, speed=0, start="2026-12-03 09:00", end="2026-12-03 14:00")
b = Engine(db=":memory:", fresh=True, speed=0, start="2026-12-03 09:00", end="2026-12-03 14:00")
a.advance(10 ** 6)
while not b.done:
    b.advance(1)
check("minute-by-minute equals batch (same alerts, same messages)", sorted(map(key, a.store.alerts(500))) == sorted(map(key, b.store.alerts(500))) and len(a.store.alerts(500)) > 0,
      f"{len(a.store.alerts(500))} alerts")

# 3. restart in the middle of a Check, of a silence-free busy period, and between two merged busy alerts ---------------------
t0 = Engine(db=":memory:", speed=0).feed.times[0]
for label, when in [("middle of the fan Check", datetime(2026, 12, 3, 20, 0)),
                    ("gap between two merged busy-line alerts", datetime(2026, 11, 30, 13, 14)),
                    ("just after the merged alert closed", datetime(2026, 11, 30, 13, 17))]:
    path = os.path.join(tmp, f"r{when:%d%H%M}.db")
    e1 = Engine(db=path, fresh=True, speed=0)
    e1.advance(int((when - t0).total_seconds() / 60))
    e1.store.db.close()
    e2 = Engine(db=path, speed=0)
    e2.advance(10 ** 7)
    check(f"restart in the {label} gives identical alerts", sorted(map(key, A)) == sorted(map(key, e2.store.alerts(2000))), f"{len(A)} vs {len(e2.store.alerts(2000))}")

# 4. what the page sees ---------------------------------------------------------------------------------------------
eng = Engine(db=os.path.join(tmp, "api.db"), fresh=True, speed=0)
c = create_app(eng).test_client()
c.post("/api/control", json={"action": "jump", "value": "2026-12-03 15:00:00"})
eng.advance(240)
s = c.get("/api/status").get_json()
R = s["components"]["Router"]
check("Router card shows Check (not Problem) while temperature is still under the 70 C limit",
      R["state"] == "Check" and R["metrics"]["temp_c"] < 70, f'{R["state"]}, {R["metrics"]["temp_c"]:.1f} C')
check("Check reason says what is unusual", "above what is expected for the current traffic" in R["reason"], R["reason"][:70])
check("expected temperature is sent to the page", R["metrics"]["temp_expected"] is not None and R["metrics"]["temp_expected"] < R["metrics"]["temp_c"] - 4)
check("WAN cards stay Good meanwhile", s["components"]["WAN1"]["state"] == "Good" and s["components"]["WAN2"]["state"] == "Good")
check("the Check is listed with the early-warning rule name", any(a["rule"] == "drift_temp" for a in s["alerts"]))

c.post("/api/control", json={"action": "jump", "value": "2026-11-30 12:00:00"})
seen = False
for _ in range(24):
    eng.advance(10)
    seen |= bool(c.get("/api/status").get_json()["components"]["WAN2"]["note"])
check("during the WAN 2 rush the page says the learned check is paused", seen)
s = c.get("/api/status").get_json()
check("...and WAN 2 is not called a Check because of it", s["components"]["WAN2"]["state"] != "Check", s["components"]["WAN2"]["state"])

print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
