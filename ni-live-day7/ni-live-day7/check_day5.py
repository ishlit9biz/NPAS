"""Checks for Day 5: traffic check (high / low for WAN 1, WAN 2, LAN), restart safety, page data, frozen files.  python check_day5.py"""
import os, subprocess, sys, tempfile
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

CSV = "data/final_test.csv"
key = lambda a: (a["component"], a["rule"], a["start"], a["end"], a["severity"], a["message"])
tmp = tempfile.mkdtemp()
check("frozen files unchanged since the new test data was made", subprocess.run([sys.executable, "freeze.py", "--verify"], capture_output=True).returncode == 0)
check("traffic model file and limits exist", os.path.exists(TRAFFIC_MODEL_PATH) and os.path.exists("models/traffic_limits.json"))
html = open("web/index.html", encoding="utf-8").read()
check("page shows expected traffic, the traffic line and 'Unusual traffic' alerts", all(s in html for s in ("bw_expected", "lan_expected", "ctraffic", "Unusual traffic")))

full = Engine(db=os.path.join(tmp, "f.db"), csv=CSV, fresh=True, speed=0)
full.advance(10 ** 7)
A = full.store.alerts(5000)
T = sorted([a for a in A if a["rule"].startswith("traffic_")], key=lambda a: a["start"])
rules = [a["rule"] for a in T]
for r, day in [("traffic_wan1_high", "2026-11-30 23"), ("traffic_wan2_low", "2026-12-01 09"), ("traffic_lan_high", "2026-12-04 10"),
               ("traffic_lan_low", "2026-12-02 10"), ("traffic_wan1_low", "2026-11-30 10")]:
    check(f"{r} raised at {day}h", any(a["rule"] == r and a["start"].startswith(day) for a in T), [a["start"][5:16] for a in T if a["rule"] == r])
check("traffic Checks are Checks, not warnings", all(a["severity"] == "check" for a in T))
check("no traffic Check in the 18 healthy days", not [a for a in T if a["start"] < "2026-11-27"])
check("the harmless busy period (2 Dec 14:00) and backup (3 Dec 02:00) raised no traffic Check",
      not [a for a in T if ("2026-12-02 14:00" <= a["start"] <= "2026-12-02 17:30") or ("2026-12-03 01:30" <= a["start"] <= "2026-12-03 04:30")])
check("fixed-limit alerts exist unchanged and traffic alerts are separate rules", full.store.counts()["alerts_by_rule"].get("down", 0) >= 1 and set(rules) <= {f"traffic_{s}_{d}" for s in ("wan1", "wan2", "lan") for d in ("high", "low")})

# one reading at a time = batch
w = dict(csv=CSV, start="2026-11-30 21:00", end="2026-12-01 03:00")
a = Engine(db=":memory:", fresh=True, speed=0, **w); b = Engine(db=":memory:", fresh=True, speed=0, **w)
a.advance(10 ** 6)
while not b.done:
    b.advance(1)
ka, kb = sorted(map(key, a.store.alerts(500))), sorted(map(key, b.store.alerts(500)))
check("minute-by-minute equals batch across the start of a traffic Check", ka == kb and any(x[1].startswith("traffic_") for x in ka), f"{len(ka)} alerts")

# restart in the middle of a traffic Check, and just after one closed
t0 = Engine(db=":memory:", csv=CSV, speed=0).feed.times[0]
for label, when in [("middle of the WAN 1 night surge", datetime(2026, 12, 1, 2, 0)), ("middle of the LAN storm", datetime(2026, 12, 4, 11, 30)),
                    ("just after the WAN 2 drop ended", datetime(2026, 12, 1, 17, 30))]:
    path = os.path.join(tmp, f"r{when:%d%H%M}.db")
    e1 = Engine(db=path, csv=CSV, fresh=True, speed=0)
    e1.advance(int((when - t0).total_seconds() / 60)); e1.store.db.close()
    e2 = Engine(db=path, csv=CSV, speed=0); e2.advance(10 ** 7)
    check(f"restart in the {label} gives identical alerts", sorted(map(key, A)) == sorted(map(key, e2.store.alerts(5000))), f"{len(A)} vs {len(e2.store.alerts(5000))}")

# what the page sees
eng = Engine(db=os.path.join(tmp, "api.db"), csv=CSV, fresh=True, speed=0)
c = create_app(eng, "data/final_faults.csv").test_client()
def look(when, minutes):
    c.post("/api/control", json={"action": "jump", "value": when}); eng.advance(minutes)
    return c.get("/api/status").get_json()["components"]
s = look("2026-12-01 07:00:00", 240)
W2 = s["WAN2"]
check("WAN 2 card shows Check with a traffic reason while traffic is far too low", W2["state"] == "Check" and "usual for this time of day" in W2["reason"], W2["reason"][:80])
check("...a 'what to check first' hint is shown", bool(W2["hint"]), (W2["hint"] or "")[:50])
check("...usual traffic is sent to the page", W2["metrics"]["bw_expected"] and W2["metrics"]["bw_mbps"] < 0.5 * W2["metrics"]["bw_expected"])
check("...WAN 1 stays Good", s["WAN1"]["state"] == "Good", s["WAN1"]["state"])
s = look("2026-12-04 09:00:00", 150)
R = s["Router"]
check("Router card shows the LAN storm as a Check (LAN has no card of its own)", R["state"] == "Check" and "LAN traffic" in R["reason"], R["reason"][:70])
check("LAN usual traffic is sent to the page", R["metrics"]["lan_expected"] is not None)
check("alerts list the LAN Check under 'LAN'", any(a["component"] == "LAN" and a["rule"] == "traffic_lan_high" for a in c.get("/api/status").get_json()["alerts"]))
check("/api/faults serves the new answer key", any(f["id"] == "T01" for f in c.get("/api/faults").get_json()))

print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
