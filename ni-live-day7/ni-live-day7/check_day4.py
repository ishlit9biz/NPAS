"""Checks for Day 4: new name, time-to-limit estimate, 'what to check first' hints, restart safety.  python check_day4.py"""
import os
import tempfile
from datetime import datetime
import pandas as pd
from engine import Engine
from app import create_app

ok = True
def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))

tmp = tempfile.mkdtemp()
html = open("web/index.html", encoding="utf-8").read()
check("page title and heading are 'Network Performance Analysis'", "<title>Network Performance Analysis</title>" in html and "<h1>Network Performance Analysis</h1>" in html)
check("old name, old subtitle and method label are gone", "Router Early Warning" not in html and "Simulated live feed." not in html and 'id="mode"' not in html)
check("the page still states that the data is simulated", "Data source: simulated feed" in html)
check("README uses the new name", open("README.md", encoding="utf-8").read().startswith("# Network Performance Analysis"))

# replay everything in 30-minute steps and keep what the cards would have shown ---------------------------------------------
e = Engine(db=os.path.join(tmp, "a.db"), fresh=True, speed=0)
snaps = []
while not e.done:
    e.advance(30)
    snaps.append((e.feed.times[e.idx - 1], e.an.components(), dict(e.an.trend)))
at = lambda s: next(x for x in snaps if x[0] >= datetime.fromisoformat(s))

truth = datetime(2026, 12, 4, 9, 54)
est = [(t, tr["temp"]["hours"]) for t, _, tr in snaps if "temp" in tr and datetime(2026, 12, 3, 10) <= t <= truth]
errs = [abs(h - (truth - t).total_seconds() / 3600) for t, h in est]
check("fan fault: time-to-limit estimates appear (at least 5 of them)", len(est) >= 5, len(est))
check("fan fault: every estimate is within 3.5 hours of the true time to 70 C", errs and max(errs) <= 3.5, f"worst {max(errs):.1f} h")
check("fan fault: estimates are never later than the truth by more than 1 hour (they err on the early side)",
      all(h - (truth - t).total_seconds() / 3600 <= 1.0 for t, h in est))
check("fan fault: first estimate shows at least 10 hours before the limit", est and (truth - est[0][0]).total_seconds() / 3600 >= 10, f"{(truth - est[0][0]).total_seconds() / 3600:.1f} h")
R = at("2026-12-04 06:59")[1]["Router"]
check("Router card at 06:59 shows trend text with hours and the limit", R["trend"] and "70 °C limit" in R["trend"] and "usual daily traffic pattern" in R["trend"], (R["trend"] or "")[:80])
check("...and the cooling hint", R["hint"] and R["hint"].startswith("Check cooling first"))
check("no Good card ever shows a trend or hint", all(not (v["state"] == "Good" and (v["trend"] or v["hint"])) for _, c, _ in snaps for v in c.values()))
lat = [tr[s]["hours"] for _, _, tr in snaps for s in tr if s != "temp"]
check("latency never gets an hours-to-limit figure (only 'still getting worse')", lat and all(h is None for h in lat), f"{len(lat)} latency trends")
dust = [x for x in snaps if datetime(2026, 12, 6) <= x[0] and "temp" in x[2]]
check("slow dust drift: no estimate is invented", not dust, len(dust))

hints = {"WAN 1 degrading": ("2026-11-29 06:00", "WAN1", "WAN 1 line or its provider"), "WAN 2 step": ("2026-12-05 04:00", "WAN2", "WAN 2 line or its provider"),
         "router overload": ("2026-12-05 14:00", "Router", "what the router is busy with"), "fan fault": ("2026-12-03 20:00", "Router", "Check cooling first")}
for name, (when, comp, text) in hints.items():
    h = at(when)[1][comp]["hint"] or ""
    check(f"hint during {name}", text in h, h[:60])
check("hint is worded as advice, not as a diagnosis", all(w not in (at("2026-12-03 20:00")[1]["Router"]["hint"] or "").lower() for w in ("is broken", "has failed", "caused by")))

# restart in the middle of the fan Check keeps the trend --------------------------------------------------------------------------
path = os.path.join(tmp, "r.db")
t0 = e.feed.times[0]
e1 = Engine(db=path, fresh=True, speed=0)
e1.advance(int((datetime(2026, 12, 4, 0, 0) - t0).total_seconds() / 60))
e1.store.db.close()
e2 = Engine(db=path, speed=0)
e2.advance(int((datetime(2026, 12, 4, 7, 0) - datetime(2026, 12, 4, 0, 0)).total_seconds() / 60))
ref = Engine(db=":memory:", fresh=True, speed=0)
ref.advance(int((datetime(2026, 12, 4, 7, 0) - t0).total_seconds() / 60))
a, b = e2.an.components()["Router"], ref.an.components()["Router"]
check("restart mid-Check: same trend text afterwards", a["trend"] == b["trend"] and a["trend"] is not None, (a["trend"] or "")[:60])
check("restart mid-Check: same hint and same state", a["hint"] == b["hint"] and a["state"] == b["state"])

# API ---------------------------------------------------------------------------------------------------------------------------------
c = create_app(e2).test_client()
s = c.get("/api/status").get_json()
check("/api/status carries trend and hint fields for every card", all("trend" in v and "hint" in v for v in s["components"].values()))
check("jump back in time clears trend and hint", (c.post("/api/control", json={"action": "jump", "value": "2026-11-27 12:00:00"}).status_code == 200)
      and all(not v["trend"] and not v["hint"] for v in c.get("/api/status").get_json()["components"].values()))

print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
