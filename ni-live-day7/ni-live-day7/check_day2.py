"""Regression checks for the live pipeline. Run:  python check_day2.py"""
import os
import tempfile
from datetime import datetime
from engine import Engine
from analyzer import parse
from app import create_app

ok = True
def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))

def key(a):
    return (a["component"], a["rule"], a["start"], a["end"], a["severity"])

tmp = tempfile.mkdtemp()

# 1. full uninterrupted run ------------------------------------------------------------------------------
full = Engine(db=os.path.join(tmp, "full.db"), fresh=True, speed=0, mode="fixed")
full.advance(10 ** 7)
A = full.store.alerts(1000)
by = lambda rule, comp=None: [a for a in A if a["rule"] == rule and (comp is None or a["component"] == comp)]
check("replay finished", full.done)
check("17,232 readings stored (17,280 minutes - 48 missing)", full.store.counts()["readings"] == 17232, full.store.counts()["readings"])

temp = by("temperature")
glitch = [a for a in temp if a["start"] == a["end"]]
check("3 one-sample temperature glitches raise (false) alerts", len(glitch) == 3, len(glitch))
real = [a for a in temp if a["start"] != a["end"]]
check("overheating: fixed limit first fires 2026-12-04 09:54 (1 h 40 min before shutdown)",
      len(real) == 1 and real[0]["start"] == "2026-12-04 09:54:00", real[0]["start"] if real else None)
check("overheating alert upgraded to critical at 75 C", real[0]["severity"] == "critical")

down = by("down", "WAN1")
dur = lambda a: round((parse(a["end"]) - parse(a["start"])).total_seconds() / 60) + 1
check("WAN 1 cut: one alert, 45 min", any(dur(a) == 45 for a in down), [dur(a) for a in down])
check("WAN 1 flap: one alert, 5 min", any(dur(a) == 5 for a in down), [dur(a) for a in down])
check("no WAN 2 down alerts", len(by("down", "WAN2")) == 0)

sil = by("silence")
check("exactly two silences (power loss and thermal shutdown)", len(sil) == 2, len(sil))
check("power-loss silence found at 2026-12-02 12:02", any(a["start"] == "2026-12-02 12:02:00" for a in sil))
check("thermal-shutdown silence found at 2026-12-04 11:36", any(a["start"] == "2026-12-04 11:36:00" for a in sil))
check("the 8 single-minute dropouts (48 missing - 20 power loss - 20 shutdown) raise no alert", len(sil) == 2 and full.store.counts()["readings"] == 17280 - 48)
check("no alert left open at the end except possibly line-full", all(a["rule"] == "utilisation" or not a["active"] for a in A),
      [(a["rule"], a["start"]) for a in A if a["active"]])
check("quiet faults raise no latency/temperature alert inside their window",
      not [a for a in A if a["rule"] in ("temperature",) and "2026-12-05 12:00" <= a["start"] <= "2026-12-05 18:00"] and
      not [a for a in A if a["component"] == "Router" and a["rule"] == "latency"])

util = by("utilisation")
check("line-full alerts merge: 22 separate alerts become 3", len(util) == 3, len(util))
check("30 Nov WAN 2 busy afternoon is one alert from 12:24 to 15:28 (then a new one after a 17-min pause)",
      any(a["component"] == "WAN2" and a["start"] == "2026-11-30 12:24:00" and a["end"] == "2026-11-30 15:28:00" for a in util))

# 2. stop half way and restart: result must equal the uninterrupted run -------------------------------------
path = os.path.join(tmp, "restart.db")
e1 = Engine(db=path, fresh=True, speed=0, mode="fixed")
e1.advance(9000)                      # 9000 min = 6.25 days into the replay, i.e. 4 Dec 06:00 (mid-overheating)
e1.store.db.close()
e2 = Engine(db=path, speed=0, mode="fixed")         # same file, no --fresh
check("restart resumes at the saved position", e2.idx == 9000, e2.idx)
e2.advance(10 ** 7)
B = e2.store.alerts(1000)
check("restart gives identical alerts", sorted(map(key, A)) == sorted(map(key, B)), f"{len(A)} vs {len(B)}")
check("restart gives identical readings count", e2.store.counts()["readings"] == 17232)

# 3. restart in the middle of a silence -------------------------------------------------------------------------
path = os.path.join(tmp, "mid.db")
e1 = Engine(db=path, fresh=True, speed=0, mode="fixed")
target = int((datetime(2026, 12, 2, 12, 10) - e1.feed.times[0]).total_seconds() / 60)
e1.advance(target)
check("silence is active before the restart", e1.an.silence is not None)
e1.store.db.close()
e2 = Engine(db=path, speed=0, mode="fixed")
check("silence still active after the restart", e2.an.silence is not None)
e2.advance(10 ** 7)
check("mid-silence restart gives identical alerts", sorted(map(key, A)) == sorted(map(key, e2.store.alerts(1000))))

# 4. API -------------------------------------------------------------------------------------------------------------
eng = Engine(db=os.path.join(tmp, "api.db"), fresh=True, speed=0, mode="fixed")
eng.advance(1500)
c = create_app(eng).test_client()
s = c.get("/api/status").get_json()
check("/api/status has three components", set(s["components"]) == {"WAN1", "WAN2", "Router"})
check("/api/status shows Good when nothing is wrong", all(v["state"] == "Good" for v in s["components"].values()), {k: v["state"] for k, v in s["components"].items()})
check("/api/faults lists the answer key", len(c.get("/api/faults").get_json()) == 11)
check("pause works", c.post("/api/control", json={"action": "pause"}).status_code == 200 and eng.paused)
check("bad action rejected", c.post("/api/control", json={"action": "nope"}).status_code == 400)
c.post("/api/control", json={"action": "jump", "value": "2026-12-04 09:00:00"})
eng.advance(120)
s = c.get("/api/status").get_json()
check("after jumping to 09:00 and running 2 h, Router shows Problem for temperature",
      s["components"]["Router"]["state"] == "Problem" and "temperature" in s["components"]["Router"]["reason"], s["components"]["Router"]["reason"])

# 5. jumping back in time must not leave alerts from the "future" -------------------------------------------------
eng = Engine(db=os.path.join(tmp, "jump.db"), fresh=True, speed=0, mode="fixed")
eng.advance(10 ** 7)                                           # replay to the very end first
c = create_app(eng).test_client()
c.post("/api/control", json={"action": "jump", "value": "2026-11-30 12:00:00"})
s = c.get("/api/status").get_json()
check("after jumping back, no alert starts at or after the new time",
      all(a["start"] < "2026-11-30 12:00:00" for a in eng.store.alerts(1000)), len(eng.store.alerts(1000)))
check("after jumping back, nothing is left active and the page shows no future alerts",
      not eng.store.alerts(1000, active_only=True) and all(a["start"] <= s["sim_time"] for a in s["alerts"]))
eng.advance(1440)                                              # one day later
s = c.get("/api/status").get_json()
check("replay continues normally after the jump", s["sim_time"] > "2026-11-30 12:00:00" and not s["done"], s["sim_time"])
c.post("/api/control", json={"action": "jump", "value": "2026-12-02 11:50:00"})
eng.advance(15)                                                 # 12:05, inside the power loss
s = c.get("/api/status").get_json()
check("silence shows 'No data' with stale values flagged", all(v["state"] == "No data" and v["stale"] for v in s["components"].values()))

print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
