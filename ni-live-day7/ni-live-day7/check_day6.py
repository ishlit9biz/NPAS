"""Checks for Day 6: the ranked 'Needs attention' panel (page-only; detection untouched).   python check_day6.py"""
import json, os, re, subprocess, sys, tempfile
from engine import Engine
from app import create_app

ok = True
def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))

html = open("web/index.html", encoding="utf-8").read()
js = html.split("/*RANK-START*/")[1].split("/*RANK-END*/")[0]
tmp = tempfile.mkdtemp()
open(os.path.join(tmp, "rank.js"), "w").write(js + "\nconst d = JSON.parse(require('fs').readFileSync(0,'utf8'));\n"
                                              "console.log(JSON.stringify(rankItems(d.c, d.a).map(i => i.name + ':' + i.state)));")
def rank(comps, alerts=()):
    full = {k: {"state": "Good", "reason": "ok", "trend": None, "hint": None, "traffic": None} for k in ("WAN1", "WAN2", "Router")}
    for k, v in comps.items():
        full[k].update(v)
    r = subprocess.run(["node", os.path.join(tmp, "rank.js")], input=json.dumps({"c": full, "a": list(alerts)}), capture_output=True, text=True)
    return json.loads(r.stdout)

T = lambda h: f"Still getting worse: the gap is growing by about 1.0 °C per hour. If that continues, router temperature could reach the 70 °C limit in about {h} hours, following the usual daily traffic pattern."
check("nothing to rank when everything is Good", rank({}) == [])
check("Problem comes before Check", rank({"WAN1": {"state": "Check"}, "Router": {"state": "Problem"}}) == ["Router:Problem", "WAN1:Check"])
check("readings stopped (No data) comes after Problem, before Check",
      rank({"WAN1": {"state": "Check"}, "WAN2": {"state": "No data"}, "Router": {"state": "Problem"}}) == ["Router:Problem", "WAN2:No data", "WAN1:Check"])
check("a Check with a time-to-limit estimate beats one without", rank({"WAN1": {"state": "Check"}, "Router": {"state": "Check", "trend": T(12)}}) == ["Router:Check", "WAN1:Check"])
check("soonest estimate first", rank({"WAN2": {"state": "Check", "trend": T(20)}, "Router": {"state": "Check", "trend": T(3.5)}}) == ["Router:Check", "WAN2:Check"])
check("'within the hour' counts as soonest", rank({"WAN1": {"state": "Check", "trend": T(5)}, "Router": {"state": "Check", "trend": T(0).replace("in about 0 hours", "within the hour")}}) == ["Router:Check", "WAN1:Check"])
w = "Still getting worse: the gap is growing by about 2.0 ms per hour."
check("'still getting worse' (no estimate) beats a steady Check", rank({"WAN1": {"state": "Check"}, "WAN2": {"state": "Check", "trend": w}}) == ["WAN2:Check", "WAN1:Check"])
A = lambda c, s: {"component": c, "start": s, "active": 1}
check("otherwise the longest-open comes first", rank({"WAN1": {"state": "Check"}, "WAN2": {"state": "Check"}},
      [A("WAN1", "2026-12-02 10:00:00"), A("WAN2", "2026-12-02 06:00:00")]) == ["WAN2:Check", "WAN1:Check"])
check("LAN alerts count towards the Router's open time", rank({"WAN1": {"state": "Check"}, "Router": {"state": "Check"}},
      [A("WAN1", "2026-12-02 10:00:00"), A("LAN", "2026-12-02 06:00:00")]) == ["Router:Check", "WAN1:Check"])
check("ended alerts are ignored for open time", rank({"WAN1": {"state": "Check"}, "WAN2": {"state": "Check"}},
      [{"component": "WAN1", "start": "2026-12-01 01:00:00", "active": 0}, A("WAN2", "2026-12-02 06:00:00"), A("WAN1", "2026-12-02 10:00:00")]) == ["WAN2:Check", "WAN1:Check"])
check("full tie keeps the order WAN 1, WAN 2, Router", rank({k: {"state": "Check"} for k in ("Router", "WAN2", "WAN1")}) == ["WAN1:Check", "WAN2:Check", "Router:Check"])

# the page's reading of the trend text must match what the analyzer really writes
e = Engine(db=":memory:", fresh=True, speed=0); c = create_app(e, "data/faults.csv").test_client()
def look(when, minutes):
    c.post("/api/control", json={"action": "jump", "value": when}); e.advance(minutes)
    return c.get("/api/status").get_json()
s = look("2026-12-03 09:00:00", 22 * 60)         # 07:00 on 4 Dec, during the fan fault: an estimate is showing (see check_day4)
R = s["components"]["Router"]
hrs = re.search(r"in about ([0-9.]+) hours", R["trend"] or "")
check("real trend text carries a number the page can read", bool(hrs) or "within the hour" in (R["trend"] or ""), (R["trend"] or "none")[:80])
open(os.path.join(tmp, "real.json"), "w").write(json.dumps({"c": s["components"], "a": s["alerts"]}))
r = subprocess.run(["node", os.path.join(tmp, "rank.js")], stdin=open(os.path.join(tmp, "real.json")), capture_output=True, text=True)
check("fan fault: Router ranked first and nothing Good is listed", json.loads(r.stdout)[0].startswith("Router:") and all(not x.endswith("Good") for x in json.loads(r.stdout)), r.stdout.strip())
s = look("2026-12-01 06:00:00", 30)
r = subprocess.run(["node", os.path.join(tmp, "rank.js")], input=json.dumps({"c": s["components"], "a": s["alerts"]}), capture_output=True, text=True)
check("quiet period: the list is empty", json.loads(r.stdout) == [], r.stdout.strip())

check("page wires the panel in and says it is not a probability", "renderAttention(s.components, s.alerts)" in html and "not a probability" in html)
print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
