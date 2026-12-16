"""How good is the time-to-limit estimate?   python eval_trend.py
Replays the 12 test days in 30-minute steps and records the estimate the page would show.
For the fan fault we know the truth: the 70 C limit is first crossed at 2026-12-04 09:54."""
import pandas as pd
from engine import Engine
from analyzer import parse

e = Engine(db=":memory:", fresh=True, speed=0)
rows = []
while not e.done:
    e.advance(30)
    t = e.feed.times[e.idx - 1]
    rows.append((t, {s: v["hours"] for s, v in e.an.trend.items()}))

truth = pd.Timestamp("2026-12-04 09:54")
print("FAN FAULT: estimated vs true time until the router first crosses 70 C")
print(f"{'time':>12} {'true (h)':>9} {'estimate (h)':>13} {'error':>8}")
errs = []
for t, tr in rows:
    t = pd.Timestamp(t)
    if t > truth or t < pd.Timestamp("2026-12-03 10:00") or tr.get("temp") is None:
        continue
    true_h = (truth - t).total_seconds() / 3600
    if tr["temp"] is not None:
        print(f"{str(t)[5:16]:>12} {true_h:9.1f} {tr['temp']:13.1f} {tr['temp'] - true_h:+8.1f}")
    errs.append((true_h, tr["temp"]))
if errs:
    import numpy as np
    a = np.array(errs)
    first = pd.Timestamp("2026-12-03 10:00")
    print(f"\nestimates shown {len(a)} times; first at {a[0, 0]:.1f} h before the crossing")
    for lo, hi in [(18, 99), (9, 18), (3, 9), (0, 3)]:
        m = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if m.any():
            print(f"  when the true time left was {lo}-{hi if hi < 99 else '+'} h: estimate was off by a median of {np.median(np.abs(a[m, 1] - a[m, 0])):.1f} h"
                  f"  (median bias {np.median(a[m, 1] - a[m, 0]):+.1f} h)")

print("\nOTHER FAULTS: did an estimate appear, and what did it say?")
for name, lo, hi in [("F03 WAN 1 degrading", "2026-11-29 00:00", "2026-11-29 12:30"), ("F10 WAN 2 step", "2026-12-05 00:00", "2026-12-05 09:00"),
                     ("F05 router overload", "2026-12-05 11:00", "2026-12-05 19:00"), ("F02 dust drift", "2026-12-06 00:00", "2026-12-08 23:59"),
                     ("F01 fan (first day, before limit talk)", "2026-12-03 10:00", "2026-12-03 23:59")]:
    seen = [(t, tr) for t, tr in rows if lo <= str(t) <= hi and tr]
    allv = [h for _, tr in seen for h in tr.values() if h is not None]
    print(f"  {name:38} estimates shown in {len(seen):3d} of {sum(1 for t,_ in rows if lo <= str(t) <= hi):3d} steps" + (f"; hours-to-limit shown {len(allv)}x, range {min(allv):.0f}-{max(allv):.0f} h" if allv else "; no hours-to-limit (latency only says 'still getting worse')" if seen else ""))
