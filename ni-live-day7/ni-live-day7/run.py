"""One command starts everything:   python run.py        then open http://127.0.0.1:5000

  python run.py --fresh            forget stored history and start the replay from the beginning
  python run.py --speed 96         faster replay (simulated minutes per real second; 24 = one day per minute)
  python run.py --headless         no web page: run the whole replay at full speed and print the alerts
Without --fresh, a restart carries on from where the last run stopped.
"""
import argparse
import logging
from engine import Engine
from config import *

p = argparse.ArgumentParser()
p.add_argument("--fresh", action="store_true")
p.add_argument("--speed", type=float, default=DEFAULT_SPEED)
p.add_argument("--port", type=int, default=5000)
p.add_argument("--headless", action="store_true")
p.add_argument("--fixed-only", action="store_true", help="switch the learned checks off (the plain baseline)")
p.add_argument("--db", default=DB_PATH)
p.add_argument("--csv", default=CSV_PATH)
p.add_argument("--final-test", action="store_true", help="replay the new, never-tuned test set (data/final_test.csv)")
args = p.parse_args()
FAULTS = "data/faults.csv"
if args.final_test:
    args.csv, FAULTS = "data/final_test.csv", "data/final_faults.csv"
    if args.db == DB_PATH:
        args.db = "data/live_final.db"

if args.headless:
    e = Engine(db=args.db, csv=args.csv, fresh=args.fresh, speed=0, mode="fixed" if args.fixed_only else "auto")
    e.advance(10 ** 7)
    print(e.store.counts())
    for a in reversed(e.store.alerts(1000)):
        print(f"{a['start']}  {a['component']:6} {a['rule']:12} {a['message']}")
else:
    from app import create_app
    e = Engine(db=args.db, csv=args.csv, fresh=args.fresh, speed=args.speed, mode="fixed" if args.fixed_only else "auto")
    e.start()
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    print(f"Open http://127.0.0.1:{args.port}   (Ctrl+C to stop)")
    create_app(e, FAULTS).run(host="127.0.0.1", port=args.port, threaded=True)
