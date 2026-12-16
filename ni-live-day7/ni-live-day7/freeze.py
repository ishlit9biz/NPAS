"""Write (or verify) FROZEN.json: SHA-256 of every file that decides what the system does.   python freeze.py [--verify]
The final evaluation refuses to run unless these hashes still match, so its numbers cannot come from settings changed after the new data was seen."""
import hashlib, json, sys, datetime
FILES = ["config.py", "analyzer.py", "ml_analyzer.py", "features.py", "train.py", "train_traffic.py", "engine.py", "store.py",
         "models/expected.joblib", "models/traffic.joblib", "models/traffic_limits.json", "data/synthetic.csv", "data/faults.csv"]
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
if "--verify" in sys.argv:
    old = json.load(open("FROZEN.json"))["files"]
    bad = [f for f in FILES if old.get(f) != h(f)]
    print("FROZEN: all", len(FILES), "files unchanged since", json.load(open("FROZEN.json"))["frozen_at"] if not bad else "CHANGED: " + ", ".join(bad))
    sys.exit(1 if bad else 0)
json.dump({"frozen_at": datetime.datetime.now().isoformat(timespec="seconds"), "files": {f: h(f) for f in FILES}}, open("FROZEN.json", "w"), indent=1)
print("froze", len(FILES), "files")
