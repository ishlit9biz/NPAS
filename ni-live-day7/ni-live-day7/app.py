"""Small web server: the status page and a JSON API for it."""
import os
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))


def create_app(engine, faults_csv=None):
    app = Flask(__name__, static_folder=os.path.join(HERE, "web"), static_url_path="")

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/api/status")
    def status():
        if not engine.paused and not engine.done:
            n = 2000 if engine.speed <= 0 else max(1, int(round(engine.speed)))
            engine.advance(n)
        return jsonify(engine.snapshot())
    
    @app.get("/api/alerts")
    def alerts():
        return jsonify(engine.store.alerts(min(int(request.args.get("limit", 100)), 1000),
                                           rule=request.args.get("rule"),
                                           active_only=request.args.get("active") == "1"))

    @app.get("/api/faults")
    def faults():
        """The simulator's answer key, used only for the demo 'jump to' list."""
        lab = pd.read_csv(faults_csv or os.path.join(HERE, "data", "faults.csv"), parse_dates=["onset"])
        return jsonify([{"id": r.fault_id, "kind": r.kind.replace("_", " "), "onset": str(r.onset)} for r in lab.itertuples()])

    @app.post("/api/control")
    def control():
        d = request.get_json(force=True)
        a = d.get("action")
        if a == "pause":
            engine.paused = True
        elif a == "resume":
            engine.paused = False
        elif a == "speed":
            engine.speed = float(d["value"])
        elif a == "jump":
            engine.jump(d["value"])
        elif a == "restart":
            engine.jump(str(engine.feed.start))
        else:
            return jsonify({"error": "unknown action"}), 400
        return jsonify({"ok": True})

    return app

from engine import Engine

engine = Engine(db="/tmp/npas.db", fresh=True)
app = create_app(engine)