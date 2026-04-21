"""
Flask API server that exposes the REAL trained PPO model
and ML BurstPredictor to the cpu.html dashboard.

Endpoints:
  GET  /                → serves cpu.html
  POST /api/init        → init env, return process list with ML predictions
  POST /api/step        → run one step with real PPO + ML, return state
  POST /api/batch       → run N steps, return all snapshots
  POST /api/reset       → reset simulation
  POST /api/predict     → single ML burst prediction
  POST /api/rl_action   → single RL action from PPO
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

# ── ensure project root is importable ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from env.workload_gen import WorkloadGenerator
from env.cpu_env import CPUSchedulerEnv
from models.ppo_agent import PPOAgent
from models.burst_predictor import BurstPredictor

# ─────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# Custom JSON encoder that handles numpy types globally
import json as _json

class NumpyEncoder(_json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

from flask.json.provider import DefaultJSONProvider
class NumpyJSONProvider(DefaultJSONProvider):
    def dumps(self, obj, **kwargs):
        kwargs.setdefault("cls", NumpyEncoder)
        return super().dumps(obj, **kwargs)

app.json_provider_class = NumpyJSONProvider
app.json = NumpyJSONProvider(app)

# ── Global simulation state ─────────────────────────────────
class SimState:
    def __init__(self):
        self.env = None
        self.agent = None
        self.state = None
        self.done = False
        self.step_count = 0
        self.history = []  # list of step snapshots

    def init(self, n_procs=6, seed=42):
        gen = WorkloadGenerator(seed=seed)
        procs = gen.generate(n=n_procs)

        self.env = CPUSchedulerEnv(procs)
        self.agent = PPOAgent(self.env)
        self.agent.load()
        self.state, _ = self.env.reset()
        self.done = False
        self.step_count = 0
        self.history = []

    def _serialize_process(self, p):
        """Serialize process, converting numpy types to native Python."""
        def _py(v):
            if v is None:
                return None
            if hasattr(v, 'item'):  # numpy scalar
                return v.item()
            return v

        return {
            "pid": _py(p.pid),
            "burst": _py(p.burst),
            "remaining": _py(p.remaining),
            "queue_level": _py(p.queue_level),
            "vruntime": round(float(p.vruntime), 2),
            "arrival": _py(p.arrival),
            "start_time": _py(p.start_time),
            "finish_time": _py(p.finish_time),
            "is_interactive": 1 if int(p.burst) < 8 else 0,
        }

    def _serialize_queues(self):
        result = []
        for i, q in enumerate(self.env.queues):
            procs = [self._serialize_process(p) for _, _, p in q]
            result.append({"level": i, "processes": procs})
        return result

    def get_full_state(self):
        cur = None
        if self.env.current_process:
            cur = self._serialize_process(self.env.current_process)

        return {
            "time": self.env.time,
            "step": self.step_count,
            "done": self.done,
            "current_process": cur,
            "queues": self._serialize_queues(),
            "processes": [self._serialize_process(p) for p in self.env.processes],
        }

    def do_step(self):
        if self.done:
            return self.get_full_state()

        p = self.env.current_process
        if p is None:
            self.done = True
            return self.get_full_state()

        # ── ML prediction (real BurstPredictor) ──
        pred, conf = self.env.predictor.predict(p)
        ml_type = "Interactive" if pred == 1 else "CPU-bound"

        # ── RL action (real PPO) ──
        raw_action = self.agent.model.predict(self.state)[0]
        action = int(raw_action.item()) if hasattr(raw_action, "item") else int(raw_action)
        action_name = ["Promote", "Stay", "Demote"][action]

        # ── Step the env ──
        new_state, reward, done_flag, _, _ = self.env.step(action)
        self.state = new_state
        self.step_count += 1

        if done_flag:
            self.done = True

        snapshot = self.get_full_state()
        snapshot["last_decision"] = {
            "pid": p.pid,
            "ml_prediction": ml_type,
            "ml_confidence": round(float(conf), 4),
            "rl_action": action,
            "rl_action_name": action_name,
            "reward": round(float(reward), 2),
            "burst_pred": int(pred),
        }

        self.history.append(snapshot["last_decision"])
        return snapshot


SIM = SimState()

# ─────────────────────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_file(os.path.join(os.path.dirname(__file__), "cpu.html"))


@app.route("/api/init", methods=["POST"])
def api_init():
    data = request.get_json(silent=True) or {}
    n = data.get("n_procs", 6)
    seed = data.get("seed", 42)
    SIM.init(n_procs=n, seed=seed)
    return jsonify({"ok": True, **SIM.get_full_state()})


@app.route("/api/step", methods=["POST"])
def api_step():
    if SIM.env is None:
        SIM.init()
    return jsonify(SIM.do_step())


@app.route("/api/batch", methods=["POST"])
def api_batch():
    """Run N steps, return array of snapshots."""
    if SIM.env is None:
        SIM.init()
    data = request.get_json(silent=True) or {}
    n = min(data.get("n", 5), 50)
    results = []
    for _ in range(n):
        snap = SIM.do_step()
        results.append(snap)
        if SIM.done:
            break
    return jsonify({"steps": results, "done": SIM.done})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    data = request.get_json(silent=True) or {}
    n = data.get("n_procs", 6)
    seed = data.get("seed", 42)
    SIM.init(n_procs=n, seed=seed)
    return jsonify({"ok": True, **SIM.get_full_state()})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Single ML burst prediction.
    Expects JSON: { "inter_event_times": [...], "burst": 10 }
    Returns: { "prediction": 0|1, "type": "Interactive"|"CPU-bound", "confidence": 0.95 }
    """
    if SIM.env is None:
        SIM.init()

    data = request.get_json(silent=True) or {}

    from env.process import Process
    dummy = Process(pid=0, arrival=0, burst=data.get("burst", 10))
    dummy.inter_event_times = data.get("inter_event_times", [])

    pred, conf = SIM.env.predictor.predict(dummy)
    return jsonify({
        "prediction": int(pred),
        "type": "Interactive" if pred == 1 else "CPU-bound",
        "confidence": round(float(conf), 4),
    })


@app.route("/api/rl_action", methods=["POST"])
def api_rl_action():
    """
    Single RL action from PPO.
    Expects JSON: { "state": [queue_norm, pred, confidence, burst_flag] }
    Returns: { "action": 0|1|2, "action_name": "Promote"|"Stay"|"Demote" }
    """
    if SIM.env is None:
        SIM.init()

    data = request.get_json(silent=True) or {}
    obs = np.array(data.get("state", [0, 0, 0.5, 0]), dtype=np.float32)
    raw = SIM.agent.model.predict(obs)[0]
    action = int(raw.item()) if hasattr(raw, "item") else int(raw)
    return jsonify({
        "action": action,
        "action_name": ["Promote", "Stay", "Demote"][action],
    })


@app.route("/api/history", methods=["GET"])
def api_history():
    return jsonify({"history": SIM.history[-100:]})


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  RL+ML CPU Scheduler API Server")
    print("  Open http://localhost:5050 in your browser\n")
    app.run(host="0.0.0.0", port=5050, debug=False)
