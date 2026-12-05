"""HTTP service for the single-objective FJSP DRL model."""

import os

from flask import Flask, jsonify, request

from inference import DRLSolver


app = Flask(__name__)
_SOLVER = None


def get_solver() -> DRLSolver:
    global _SOLVER
    if _SOLVER is None:
        _SOLVER = DRLSolver(
            model_path=os.getenv("DRL_MODEL_PATH"),
            device=os.getenv("DRL_DEVICE"),
            sample=os.getenv("DRL_SAMPLE", "1") == "1",
            num_samples=int(os.getenv("DRL_NUM_SAMPLES", "100")),
        )
    return _SOLVER


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/solve", methods=["POST"])
def solve():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "JSON body is required"}), 400

    instance_text = payload.get("instance_text")
    if not isinstance(instance_text, str) or not instance_text.strip():
        return jsonify({"error": "instance_text is required"}), 400

    sample = payload.get("sample", True)
    try:
        result = get_solver().solve(instance_text, sample=sample)
        return jsonify(result)
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("solve failed")
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    host = os.getenv("DRL_HOST", "0.0.0.0")
    port = int(os.getenv("DRL_PORT", "8001"))
    app.run(host=host, port=port)
