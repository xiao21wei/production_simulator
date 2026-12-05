"""HTTP service for the HCPGA single-objective FJSP solver."""

import os

from flask import Flask, jsonify, request

from inference import DEFAULT_GA_ARGS, HCPGASolver


app = Flask(__name__)
_SOLVER = None


def get_solver():
    global _SOLVER
    if _SOLVER is None:
        _SOLVER = HCPGASolver(
            time_budget=float(os.getenv("HCPGA_TIME_BUDGET", "1800")),
            split=float(os.getenv("HCPGA_SPLIT", "0.3")),
            num_copies=int(os.getenv("HCPGA_NUM_COPIES", "1")),
            num_random=int(os.getenv("HCPGA_NUM_RANDOM", "30")),
        )
    return _SOLVER


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "method": "HCPGA"})


@app.route("/solve", methods=["POST"])
def solve():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "JSON body is required"}), 400

    instance_text = payload.get("instance_text")
    if not isinstance(instance_text, str) or not instance_text.strip():
        return jsonify({"error": "instance_text is required"}), 400

    seed = int(payload.get("seed", 42))
    time_budget = payload.get("time_budget", 1800)
    split = payload.get("split", 0.3)
    ga_args = payload.get("ga_args")
    if ga_args is None:
        ga_args = {}

    try:
        result = get_solver().solve(
            instance_text,
            seed=seed,
            time_budget=time_budget,
            split=split,
            ga_args=ga_args,
        )
        return jsonify(result)
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("solve failed")
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    host = os.getenv("HCPGA_HOST", "0.0.0.0")
    port = int(os.getenv("HCPGA_PORT", "8003"))
    app.run(host=host, port=port)
