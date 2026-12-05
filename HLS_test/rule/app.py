"""HTTP service for the six FJSP priority dispatching rules."""

from flask import Flask, jsonify, request

from rule_solver import RULE_NAMES, solve, solve_all


app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "rules": RULE_NAMES})


@app.route("/solve", methods=["POST"])
def solve_rule():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "JSON body is required"}), 400

    instance_text = payload.get("instance_text")
    if not isinstance(instance_text, str) or not instance_text.strip():
        return jsonify({"error": "instance_text is required"}), 400

    rule = payload.get("rule")
    try:
        if rule:
            result = solve(instance_text, rule)
        else:
            result = solve_all(instance_text)
        return jsonify(result)
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("solve failed")
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    import os

    host = os.getenv("RULE_HOST", "0.0.0.0")
    port = int(os.getenv("RULE_PORT", "8002"))
    app.run(host=host, port=port)
