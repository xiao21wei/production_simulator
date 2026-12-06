"""HTTP service for the packaged multi-objective FJSP NCO model."""

import os

from flask import Flask, jsonify, request

from inference import NCOSolver


app = Flask(__name__)

_SOLVER = None


def get_solver() -> NCOSolver:
    global _SOLVER
    if _SOLVER is None:
        _SOLVER = NCOSolver(
            model_path=os.getenv("NCO_MODEL_PATH"),
            device=os.getenv("NCO_DEVICE"),
            data_source=os.getenv("NCO_DATA_SOURCE", "BenchData"),
            num_candidates=int(os.getenv("NCO_NUM_CANDIDATES", "105")),
            seed=int(os.getenv("NCO_SEED", "50")),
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

    add_data_text = payload.get("add_data_text")
    num_candidates = payload.get("num_candidates", 105)
    seed = payload.get("seed", 50)

    try:
        solver = get_solver()
        result = solver.solve(
            instance_text,
            add_data_text=add_data_text if add_data_text else None,
            seed=seed,
        )
        if num_candidates and int(num_candidates) != solver.num_candidates:
            # The model and environment are lightweight; re-create the solver
            # only when the caller requests a different preference batch size.
            global _SOLVER
            _SOLVER = NCOSolver(
                model_path=os.getenv("NCO_MODEL_PATH"),
                device=os.getenv("NCO_DEVICE"),
                data_source=os.getenv("NCO_DATA_SOURCE", "BenchData"),
                num_candidates=int(num_candidates),
                seed=int(seed),
            )
            result = _SOLVER.solve(
                instance_text,
                add_data_text=add_data_text if add_data_text else None,
                seed=seed,
            )
        return jsonify(result)
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("solve failed")
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    host = os.getenv("NCO_HOST", "0.0.0.0")
    port = int(os.getenv("NCO_PORT", "8000"))
    app.run(host=host, port=port)
