"""
Cloud Ingestion API Flask Application Factory (V2.3 Stage 3B)
===============================================================
Minimal isolated Flask server factory exposing:
- `GET /healthz`: database-free process health endpoint
- `POST /api/v1/sync/attendance`: Stage 1 compatible attendance ingestion route

Strict safeguards:
- `MAX_CONTENT_LENGTH = 131072` (128 KiB request size limit)
- Debug mode strictly disabled by default
- Sanitized JSON error handlers preventing traceback or secret leakage
- Zero desktop CV/ML dependencies
"""

from typing import Any, Mapping, Optional

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException

from cloud.ingest import ingest_bp

MAX_REQUEST_BYTES = 131072


def create_app(test_config: Optional[Mapping[str, Any]] = None) -> Flask:
    """Create and configure the isolated Flask cloud ingestion application."""
    flask_app = Flask(__name__)
    flask_app.config.update(
        DEBUG=False,
        TESTING=False,
        PROPAGATE_EXCEPTIONS=False,
        MAX_CONTENT_LENGTH=MAX_REQUEST_BYTES,
    )
    flask_app.json.sort_keys = False
    if test_config:
        flask_app.config.update(test_config)
        # Ensure DEBUG stays explicitly off unless caller deliberately overrides in dev harness
        if "DEBUG" not in test_config:
            flask_app.config["DEBUG"] = False

    flask_app.register_blueprint(ingest_bp)

    @flask_app.route("/healthz", methods=["GET"])
    def healthz():
        """Database-free process liveness probe."""
        return jsonify({"status": "ok"}), 200

    @flask_app.errorhandler(400)
    def handle_bad_request(_exc):
        return jsonify({"error": "bad_request", "message": "Malformed or invalid request"}), 400

    @flask_app.errorhandler(401)
    def handle_unauthorized(_exc):
        resp = jsonify({"error": "unauthorized", "message": "Authentication required"})
        resp.headers["WWW-Authenticate"] = "Bearer"
        return resp, 401

    @flask_app.errorhandler(403)
    def handle_forbidden(_exc):
        return jsonify({"error": "forbidden", "message": "Access forbidden"}), 403

    @flask_app.errorhandler(404)
    def handle_not_found(_exc):
        return jsonify({"error": "not_found", "message": "Endpoint not found"}), 404

    @flask_app.errorhandler(405)
    def handle_method_not_allowed(_exc):
        return jsonify({"error": "method_not_allowed", "message": "HTTP method not allowed"}), 405

    @flask_app.errorhandler(413)
    def handle_payload_too_large(_exc):
        return (
            jsonify(
                {
                    "error": "payload_too_large",
                    "message": f"Request body exceeds maximum size of {MAX_REQUEST_BYTES} bytes",
                }
            ),
            413,
        )

    @flask_app.errorhandler(415)
    def handle_unsupported_media_type(_exc):
        return (
            jsonify(
                {
                    "error": "unsupported_media_type",
                    "message": "Content-Type must be application/json",
                }
            ),
            415,
        )

    @flask_app.errorhandler(429)
    def handle_rate_limited(_exc):
        return jsonify({"error": "rate_limited", "message": "Rate limit exceeded"}), 429

    @flask_app.errorhandler(500)
    def handle_internal_error(_exc):
        return jsonify({"error": "internal_error", "message": "Internal server error"}), 500

    @flask_app.errorhandler(503)
    def handle_service_unavailable(_exc):
        return jsonify({"error": "service_unavailable", "message": "Service temporarily unavailable"}), 503

    @flask_app.errorhandler(Exception)
    def handle_unexpected_exception(exc):
        if isinstance(exc, HTTPException):
            code = int(exc.code or 500)
            return jsonify({"error": "http_error", "message": exc.name}), code
        return jsonify({"error": "internal_error", "message": "Internal server error"}), 500

    return flask_app


app = create_app()
