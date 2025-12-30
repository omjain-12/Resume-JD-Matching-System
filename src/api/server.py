from flask import Flask, jsonify, request

from src.config.config import AppConfig
from src.models.encoder import load_encoder
from src.pipeline.matcher import Matcher


def create_app(config: AppConfig) -> Flask:
    encoder = load_encoder(config.model_dir)
    if encoder is None:
        raise RuntimeError("Model not found. Train first or place a SavedModel in artifacts/model.")

    matcher = Matcher(encoder=encoder, config=config)

    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/match")
    def match():
        payload = request.get_json(force=True, silent=True) or {}
        resume_text = payload.get("resume_text", "")
        jd_text = payload.get("job_description", "")
        top_k = int(payload.get("top_k", 5))
        if not resume_text or not jd_text:
            return jsonify({"error": "resume_text and job_description are required"}), 400

        score = matcher.score_pair(resume_text, jd_text)
        matches = matcher.top_matches(resume_text, top_k=top_k)
        return jsonify({"similarity": score, "top_matches": matches})

    return app
