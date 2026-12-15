"""Flask app: browser -> /api/predict -> predictor.Classifier -> ResNet-18."""
import io
import json
import os
import re

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from predictor import Classifier

MAX_BYTES = 8 * 1024 * 1024
ALLOWED = {"PNG", "JPEG", "WEBP"}
MIN_SIDE = 32
STATEMENT = ("Decision support for research triage. The label is an approximate guess from a model "
             "trained on volunteer labels, not scientific ground truth.")

Image.MAX_IMAGE_PIXELS = 50_000_000
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
clf = Classifier()


def metrics():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics.json")
    return json.load(open(p)) if os.path.exists(p) else None


def bad(msg, code=400):
    return jsonify(error=msg), code


@app.errorhandler(413)
def too_big(_):
    return bad("File is larger than 8 MB.", 413)


@app.get("/")
def index():
    return render_template("index.html", m=metrics(), thr=clf.threshold)


@app.get("/samples/<name>")
def sample(name):
    if not re.fullmatch(r"sample_\d\.png", name):
        abort(404)
    return send_from_directory(os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples"), name, max_age=3600)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/api/predict")
def predict():
    f = request.files.get("image")
    if f is None or f.filename == "":
        return bad("No image uploaded. Choose a PNG, JPEG or WebP file.")
    data = f.read()
    if not data:
        return bad("The uploaded file is empty.")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return bad("That file is not a readable image. Use PNG, JPEG or WebP.")
    if fmt not in ALLOWED:
        return bad(f"Unsupported image type {fmt}. Use PNG, JPEG or WebP.")
    if min(img.size) < MIN_SIDE:
        return bad(f"Image is too small. Minimum side is {MIN_SIDE} pixels.")
    out = clf.predict(img)
    out["statement"] = STATEMENT
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
