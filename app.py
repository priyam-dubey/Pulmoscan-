"""
PulmoScan — Flask Inference API
Serves the trained model as a REST endpoint for chest X-ray prediction.
"""
import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS, cross_origin

from pulmoscan.Utils import decode_base64_image
from pulmoscan.Pipeline.Prediction_Pipeline import PredictionPipeline

os.putenv("LANG", "en_US.UTF-8")
os.putenv("LC_ALL", "en_US.UTF-8")

app = Flask(__name__)
CORS(app)

UPLOAD_FILENAME = "scan_input.jpg"


class PulmoScanApp:
    """Wraps the prediction pipeline for the Flask app lifecycle."""

    def __init__(self):
        self.upload_path = UPLOAD_FILENAME
        self.classifier = PredictionPipeline(self.upload_path)

    def classify(self, b64_image: str) -> list:
        decode_base64_image(b64_image, self.upload_path)
        # Re-init to pick up the new image file path
        self.classifier = PredictionPipeline(self.upload_path)
        return self.classifier.predict()


app_instance = PulmoScanApp()


@app.route("/", methods=["GET"])
@cross_origin()
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
@cross_origin()
def predict():
    payload = request.get_json()
    if not payload or "image" not in payload:
        return jsonify({"error": "Missing 'image' field in request body"}), 400

    try:
        result = app_instance.classify(payload["image"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "PulmoScan VGG16"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
