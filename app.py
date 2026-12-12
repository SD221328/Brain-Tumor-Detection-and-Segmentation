"""
Brain Tumor Detection — Flask Web App
--------------------------------------
Serves the CNN classifier (+ optional U-Net segmentation / Grad-CAM) trained
in your notebook (BraTS 2020 pipeline). Upload an MRI slice image (jpg/png)
-> get Tumor / Healthy + confidence, and if a tumor is found, a segmentation
overlay, severity assessment, and Grad-CAM attention map.

Run:
    pip install -r requirements.txt
    python app.py
Then open http://localhost:5000
"""

import os
import io
import uuid
import base64
from flask import Flask, request, jsonify, render_template
from PIL import Image

import inference as inf

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# --- Routes -------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    inf.get_model()
    inf.get_unet_model()
    return jsonify(inf.get_model_status())


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use JPG, PNG, BMP or TIFF."}), 400

    try:
        file_bytes = file.read()
        x = inf.preprocess_image(file_bytes)

        result = inf.classify(x)

        save_name = f"{uuid.uuid4().hex}.png"
        Image.open(io.BytesIO(file_bytes)).convert("L").save(
            os.path.join(app.config["UPLOAD_FOLDER"], save_name)
        )

        response = {**result, "segmentation": None, "gradcam": None}

        if result["has_tumor"]:
            seg = inf.run_segmentation(x)
            if seg:
                seg = {**seg, "overlay_data_uri": to_data_uri(seg.pop("overlay_image"))}
            response["segmentation"] = seg

            gc = inf.run_gradcam(x)
            if gc:
                gc = {**gc, "overlay_data_uri": to_data_uri(gc.pop("overlay_image"))}
            response["gradcam"] = gc

        return jsonify(response)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Prediction failed: {e}"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
