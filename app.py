from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
import cv2
import base64

app = Flask(__name__)
CORS(app)  

# ✅ Load MobileNetV2 model for embeddings
model = tf.keras.applications.MobileNetV2(
    weights="imagenet", include_top=False, pooling="avg"
)

# -------------------------------
# 🔹 Helper Functions
# -------------------------------
def preprocess_image(image_base64: str):
    """Decode base64 image and preprocess for MobileNetV2"""
    try:
        img_data = base64.b64decode(image_base64.split(",")[-1])  # strip prefix if present
        np_arr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("Invalid image data")

        img = cv2.resize(img, (224, 224))
        img = img.astype("float32") / 255.0
        return np.expand_dims(img, axis=0)
    except Exception as e:
        raise ValueError(f"Image preprocessing failed: {str(e)}")

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# -------------------------------
# 🔹 API Routes
# -------------------------------

# 👉 Generate embedding for user registration
@app.route("/register-face", methods=["POST"])
def register_face():
    data = request.json
    image = data.get("image")
    if not image:
        return jsonify({"error": "Image required"}), 400

    try:
        processed = preprocess_image(image)
        embedding = model(processed).numpy()[0].tolist()
        return jsonify({"embedding": embedding})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 👉 Verify live image against stored embedding
@app.route("/verify-face", methods=["POST"])
def verify_face():
    data = request.json
    stored_embedding = data.get("stored_embedding")
    live_image = data.get("image")

    if stored_embedding is None or live_image is None:
        return jsonify({"error": "stored_embedding & image required"}), 400

    try:
        processed = preprocess_image(live_image)
        new_embedding = model(processed).numpy()[0]

        stored_embedding = np.array(stored_embedding, dtype="float32")

        similarity = cosine_similarity(new_embedding, stored_embedding)
        match = similarity >= 0.85  # ✅ similarity threshold

        return jsonify({
            "match": bool(match),
            "confidence": round(similarity, 4)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -------------------------------
# 🔹 Run Flask App
# -------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
