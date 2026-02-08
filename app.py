from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)

model = tf.keras.models.load_model("model/aqi_model.h5")

CATEGORIES = [
    "Good (0-50)",
    "Satisfactory (51-100)",
    "Moderately Polluted (101-200)",
    "Poor (201-300)",
    "Very Poor (301-400)",
    "Severe (401-500)"
]

IMG_SIZE = 224

UPLOAD_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        file = request.files["image"]
        img_path = os.path.join(UPLOAD_FOLDER, "uploaded.jpg")
        file.save(img_path)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        preds = model.predict(img)
        class_index = np.argmax(preds)
        prediction = CATEGORIES[class_index]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
