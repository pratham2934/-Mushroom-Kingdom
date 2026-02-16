import os
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
app = Flask(__name__)



model = load_model("mushroom.h5")

IMAGE_SIZE = (160, 160)
CLASS_NAMES = ['Boletus', 'Lactarius', 'Russula']

UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


@app.route('/')
def index():
    return render_template("index.html")


@app.route('/about')
def about():
    return render_template("about.html")


@app.route("/images")
def images():
    return render_template("images.html")



@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        file = request.files['file']
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        img = image.load_img(filepath, target_size=IMAGE_SIZE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        preds = model.predict(img_array)
        predicted_class = CLASS_NAMES[np.argmax(preds)]
        confidence = round(100 * np.max(preds), 2)

        return render_template("output.html",
                               prediction=predicted_class,
                               confidence=confidence,
                               filename=file.filename)

    return render_template("predict.html")

print("Template folder path:", app.template_folder)

if __name__ == "__main__":
    app.run(debug=True)
