from flask import Flask,request,render_template,jsonify
import numpy as np
import pickle
import os
import logging
import os

# creating flask app
app = Flask(__name__, static_folder="static", template_folder="templates")

# basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("crop-recommender")


def load_artifacts():
    # Check for model files in current directory
    model_files = ["model.pkl", "standscaler.pkl", "minmaxscaler.pkl"]
    
    for file in model_files:
        if not os.path.exists(file):
            logger.error(f"Missing file: {file}")
            raise FileNotFoundError(
                f"Required artifacts not found. Please run train_model.py to generate model and scalers."
            )
    
    with open("model.pkl", "rb") as f:
        model_loaded = pickle.load(f)
    with open("standscaler.pkl", "rb") as f:
        sc_loaded = pickle.load(f)
    with open("minmaxscaler.pkl", "rb") as f:
        ms_loaded = pickle.load(f)
    
    logger.info("Model artifacts loaded successfully")
    return model_loaded, sc_loaded, ms_loaded


LAZY_LOAD = os.getenv("LAZY_MODEL_LOAD", "0") == "1"
model = sc = ms = None
if not LAZY_LOAD:
    model, sc, ms = load_artifacts()


@app.route('/')
def index():
    return render_template("index.html")


@app.route("/predict",methods=['POST'])
def predict():
    global model, sc, ms
    if model is None or sc is None or ms is None:
        model, sc, ms = load_artifacts()
    try:
        N = float(request.form['Nitrogen'])
        P = float(request.form['Phosporus'])
        K = float(request.form['Potassium'])
        temp = float(request.form['Temperature'])
        humidity = float(request.form['Humidity'])
        ph = float(request.form['Ph'])
        rainfall = float(request.form['Rainfall'])
    except Exception:
        logger.exception("Invalid input values received")
        return render_template('index.html', result="Invalid input values. Please enter numeric data." )

    feature_list = [N, P, K, temp, humidity, ph, rainfall]
    single_pred = np.array(feature_list, dtype=float).reshape(1, -1)

    scaled_features = ms.transform(single_pred)
    final_features = sc.transform(scaled_features)
    prediction = model.predict(final_features)

    crop_dict = {
        1: "Apple", 2: "Banana", 3: "Blackgram", 4: "Chickpea", 5: "Coconut",
        6: "Coffee", 7: "Cotton", 8: "Grapes", 9: "Jute", 10: "Kidneybeans",
        11: "Lentil", 12: "Maize", 13: "Mango", 14: "Mothbeans", 15: "Mungbean",
        16: "Muskmelon", 17: "Orange", 18: "Papaya", 19: "Pigeonpeas",
        20: "Pomegranate", 21: "Rice", 22: "Watermelon"
    }

    if prediction[0] in crop_dict:
        crop = crop_dict[int(prediction[0])]
        result = f"{crop} is the best crop to be cultivated right there"
    else:
        result = "Sorry, we could not determine the best crop to be cultivated with the provided data."
    return render_template('index.html', result=result)


@app.route('/health', methods=['GET'])
def health():
    try:
        _ = model
        _ = sc
        _ = ms
        return jsonify({"status": "ok"}), 200
    except Exception as e:
        logger.exception("Health check failed")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.errorhandler(404)
def not_found(e):
    return render_template("index.html", result=None), 404


@app.errorhandler(500)
def server_error(e):
    logger.exception("Unhandled server error")
    return render_template("index.html", result="An internal error occurred. Please try again."), 500


if __name__ == "__main__":
    app.run(debug=True)