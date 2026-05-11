"""
app.py
Flask web application for lung sound classification.
Upload audio → Preprocess → CNN Prediction → Display Results
"""

import os
import json
import uuid
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from preprocess import preprocess_audio_file

# ── App Configuration ───────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB max upload
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'uploads')

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a'}

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ── Load Model and Config ──────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'lung_sound_model.keras')
CONFIG_PATH = os.path.join(MODEL_DIR, 'model_config.json')

model = None
config = None

# Default class names (used if config not found)
DEFAULT_CLASS_NAMES = [
    "Asthma",
    "Bronchiectasis",
    "COPD",
    "Heart_Failure",
    "Lung_Fibrosis",
    "Normal",
    "Pleural_Effusion",
    "Pneumonia"
]

# Disease information for frontend display
DISEASE_INFO = {
    "Asthma": {
        "description": "A chronic condition where airways narrow, swell, and produce extra mucus, making breathing difficult.",
        "symptoms": ["Shortness of breath", "Chest tightness", "Wheezing", "Coughing (especially at night)", "Difficulty sleeping"],
        "severity": "Chronic — Requires long-term management",
        "color": "#F59E0B"
    },
    "Bronchiectasis": {
        "description": "A condition where the bronchial tubes of the lungs are permanently widened, leading to mucus buildup and recurrent infections.",
        "symptoms": ["Chronic cough with mucus", "Shortness of breath", "Wheezing", "Recurring chest infections", "Fatigue"],
        "severity": "Chronic — Requires ongoing management",
        "color": "#EC4899"
    },
    "COPD": {
        "description": "Chronic Obstructive Pulmonary Disease — a group of lung diseases that block airflow and make breathing difficult.",
        "symptoms": ["Chronic cough", "Mucus production", "Shortness of breath", "Wheezing", "Fatigue"],
        "severity": "Progressive — Early treatment is critical",
        "color": "#EF4444"
    },
    "Heart_Failure": {
        "description": "A condition where the heart doesn't pump blood as well as it should, causing fluid buildup in the lungs.",
        "symptoms": ["Shortness of breath", "Fatigue and weakness", "Swelling in legs/ankles", "Rapid heartbeat", "Persistent cough"],
        "severity": "Serious — Requires immediate medical attention",
        "color": "#DC2626"
    },
    "Lung_Fibrosis": {
        "description": "A condition where lung tissue becomes damaged and scarred, making it difficult for the lungs to work properly.",
        "symptoms": ["Dry cough", "Shortness of breath", "Fatigue", "Unexplained weight loss", "Aching joints and muscles"],
        "severity": "Progressive — Requires specialist care",
        "color": "#6366F1"
    },
    "Normal": {
        "description": "No abnormal lung sounds detected. The breathing pattern appears healthy and normal.",
        "symptoms": ["No abnormal symptoms detected"],
        "severity": "Healthy",
        "color": "#10B981"
    },
    "Pleural_Effusion": {
        "description": "A buildup of excess fluid between the layers of the pleura outside the lungs, causing breathing difficulty.",
        "symptoms": ["Chest pain", "Dry cough", "Difficulty breathing", "Orthopnea", "Fever"],
        "severity": "Moderate to Serious — Needs medical evaluation",
        "color": "#8B5CF6"
    },
    "Pneumonia": {
        "description": "An infection that inflames the air sacs in one or both lungs, which may fill with fluid or pus.",
        "symptoms": ["Chest pain when breathing", "Cough with phlegm", "Fever and chills", "Difficulty breathing", "Fatigue"],
        "severity": "Serious — Requires prompt treatment",
        "color": "#F97316"
    }
}


def load_model():
    """Load the trained CNN model and configuration."""
    global model, config

    if os.path.exists(MODEL_PATH):
        print(f"Loading model from {MODEL_PATH}...")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")
    else:
        print(f"WARNING: Model not found at {MODEL_PATH}")
        print("Please train the model first using: python train.py")
        print("The app will run in DEMO MODE with random predictions.\n")
        model = None

    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, 'r') as f:
            config = json.load(f)
        print(f"Config loaded. Classes: {config['class_names']}")
    else:
        config = {"class_names": DEFAULT_CLASS_NAMES, "num_classes": 6}


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_audio(file_path):
    """
    Run prediction on an audio file.
    Returns dict with predicted class, confidence, and all probabilities.
    """
    class_names = config.get('class_names', DEFAULT_CLASS_NAMES)

    # Preprocess the audio file
    spectrograms = preprocess_audio_file(file_path)

    if model is not None:
        # Run CNN prediction on all snippets
        predictions = model.predict(spectrograms, verbose=0)

        # Average predictions across all snippets (ensemble/majority voting)
        avg_prediction = np.mean(predictions, axis=0)

    else:
        # DEMO MODE: Generate realistic-looking random predictions
        print("Running in DEMO MODE (no trained model loaded)")
        avg_prediction = np.random.dirichlet(np.ones(len(class_names)) * 0.5)

    # Get top prediction
    predicted_idx = np.argmax(avg_prediction)
    predicted_class = class_names[predicted_idx]
    confidence = float(avg_prediction[predicted_idx]) * 100

    # Build probability list for all classes
    probabilities = []
    for i, class_name in enumerate(class_names):
        probabilities.append({
            "class": class_name,
            "probability": round(float(avg_prediction[i]) * 100, 2)
        })

    # Sort by probability (highest first)
    probabilities.sort(key=lambda x: x['probability'], reverse=True)

    # Get disease info
    disease_data = DISEASE_INFO.get(predicted_class, {
        "description": "No information available.",
        "symptoms": [],
        "severity": "Unknown",
        "color": "#6B7280"
    })

    result = {
        "success": True,
        "prediction": predicted_class,
        "confidence": round(confidence, 2),
        "probabilities": probabilities,
        "description": disease_data["description"],
        "symptoms": disease_data["symptoms"],
        "severity": disease_data["severity"],
        "color": disease_data["color"],
        "num_snippets": len(spectrograms),
        "demo_mode": model is None
    }

    return result


# ── Routes ──────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle audio file upload and return prediction."""
    try:
        # Check if file is in request
        if 'audio_file' not in request.files:
            return jsonify({"success": False, "error": "No audio file uploaded"}), 400

        file = request.files['audio_file']

        if file.filename == '':
            return jsonify({"success": False, "error": "No file selected"}), 400

        if not allowed_file(file.filename):
            return jsonify({
                "success": False,
                "error": f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400

        # Save file temporarily
        filename = secure_filename(f"{uuid.uuid4().hex}_{file.filename}")
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        try:
            # Run prediction
            result = predict_audio(file_path)
            return jsonify(result)

        finally:
            # Always delete the uploaded file after processing (privacy)
            if os.path.exists(file_path):
                os.remove(file_path)

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Error processing audio: {str(e)}"
        }), 500


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "running",
        "model_loaded": model is not None,
        "classes": config.get('class_names', DEFAULT_CLASS_NAMES) if config else DEFAULT_CLASS_NAMES
    })


# ── Main ────────────────────────────────────────────────────────

if __name__ == '__main__':
    load_model()
    print("\n" + "=" * 50)
    print("  Lung Sound Classifier — Flask Server")
    print("  Open http://127.0.0.1:5000 in your browser")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
