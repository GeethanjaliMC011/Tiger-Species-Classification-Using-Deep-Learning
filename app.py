from flask import Flask, render_template, request, url_for
import os
import uuid
import csv
import numpy as np
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import precision_score, f1_score
from utils.utils import preprocess_image

# Initialize Flask App
app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = os.path.join('static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
CSV_HISTORY_PATH = 'prediction_history.csv'
MODEL_PATH = 'model/tiger_classifier_model.h5'
THRESHOLD = 70.0  # percent

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB max upload

# Load trained model
model = load_model(MODEL_PATH)

# Define class labels
class_labels = ['Amur Tiger', 'Bengal Tiger']

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Helper: Check allowed file types
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Helper: Load history from CSV (skip empty rows)
def load_history():
    if not os.path.exists(CSV_HISTORY_PATH):
        return []
    with open(CSV_HISTORY_PATH, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        rows = []
        for row in reader:
            # Keep only rows with at least one non-empty cell
            if any((val is not None) and str(val).strip() for val in row.values()):
                rows.append(row)
        return rows

# --- Metrics (precision, F1) computed from validation/test set and cached ---
METRICS_CACHE = {"precision": None, "f1": None}


def _compute_metrics_from_dir(data_dir):
    """Compute weighted precision and F1 using a directory of labeled images.
    Returns (precision_pct, f1_pct) as rounded floats.
    """
    try:
        datagen = ImageDataGenerator(rescale=1.0 / 255)
        gen = datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=32,
            class_mode='categorical',
            shuffle=False,
        )
        preds = model.predict(gen, verbose=0)
        y_pred = np.argmax(preds, axis=1)
        y_true = gen.classes
        prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        return float(np.round(prec * 100.0, 1)), float(np.round(f1 * 100.0, 1))
    except Exception:
        return None, None


def get_display_metrics():
    """Get precision and F1 (in percent) for display, computing once and caching."""
    if METRICS_CACHE["precision"] is not None and METRICS_CACHE["f1"] is not None:
        return METRICS_CACHE

    # Prefer validation set, fallback to test set
    val_dir = os.path.join('dataset', 'val')
    test_dir = os.path.join('dataset', 'test')
    precision_pct = f1_pct = None

    if os.path.isdir(val_dir):
        precision_pct, f1_pct = _compute_metrics_from_dir(val_dir)
    if (precision_pct is None or f1_pct is None) and os.path.isdir(test_dir):
        precision_pct, f1_pct = _compute_metrics_from_dir(test_dir)

    # Fallback to zeros if computation failed
    if precision_pct is None:
        precision_pct = 0.0
    if f1_pct is None:
        f1_pct = 0.0

    METRICS_CACHE["precision"] = precision_pct
    METRICS_CACHE["f1"] = f1_pct
    return METRICS_CACHE

# Route: Home
@app.route('/')
def index():
    return render_template('index.html')

# Route: Predict
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return 'No file part in request', 400

    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400

    if not allowed_file(file.filename):
        return 'Invalid file type. Only JPG, JPEG, PNG allowed.', 400

    # Save uploaded file
    original_filename = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{original_filename}"
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
    file.save(file_path)

    # Preprocess image and make prediction
    try:
        img_array = preprocess_image(file_path)  # shape: (1, 224, 224, 3)
        preds = model.predict(img_array)[0]
        # Convert to percent for readability (logic values)
        probs_percent = np.round(preds * 100.0, 2).astype(float)
        pred_index = int(np.argmax(preds))
        top_label = class_labels[pred_index]
        # Use original (unreduced) confidence for decisioning and CSV
        confidence = float(np.round(probs_percent[pred_index], 2))
        is_confident = confidence >= THRESHOLD
        display_prediction = top_label if is_confident else 'cannot detect'

        # Display-only: reduce by 5% multiplicatively
        display_probs_percent = np.round(np.clip(probs_percent * 0.95, 0.0, 100.0), 2)
        confidence_display = float(display_probs_percent[pred_index])

        # Message without exposing threshold value
        message = None if is_confident else f'Confidence {confidence_display}% is below the required level; cannot predict.'

        # Performance metrics for display (auto-computed once from val/test)
        metrics_cache = get_display_metrics()
        precision_display = metrics_cache['precision']
        f1_display = metrics_cache['f1']
        confidence_gap = float(np.round(abs(display_probs_percent[0] - display_probs_percent[1]), 1))
        metrics = {
            'precision': precision_display,
            'f1_score': f1_display,
            'confidence_gap': confidence_gap,
        }
    except Exception as e:
        return f"Error in model prediction: {str(e)}", 500

    # Save result to CSV (store top label and confidence regardless)
    try:
        file_exists = os.path.exists(CSV_HISTORY_PATH)
        with open(CSV_HISTORY_PATH, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists or os.stat(CSV_HISTORY_PATH).st_size == 0:
                writer.writerow(['filename', 'prediction', 'confidence'])
            writer.writerow([unique_name, top_label, confidence])
    except Exception:
        # Non-fatal: skip if history cannot be written
        pass

    return render_template(
        'result.html', 
        prediction=display_prediction,
        confidence=confidence_display,  # show reduced
        is_confident=is_confident,
        message=message,
        img_path=url_for('static', filename=f'uploads/{unique_name}'),
        labels=class_labels,
        probs=display_probs_percent.tolist(),  # reduced bars
        metrics=metrics,
        filename=original_filename,
    )

# Route: History
@app.route('/history')
def history():
    history_data = load_history()
    return render_template('history.html', history=history_data)

# Run Flask App
if __name__ == '__main__':
    app.run(debug=True)