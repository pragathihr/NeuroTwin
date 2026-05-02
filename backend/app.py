from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Load the model using paths relative to this file
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.path.join(BASE_DIR, 'autism_model.h5')
CLASS_MAPPING_PATH = os.path.join(BASE_DIR, 'class_to_idx.json')

model = None
class_to_idx = None
idx_to_class = None

def load_model():
    global model, class_to_idx, idx_to_class
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_MAPPING_PATH, 'r') as f:
            class_to_idx = json.load(f)
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']

    try:
        # Load and preprocess image
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        image = image.resize((224, 224))
        image_array = np.array(image).astype('float32')
        image_array = tf.keras.applications.resnet50.preprocess_input(image_array)
        image_array = np.expand_dims(image_array, axis=0)

        # Make prediction
        predictions = model.predict(image_array, verbose=0)
        predicted_idx = np.argmax(predictions[0])
        predicted_class = idx_to_class[predicted_idx]
        confidence = float(predictions[0][predicted_idx])

        # Get all probabilities
        all_probabilities = {}
        for idx, prob in enumerate(predictions[0]):
            class_name = idx_to_class[idx]
            all_probabilities[class_name] = float(prob)

        result = {
            'behavior': predicted_class,
            'confidence': confidence,
            'allProbabilities': all_probabilities
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/treatment/<behavior>', methods=['GET'])
def get_treatment(behavior):
    """Get treatment recommendations for a behavior"""
    treatments = {
        'Aggressive_Behavior': {
            'urgency': 'CRITICAL',
            'actions': ['Immediate behavioral intervention', 'Environmental modification'],
            'duration': '15-30 minutes',
            'specialist': 'Behavioral Specialist'
        },
        'Avoid_Eye_Contact': {
            'urgency': 'MEDIUM',
            'actions': ['Do not force eye contact', 'Social skills training'],
            'duration': '15-30 minutes',
            'specialist': 'Speech-Language Pathologist'
        },
        'Hand_Flapping': {
            'urgency': 'LOW',
            'actions': ['Provide alternative stimming tools', 'Occupational therapy'],
            'duration': '5-10 minutes',
            'specialist': 'Occupational Therapist'
        },
        'Finger_Flicking': {
            'urgency': 'LOW',
            'actions': ['Identify triggers', 'Provide fidget toys'],
            'duration': '5-10 minutes',
            'specialist': 'Occupational Therapist'
        },
        'Hand_Clapping': {
            'urgency': 'LOW',
            'actions': ['Monitor frequency', 'Provide sensory activities'],
            'duration': '5-10 minutes',
            'specialist': 'Occupational Therapist'
        },
        'Toe_Walking': {
            'urgency': 'MEDIUM',
            'actions': ['Physical therapy assessment', 'Orthotics evaluation'],
            'duration': '20-30 minutes',
            'specialist': 'Physical Therapist'
        },
        'Jumping': {
            'urgency': 'MEDIUM',
            'actions': ['Energy redirection activities', 'Structured exercise'],
            'duration': '15-20 minutes',
            'specialist': 'Physical Therapist'
        }
    }

    treatment = treatments.get(behavior, {
        'urgency': 'MEDIUM',
        'actions': ['Consult specialist', 'Monitor behavior patterns'],
        'duration': '15-30 minutes',
        'specialist': 'Behavioral Specialist'
    })

    return jsonify(treatment)

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)