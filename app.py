import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from tensorflow.keras.applications.resnet import preprocess_input

IMAGE_SIZE = (224, 224)
MODEL_PATH = Path('autism_model.h5')
CLASS_MAP_PATH = Path('class_to_idx.json')

TREATMENTS = {
    'Aggressive_Behavior': 'Behavioral therapy and anger management techniques.',
    'Avoid_Eye_Contact': 'Behavioral therapy focusing on social skills and eye contact exercises.',
    'Covering_Ears': 'Sensory integration therapy to address auditory sensitivities.',
    'Finger_Bitting': 'Behavioral modification and protective aids.',
    'Finger_Flicking': 'Sensory therapy and habit reversal training.',
    'Hand_Clapping': 'Applied Behavior Analysis (ABA) to reduce stimming behaviors.',
    'Hand_Flapping': 'Applied Behavior Analysis (ABA) to reduce stimming behaviors.',
    'Head_Banging': 'Medical evaluation for underlying causes; protective measures and behavioral interventions.',
    'Holding_Item': 'Occupational therapy to develop appropriate object manipulation skills.',
    'Jumping': 'Physical therapy and sensory integration to manage hyperactivity.',
    'SIB_Bitting': 'Occupational therapy and sensory integration to address self-injurious behaviors.',
    'Shaking_Legs': 'Sensory therapy and relaxation techniques.',
    'Toe_Walking': 'Physical therapy to improve gait and muscle strength.',
    'Tpot_Stimming': 'Sensory integration therapy and environmental modifications.',
    'Twirling': 'Sensory therapy and structured play activities.',
    'Weird_Expression': 'Speech therapy and facial expression training.',
}

@st.cache_resource
def load_model_and_mapping():
    model = tf.keras.models.load_model(str(MODEL_PATH))
    with CLASS_MAP_PATH.open('r', encoding='utf-8') as f:
        class_to_idx = json.load(f)
    idx_to_class = {int(value): key for key, value in class_to_idx.items()}
    return model, idx_to_class


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image).astype('float32')
    image_array = preprocess_input(image_array)
    return np.expand_dims(image_array, axis=0)


def predict_behavior(image: Image.Image, model, idx_to_class):
    input_array = preprocess_image(image)
    predictions = model.predict(input_array, verbose=0)
    predicted_index = int(np.argmax(predictions, axis=1)[0])
    return idx_to_class[predicted_index]


@st.cache_data
def compute_model_metrics(_model, val_csv_path, img_dir, class_to_idx):
    df = pd.read_csv(val_csv_path)
    df = df.drop_duplicates(subset=['filename'])
    paths = [os.path.join(img_dir, filename) for filename in df['filename']]
    labels = [class_to_idx[label] for label in df['class']]

    predictions = []
    for path in paths:
        image = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, IMAGE_SIZE)
        image = preprocess_input(image)
        image = np.expand_dims(image, axis=0)
        pred = _model.predict(image, verbose=0)
        predicted_index = int(np.argmax(pred, axis=1)[0])
        predictions.append(predicted_index)

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average='weighted', zero_division=0)
    recall = recall_score(labels, predictions, average='weighted', zero_division=0)
    f1 = f1_score(labels, predictions, average='weighted', zero_division=0)
    cm = confusion_matrix(labels, predictions)

    return accuracy, precision, recall, f1, cm, class_to_idx


def main():
    st.set_page_config(
        page_title='Autism Behavior Dashboard',
        layout='wide',
        page_icon='🧠',
    )

    st.sidebar.title('Autism Dashboard')
    st.sidebar.markdown(
        'Upload a behavior image and get a prediction with a treatment recommendation.'
    )
    st.sidebar.markdown('---')
    st.sidebar.header('How to use')
    st.sidebar.markdown('1. Upload an image of a child behavior.')
    st.sidebar.markdown('2. Click **Predict Behavior**.')
    st.sidebar.markdown('3. Review the detected behavior and recommendation.')
    st.sidebar.markdown('---')

    if not MODEL_PATH.exists() or not CLASS_MAP_PATH.exists():
        st.error('Model not found. Train the model first by running `python model.py`.')
        return

    model, idx_to_class = load_model_and_mapping()
    total_classes = len(idx_to_class)

    st.title('Autism Behavior Detection Dashboard')
    st.write(
        'Use the dashboard to classify uploaded images into autism-related behaviors and receive a suggested treatment path.'
    )

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric('Model loaded', 'Yes')
    metric_col2.metric('Behavior classes', total_classes)
    metric_col3.metric('Model file', MODEL_PATH.name)

    left_col, right_col = st.columns([1, 1])

    with left_col:
        uploaded_file = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png'])
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption='Uploaded Image', width=420)

            if st.button('Predict Behavior'):
                behavior = predict_behavior(image, model, idx_to_class)
                treatment = TREATMENTS.get(
                    behavior,
                    'Consult a healthcare professional for personalized advice.',
                )
                st.session_state['behavior'] = behavior
                st.session_state['treatment'] = treatment
                st.session_state['image_uploaded'] = True

    with right_col:
        st.subheader('Prediction Result')
        if st.session_state.get('image_uploaded'):
            st.success(f'**Detected Behavior:** {st.session_state["behavior"]}')
            st.info('**Recommended Treatment**')
            st.write(st.session_state['treatment'])
            st.markdown('---')
            st.subheader('About this prediction')
            st.write(
                'Recommendations are illustrative and should be verified by a qualified healthcare professional before taking action.'
            )
        else:
            st.warning('Upload an image and click Predict Behavior to display results here.')

    st.markdown('---')
    st.subheader('Supported behavior classes')
    st.write(', '.join(sorted(idx_to_class.values())))

    st.markdown('---')
    st.subheader('Model Performance Metrics')

    val_csv_path = 'autism_images_processed/valid_annotations_normalized.csv'
    val_img_dir = 'autism images/valid'

    if os.path.exists(val_csv_path) and os.path.exists(val_img_dir):
        accuracy, precision, recall, f1, cm, class_to_idx = compute_model_metrics(
            model, val_csv_path, val_img_dir, {v: k for k, v in idx_to_class.items()}
        )

        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        metric_col1.metric('Accuracy', f'{accuracy:.2%}')
        metric_col2.metric('Precision', f'{precision:.2%}')
        metric_col3.metric('Recall', f'{recall:.2%}')
        metric_col4.metric('F1-Score', f'{f1:.2%}')

        st.subheader('Confusion Matrix')
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=sorted(class_to_idx.keys()), yticklabels=sorted(class_to_idx.keys()), ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Confusion Matrix')
        st.pyplot(fig)
    else:
        st.warning('Validation data not found. Metrics cannot be computed.')


if __name__ == '__main__':
    main()