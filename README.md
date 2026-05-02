# Autism Behavior Detection and Treatment Recommendation

This project preprocesses an autism images dataset, trains a TensorFlow/Keras CNN-LSTM hybrid model to classify autism-related behaviors, and provides a Streamlit GUI for prediction and treatment recommendations.

## Dataset
- Located in the `autism images/` folder.
- Contains train/valid/test splits with images and `_annotations.csv` files.
- Behaviors include: Avoid_Eye_Contact, SIB_Bitting, Weird_Expression, Hand_Flapping, Head_Banging, Finger_Flicking, Finger_Bitting, and similar classes.

## Steps to Run

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Preprocess the data**:
   ```bash
   python preprocess_autism_images.py --format both --validate-images
   ```
   This generates `autism_images_processed/` with normalized CSVs and YOLO label files.

3. **Train the model**:
   ```bash
   python model.py
   ```
   This trains the TensorFlow model and saves `autism_model.h5` and `class_to_idx.json`.

4. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```
   Open the URL shown in the terminal, upload an image, and get a behavior prediction plus treatment recommendation.

## Project Structure
- `preprocess_autism_images.py`: Data preprocessing script.
- `model.py`: TensorFlow/Keras training script.
- `app.py`: Streamlit GUI.
- `requirements.txt`: Dependencies.
- `autism images/`: Original dataset.
- `autism_images_processed/`: Preprocessed data output.

## Notes
- The training script uses a ResNet50 backbone with an LSTM classification head.
- The app loads `autism_model.h5` and predicts behaviors from uploaded images.
- CUDA/GPU support is automatic if TensorFlow detects a GPU.
- Treatment recommendations are illustrative and not medical advice.
