import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="PCB Defect Detector", page_icon="🔧", layout="wide")

MODEL_PATH = Path("model/pcb_model.keras")
CLASSES_PATH = Path("model/class_names.json")
METRICS_PATH = Path("model/metrics.json")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

st.title("🔧 AI-Based PCB Defect Detection")
st.caption("Binary PCB image classification using MobileNetV2 transfer learning")

if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
    st.warning("The trained model is not available yet. First add your PCB images to the dataset folders and run `python train.py`.")
    st.code("dataset/\\n  Defective/\\n  Non_Defective/\\n\\npython train.py\\nstreamlit run app.py", language="text")
    st.stop()

with open(CLASSES_PATH) as f:
    class_names = json.load(f)

model = load_model()

left, right = st.columns([1, 1])
with left:
    st.subheader("1. Upload a PCB image")
    uploaded = st.file_uploader("Choose a JPG, JPEG or PNG image", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded PCB image", use_container_width=True)

with right:
    st.subheader("2. Prediction")
    if uploaded:
        resized = image.resize((224, 224))
        array = np.asarray(resized, dtype=np.float32)
        array = np.expand_dims(array, axis=0)
        probability_class_1 = float(model.predict(array, verbose=0)[0][0])
        predicted_index = 1 if probability_class_1 >= 0.5 else 0
        confidence = probability_class_1 if predicted_index == 1 else 1 - probability_class_1
        predicted_label = class_names[predicted_index]

        st.metric("Predicted class", predicted_label.replace("_", " "))
        st.metric("Model confidence", f"{confidence * 100:.1f}%")
        st.progress(confidence)
        st.caption(
            "Confidence is the model's output score, not a guarantee that the PCB is safe or defect-free."
        )
    else:
        st.info("Upload an image to see the model's prediction.")

st.divider()
st.subheader("Model information")
st.write("Architecture: MobileNetV2 (ImageNet pretrained feature extractor) + Global Average Pooling + Dropout + Sigmoid output.")
st.write("Task: binary image classification. This prototype classifies the whole image; it does not draw a box around a defect.")

if METRICS_PATH.exists():
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    st.subheader("Validation results")
    st.metric("Validation accuracy", f"{metrics['validation_accuracy'] * 100:.1f}%")
    st.caption(f"Epochs completed: {metrics.get('epochs_completed', '—')}")
    st.write("Confusion matrix (rows = actual class, columns = predicted class; class order shown below):")
    st.write(class_names)
    st.dataframe(metrics["confusion_matrix"], use_container_width=True)
    st.caption("These results come from the held-out validation split used during training, not an independent factory test set.")

st.divider()
st.caption("Educational prototype only. Real manufacturing inspection requires representative, independently labelled data and validation under production conditions.")
