from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

APP_FOLDER = Path(__file__).parent
MODEL_PATH = APP_FOLDER / "custom_cnn_tuned.keras"
CLASSES_PATH = APP_FOLDER / "class_names.json"
IMAGE_SIZE = (224, 224)

st.set_page_config(page_title="MRI Image Classifier", page_icon="🧠")

DISCLAIMER = (
    "**Not for medical diagnosis.** This educational tool can make mistakes. "
    "Do not use its predictions to make healthcare decisions. Consult a "
    "qualified healthcare professional."
)

st.title("MRI Image Classifier")
st.warning(DISCLAIMER)

page = st.sidebar.radio("Navigate", ["Home", "Predict", "About"])


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def load_class_names():
    with open(CLASSES_PATH, "r") as file:
        return json.load(file)


if page == "Home":
    st.header("Project overview")
    st.write(
        "This project demonstrates a custom CNN trained to classify MRI images "
        "into the categories represented in its training dataset."
    )
    st.write(
        "Upload an image on the Predict page to see the model's predicted "
        "category, confidence score, and probability scores for each class."
    )
    st.info("Model output is not a diagnosis or a substitute for clinical review.")

elif page == "Predict":
    st.header("Predict an image")
    uploaded_file = st.file_uploader(
        "Upload an MRI image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded image", width=350)

            image = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
            image_array = np.asarray(image, dtype=np.float32) / 255.0
            image_batch = np.expand_dims(image_array, axis=0)

            model = load_model()
            class_names = load_class_names()
            probabilities = model.predict(image_batch, verbose=0)[0]

            if len(probabilities) != len(class_names):
                st.error("Model output does not match the class names.")
            else:
                predicted_index = int(np.argmax(probabilities))
                st.subheader(f"Predicted category: {class_names[predicted_index]}")
                st.metric(
                    "Model confidence score",
                    f"{probabilities[predicted_index] * 100:.2f}%"
                )

                st.write("Probability distribution across classes")
                probability_table = pd.DataFrame({
                    "Class": class_names,
                    "Probability (%)": probabilities * 100
                }).set_index("Class")
                st.bar_chart(probability_table)

                st.caption(
                    "Scores are model outputs and are not a guarantee of "
                    "correctness or a medical diagnosis."
                )

        except UnidentifiedImageError:
            st.error("The uploaded file could not be read as an image.")
        except FileNotFoundError:
            st.error(
                "Model files not found. Put custom_cnn_tuned.keras and "
                "class_names.json beside app.py."
            )
        except Exception as error:
            st.error(f"Could not make a prediction: {error}")

elif page == "About":
    st.header("Dataset and model details")
    st.write("**Model:** Custom convolutional neural network (CNN).")
    st.write("**Input:** RGB image resized to 224 × 224 pixels.")
    st.write("**Normalization:** Pixel values scaled from 0–255 to 0–1.")
    st.write(
        "**Dataset categories:** glioma, meningioma, notumor, and pituitary."
    )
    st.write(
        "**Dataset counts reported during training:** 1,400 training images "
        "and 400 testing images per category, before splitting the training "
        "images into training and validation sets."
    )
    st.write(
        "**Limitations:** Predictions may be incorrect, especially for images "
        "that differ from the training data. The displayed score is not "
        "necessarily calibrated confidence."
    )
    st.warning(DISCLAIMER)