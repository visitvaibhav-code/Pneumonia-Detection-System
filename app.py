
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("pneumonia_model.keras")

# GUI title
st.title("Pneumonia Detection System")
st.write("Upload a chest X-ray image")

# Upload image
uploaded_file = st.file_uploader(
    "Upload Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded X-ray Image")

    # Preprocessing
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    # Prediction
    if st.button("Predict"):

        prediction = model.predict(image_array)

        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        if predicted_class == 0:
            st.success("Prediction: NORMAL")
        else:
            st.error("Prediction: PNEUMONIA")

        st.write("Confidence:", round(confidence, 2), "%")
