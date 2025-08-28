import streamlit as st
import numpy as np
import warnings
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet import preprocess_input
from PIL import Image

# Hide warnings
warnings.filterwarnings("ignore")

# Load model
model = load_model("sign_digit_model.keras")

st.title("🤟 Sign Language Digits Classifier")
st.write("Upload a hand image showing a digit (0-9) and the model will predict the number.")

# Upload image
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show uploaded image
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    img = img.resize((224, 224))  # Resize to model input
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Shape: (1,224,224,3)
    img_array = preprocess_input(img_array)

    # Prediction
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)[0]

    st.success(f"🔢 Predicted digit: **{predicted_class}**")
