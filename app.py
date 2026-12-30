import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image, ImageOps

# Page configuration
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

st.title("Handwritten Digit Recognition")
st.write("Upload an image of a handwritten digit (0–9).")

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model/handwritten_digit_cnn.keras"
    )

try:
    model = load_model()
except Exception as e:
    st.error("Unable to load the trained model.")
    st.stop()

# Image preprocessing
def preprocess_image(image):

    image = ImageOps.grayscale(image)

    # Convert to white digit on black background
    image_array = np.array(image)

    if image_array.mean() > 127:
        image = ImageOps.invert(image)

    image_array = np.array(image)

    # Find digit boundaries
    mask = image_array > 30

    if not mask.any():
        raise ValueError("No handwritten digit detected.")

    rows, cols = np.where(mask)

    cropped = image.crop((
        cols.min(),
        rows.min(),
        cols.max() + 1,
        rows.max() + 1
    ))

    # Resize while maintaining aspect ratio
    cropped.thumbnail((20, 20))

    # Place digit in a 28x28 image
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - cropped.width) // 2
    y = (28 - cropped.height) // 2

    canvas.paste(cropped, (x, y))

    # Normalize pixel values
    image_array = np.array(canvas).astype("float32") / 255.0

    # Add batch and channel dimensions
    image_array = image_array.reshape(1, 28, 28, 1)

    return image_array


# Upload image
uploaded_file = st.file_uploader(
    "Choose a handwritten digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)

        st.image(image, caption="Uploaded Image")

        processed_image = preprocess_image(image)

        if st.button("Predict Digit"):

            prediction = model.predict(
                processed_image,
                verbose=0
            )

            predicted_digit = np.argmax(prediction)

            confidence = np.max(prediction) * 100

            st.success(
                f"Predicted Digit: {predicted_digit}"
            )

            st.write(
                f"Confidence: {confidence:.2f}%"
            )

    except (ValueError, OSError) as e:
        st.error(f"Invalid image: {e}")
