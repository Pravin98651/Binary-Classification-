import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import io
import traceback

st.set_page_config(page_title="Bikes vs Cars Classifier", layout="centered")

st.title("🚲 vs 🚗 Image Classifier")
st.markdown("Upload an image and the app will predict whether it's a **Bike** or a **Car**.")

MODEL_PATH = "bikes_vs_cars_efficientnet.keras"
THRESHOLD = 0.5

# Versions (useful for debugging)
st.text(f"TensorFlow version: {tf.__version__}")
try:
    st.text(f"Keras version: {tf.keras.__version__}")
except AttributeError:
    pass

@st.cache_resource(show_spinner=False)
def load_trained_model(path):
    try:
        model = load_model(path)
        return model
    except Exception as e:
        msg = str(e)
        if "Unrecognized keyword arguments" in msg and "batch_shape" in msg:
            st.error(
                "Model load failed due to Keras/TensorFlow version mismatch. "
                "Either pin the same TF version used during training or switch to weights+architecture reconstruction."
            )
        else:
            st.error(f"Failed to load model: {msg}")
        st.text("Traceback:")
        st.text(traceback.format_exc())
        return None

model = load_trained_model(MODEL_PATH)
if model is None:
    st.stop()

# Display and sanity-check input shape
st.text(f"Loaded model input shape: {model.input_shape}")
if len(model.input_shape) != 4 or model.input_shape[-1] != 3:
    st.warning(
        f"Model input channels expected ({model.input_shape[-1] if len(model.input_shape)>=4 else 'unknown'}) "
        "is not 3. Prediction may fail or behave unexpectedly."
    )

def preprocess_image(img: Image.Image):
    # Get model's expected spatial size and channels
    try:
        _, expected_h, expected_w, expected_c = model.input_shape  # e.g., (None, 225, 225, 3)
    except Exception:
        expected_h, expected_w, expected_c = 224, 224, 3  # fallback

    # EfficientNet pretrained backbones expect 3-channel RGB; convert regardless to be safe. :contentReference[oaicite:3]{index=3}
    img_rgb = img.convert("RGB")  # ensures 3 channels even if input was grayscale. :contentReference[oaicite:4]{index=4}

    # Resize to model's expected spatial dimensions
    img_resized = img_rgb.resize((expected_h, expected_w))

    # To numpy array and normalize
    arr = np.array(img_resized).astype("float32") / 255.0  # shape: (H, W, 3)

    # Defensive: guarantee 3 channels
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)  # rare, but just in case. :contentReference[oaicite:5]{index=5}
    elif arr.shape[-1] == 1:
        arr = np.concatenate([arr] * 3, axis=-1)  # tile single channel to RGB. :contentReference[oaicite:6]{index=6}
    elif arr.shape[-1] != 3:
        arr = arr[..., :3]

    # Add batch dimension so shape becomes (1, H, W, 3) — required for single-image inference. :contentReference[oaicite:7]{index=7}
    arr = np.expand_dims(arr, axis=0)
    return arr
inp = preprocess_image(img)
st.text(f"Input to model tensor shape: {inp.shape}")  # should print (1, 225, 225, 3)


def predict(img: Image.Image):
    inp = preprocess_image(img)
    st.text(f"Preprocessed shape: {inp.shape}")
    try:
        pred = model.predict(inp, verbose=0)[0][0]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        raise
    label = "Car" if pred > THRESHOLD else "Bike"
    confidence = pred if pred > THRESHOLD else 1 - pred
    return label, float(confidence), pred

st.subheader("🖼️ Single Image Prediction")
uploaded_file = st.file_uploader("Upload an image of a bike or car", type=["jpg", "jpeg", "png"])
if uploaded_file:
    try:
        img = Image.open(io.BytesIO(uploaded_file.read()))
        label, confidence, raw = predict(img)
        st.image(img, caption="Input Image", use_column_width=True)
        st.markdown(f"**Prediction:** {label}")
        st.markdown(f"**Confidence:** {confidence:.4f}")
        st.markdown(f"**Raw score:** {raw:.4f}")
        st.progress(confidence)
    except Exception as e:
        st.error(f"Error processing image: {e}")
        st.text(traceback.format_exc())
