import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import json

# Load model
model = load_model("car_classifier_model.h5")

# Load classes
with open("class_names.json") as f:
    classes = json.load(f)

st.set_page_config(page_title="Vehicle AI", layout="wide")

# ----------- CSS (🔥 PREMIUM UI) -----------
st.markdown("""
<style>

/* Background (back to attractive gradient) */
body {
    background: linear-gradient(135deg, #1d2671, #c33764);
}

/* Title */
.title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
    color: #4cc9f0;
}
.subtitle {
    text-align: center;
    color: #eee;
    margin-bottom: 25px;
}

/* Cards (NEW STYLE) */
.card {
    background: linear-gradient(145deg, #2a2a72, #009ffd);
    padding: 20px;
    border-radius: 20px;
    text-align: center;
    color: white;
    transition: 0.3s;
}
.card:hover {
    transform: translateY(-5px);
}

/* Upload box (custom) */
.upload-box {
    border: 2px dashed #4cc9f0;
    border-radius: 20px;
    padding: 25px;
    text-align: center;
    background: rgba(255,255,255,0.05);
}

/* Image size control */
img {
    max-height: 300px;
    border-radius: 15px;
}

/* Prediction title */
.pred-title {
    font-size: 26px;
    font-weight: bold;
    color: #00f5d4;
}

/* Remove padding */
.block-container {
    padding-top: 2rem;
}

/* Progress bar color */
.stProgress > div > div > div {
    background-color: #00f5d4;
}

</style>
""", unsafe_allow_html=True)

# ----------- HEADER -----------
st.markdown("<div class='title'>🚗 Vehicle Classifier AI</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload an image and let AI predict instantly</div>", unsafe_allow_html=True)

# ----------- CARDS -----------
# ----------- CUSTOM STYLED EXPANDER -----------

st.markdown("""
<style>

/* Expander Header */
div[data-testid="stExpander"] > details {
    background: linear-gradient(145deg, #2a2a72, #009ffd);
    border-radius: 15px;
    padding: 10px;
    color: white;
    font-weight: bold;
}

/* Expander Content */
div[data-testid="stExpander"] > details > div {
    background: rgba(255,255,255,0.05);
    padding: 15px;
    border-radius: 12px;
    margin-top: 10px;
    color: #fff;
}

/* Remove default border */
div[data-testid="stExpander"] {
    border: none;
}

</style>
""", unsafe_allow_html=True)


with st.expander("📊 Model Details"):
    st.markdown("""
    <div style='font-size:16px; line-height:1.8;'>
        🎯 <b>Accuracy:</b> 92% <br>
        📦 <b>Dataset:</b> 5000+ images <br>
        🧠 <b>Architecture:</b> CNN (3 layers)
    </div>
    """, unsafe_allow_html=True)

# ----------- MAIN LAYOUT -----------
left, right = st.columns([1, 1])

# ----------- UPLOAD SECTION -----------
with left:
    st.markdown("### 📤 Upload Vehicle Image")

    uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file)

        # Smaller controlled image
        st.image(image, width=300)

# ----------- PREDICTION SECTION -----------
with right:
    st.markdown("### 🤖 AI Prediction")

    if uploaded_file:
        img = image.resize((150, 150))
        img = np.array(img) / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img)[0]
        index = np.argmax(prediction)
        confidence = prediction[index]

        # Main result
        st.markdown(f"<div class='pred-title'>{classes[index]}</div>", unsafe_allow_html=True)
        st.progress(float(confidence))
        st.write(f"Confidence: **{confidence*100:.2f}%**")

        st.markdown("### 🔍 Top Predictions")

        # Stylish top predictions
        top_indices = prediction.argsort()[-3:][::-1]

        for i in top_indices:
            colA, colB = st.columns([3,1])
            with colA:
                st.write(classes[i])
            with colB:
                st.write(f"{prediction[i]*100:.1f}%")
            st.progress(float(prediction[i]))

    else:
        st.info("Upload an image to start prediction")