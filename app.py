import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import time
import json
import pandas as pd
from datetime import datetime
import base64

# Load your background image and encode it as base64 for embedding
def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

bg_image_path = "bg_image.png"
bg_base64 = get_base64_of_bin_file(bg_image_path)

# --- Softer Neon Glow + Background Image CSS ---
st.markdown(f"""
<style>
/* Background Image with subtle overlay */
body, .block-container {{
    background:
        linear-gradient(rgba(0, 0, 0, 0.55), rgba(0, 0, 0, 0.55)),
        url("data:image/png;base64,{bg_base64}") no-repeat center center fixed;
    background-size: cover;
    color: #00cc99;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}}

/* Headers with gentle neon glow */
h1, h2, h3 {{
    color: #00cc99;
    text-shadow:
        0 0 4px #00cc99,
        0 0 8px #00cc99,
        0 0 12px #00cc99;
}}

/* Softer neon buttons */
div.stButton > button {{
    background-color: #00cc99;
    color: #000;
    font-weight: 600;
    border-radius: 14px;
    padding: 0.7rem 1.8rem;
    font-size: 1.1rem;
    box-shadow:
        0 0 6px #00cc99,
        0 0 12px #00cc99;
    transition: background-color 0.3s ease, box-shadow 0.3s ease;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}}

div.stButton > button:hover {{
    background-color: #009973;
    box-shadow:
        0 0 10px #009973,
        0 0 20px #009973;
    color: white;
}}

/* Prediction cards with subtle neon background */
.prediction-card {{
    background: rgba(0, 204, 153, 0.12);
    border-radius: 20px;
    padding: 1.3rem 2rem;
    margin-bottom: 1.8rem;
    box-shadow:
        0 0 12px #00cc99,
        inset 0 0 12px #00cc99;
    font-weight: 600;
    font-size: 1.3rem;
}}

/* Progress bars with subtle gradient and glow */
.stProgress > div > div > div > div {{
    background: linear-gradient(90deg, #00cc99, #009973);
    box-shadow:
        0 0 10px #00cc99,
        0 0 18px #009973;
    border-radius: 10px !important;
}}

/* Webcam image styling */
[data-testid="stImage"] img {{
    border-radius: 20px;
    box-shadow:
        0 0 18px #00cc99;
    max-width: 100%;
    display: block;
    margin-left: auto;
    margin-right: auto;
}}

/* Dataframe styling */
.stDataFrame > div {{
    border-radius: 18px;
    box-shadow: 0 0 18px #00cc99;
    background-color: rgba(0, 40, 34, 0.8) !important;
    color: #00cc99 !important;
}}

/* Sidebar with subtle glassmorphism */
[data-testid="stSidebar"] {{
    background: rgba(0, 31, 28, 0.75);
    backdrop-filter: blur(8px);
    color: #00cc99;
    font-weight: 600;
    padding: 1.3rem 1.8rem;
    border-radius: 0 20px 20px 0;
    box-shadow: 3px 0 12px rgba(0, 204, 153, 0.3);
}}

/* Sidebar titles and radio buttons */
.stRadio > div > label {{
    color: #00cc99 !important;
    font-weight: 500;
    font-size: 1rem;
    padding-left: 0.4rem;
}}

.stRadio > div > label:hover {{
    color: #009973 !important;
}}

/* Scrollbar for history table */
[data-testid="stDataFrame"] {{
    max-height: 300px;
    overflow-y: auto;
}}

/* Footer with soft neon glow */
.footer {{
    text-align: center;
    margin-top: 3rem;
    color: #00cc9980;
    font-size: 0.85rem;
    user-select: none;
    text-shadow:
        0 0 3px #00cc99;
}}

/* Remove Streamlit's default padding for tighter layout */
.css-1d391kg {{
    padding-top: 1rem;
}}

/* Scrollbar styling */
[data-testid="stDataFrame"]::-webkit-scrollbar {{
    width: 8px;
}}

[data-testid="stDataFrame"]::-webkit-scrollbar-thumb {{
    background-color: #00cc99;
    border-radius: 8px;
}}
</style>
""", unsafe_allow_html=True)

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="mobilenetv2_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
IMG_SIZE = input_details[0]['shape'][1]

# Load class labels
with open("class_labels.json", "r") as f:
    raw_labels = json.load(f)
classes = [label[0].upper() for label in raw_labels]

if "history" not in st.session_state:
    st.session_state.history = []

def preprocess_image(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img).astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)

def preprocess_frame(frame):
    roi_resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    return np.expand_dims(roi_resized, axis=0)

# Sidebar UI
st.sidebar.title("⚙️ Settings")
mode = st.sidebar.radio("Select Mode:", ["Upload Image", "Live Webcam Prediction"])
if st.sidebar.button("Clear Prediction History"):
    st.session_state.history = []
    st.sidebar.success("Prediction history cleared!")

# Main header with neon glow
st.markdown("<h1 style='text-align:center; margin-bottom:1.2rem;'>Real-Time Sign Language Predictor</h1>", unsafe_allow_html=True)

if mode == "Upload Image":
    st.markdown("<h2>Upload a Hand Sign Image</h2>", unsafe_allow_html=True)
    uploaded = st.file_uploader("", type=["jpg", "png", "jpeg"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        with st.spinner("Predicting..."):
            input_data = preprocess_image(image)
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            output_data = interpreter.get_tensor(output_details[0]['index'])

            pred_idx = int(np.argmax(output_data))
            predicted_label = classes[pred_idx]
            confidence = float(np.max(output_data))

        # Neon prediction card
        st.markdown(f"""
        <div class="prediction-card">
            <h3>✅ Prediction Result</h3>
            <p><strong>{predicted_label}</strong> with confidence <strong>{confidence:.2f}</strong></p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<h3>🔎 Top 3 Predictions</h3>", unsafe_allow_html=True)
        top_3 = np.argsort(output_data[0])[-3:][::-1]
        for i in top_3:
            score = output_data[0][i]
            st.progress(float(score))
            st.markdown(f"<b>{classes[i]}</b>: {score:.2f}", unsafe_allow_html=True)

        if confidence > 0.95:
            filename = f"snap_{predicted_label}_{int(time.time())}.png"
            image.save(filename)
            st.info(f"Snapshot saved as `{filename}`")

elif mode == "Live Webcam Prediction":
    st.markdown("<h2>Live Webcam Prediction</h2>", unsafe_allow_html=True)
    run = st.checkbox("Start Webcam", key="start_webcam_checkbox")
    FRAME_WINDOW = st.image([])

    cap = None
    if run:
        if cap is None:
            cap = cv2.VideoCapture(0)
            time.sleep(1)

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to capture frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            box_size = 224
            x1 = w // 2 - box_size // 2
            y1 = h // 2 - box_size // 2
            x2 = x1 + box_size
            y2 = y1 + box_size

            roi = frame[y1:y2, x1:x2]
            input_data = preprocess_frame(roi)

            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            output_data = interpreter.get_tensor(output_details[0]['index'])

            pred_idx = int(np.argmax(output_data))
            predicted_label = classes[pred_idx]
            confidence = float(np.max(output_data))

            # Softer glowing rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 204, 153), 3)
            label_text = f"{predicted_label} ({confidence:.2f})"
            cv2.putText(frame, label_text, (x1, y1 - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 204, 153), 3)

            # Log prediction every 1.5s
            current_time = time.time()
            if ("last_log_time" not in st.session_state) or (current_time - st.session_state.last_log_time > 1.5):
                st.session_state.history.append({
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Prediction": predicted_label,
                    "Confidence": round(confidence, 2)
                })
                st.session_state.last_log_time = current_time

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(frame_rgb)

            # Refresh run state
            run = st.session_state.get("start_webcam_checkbox", False)

            time.sleep(0.03)

        cap.release()
        cap = None

# Prediction History with neon glow
if st.session_state.history:
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<h2>📅 Prediction History</h2>", unsafe_allow_html=True)
    hist_df = pd.DataFrame(st.session_state.history).iloc[::-1]
    styled_df = hist_df.style.set_table_styles([
        {'selector': 'thead', 'props': [('background-color', '#00cc99'), ('color', '#000')]},
        {'selector': 'tbody tr:hover', 'props': [('background-color', '#00cc9933')]}
    ])
    st.dataframe(styled_df, height=300)

# Footer with subtle glow
st.markdown("""
<div class="footer">
Made with ❤️ by Tanoj — Powered by TensorFlow Lite & Streamlit
</div>
""", unsafe_allow_html=True)
