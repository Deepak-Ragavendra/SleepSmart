import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
from PIL import Image
import numpy as np
import cv2
import joblib
from src.posture_detector import PoseDetector
from src.utils import extract_keypoints
from src.recommender import recommend_posture, food_recommendation

# Load model and pose detector
model = joblib.load("models/posture_model.pkl")
detector = PoseDetector()
LABEL_MAP_REV = {0: "Back", 1: "Side", 2: "Stomach"}

st.title("🛏 SleepSmart: Sleep Posture Detector")
st.write("Upload a sleep posture image to receive posture and health recommendations.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Display image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Convert to OpenCV format
    image_np = np.array(image)
    if image_np.shape[2] == 4:  # Remove alpha if present
        image_np = image_np[:, :, :3]
    frame = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    # Detect pose
    landmarks = detector.detect_pose(frame)
    frame = detector.draw_landmarks(frame, landmarks)

    # Predict
    keypoints = extract_keypoints(landmarks)
    pred = model.predict([keypoints])[0]
    posture = LABEL_MAP_REV[pred]

    st.success(f"🧍 Detected Posture: **{posture}**")
    st.markdown(f"### 🩺 Health Tip: {recommend_posture(posture)}")

    st.markdown("### 🍽 Food Tips for Better Sleep:")
    for tip in food_recommendation():
        st.markdown(f"- {tip}")
