from __future__ import annotations

import io
import sqlite3
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
import streamlit as st
from PIL import Image

from facenet_pytorch import MTCNN
from emotiefflib.facial_analysis import EmotiEffLibRecognizer, get_model_list


def setup_db(db_file: str = "emotion_app.db") -> sqlite3.Connection:
    conn = sqlite3.connect(db_file, check_same_thread=False)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            image BLOB NOT NULL,
            emotion TEXT NOT NULL,
            confidence REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def record_result(
    conn: sqlite3.Connection,
    name: str,
    image_bytes: bytes,
    emotion: str,
    confidence: float,
    timestamp: Optional[str] = None,
) -> None:
    if not timestamp:
        timestamp = datetime.utcnow().isoformat()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO usage (name, timestamp, image, emotion, confidence) VALUES (?, ?, ?, ?, ?)",
        (name, timestamp, image_bytes, emotion, confidence),
    )
    conn.commit()


def extract_face(frame: np.ndarray, device: str) -> Optional[np.ndarray]:
    detector = MTCNN(keep_all=False, post_process=False, min_face_size=40, device=device)
    boxes, probs = detector.detect(frame, landmarks=False)
    if boxes is None or probs is None:
        return None
    best_idx = np.argmax(probs)
    x1, y1, x2, y2 = boxes[best_idx].astype(int)
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return frame[y1:y2, x1:x2, :]


def predict_emotion(recognizer, face_img: np.ndarray) -> Tuple[str, float]:
    feats = recognizer.extract_features(face_img)
    labels, scores = recognizer.classify_emotions(feats, logits=False)
    label = labels[0]
    idx_map = {v: k for k, v in recognizer.idx_to_emotion_class.items()}
    confidence = float(scores[0][idx_map[label]])
    return label, confidence


def show_history(conn: sqlite3.Connection) -> None:
    with st.expander("Usage History", expanded=False):
        rows = conn.execute(
            "SELECT name, timestamp, emotion, confidence FROM usage ORDER BY id DESC LIMIT 50"
        ).fetchall()
        if rows:
            st.markdown("### Latest Entries")
            for name, ts, emo, conf in rows:
                st.markdown(f"**{ts}** – {name}: *{emo}* ({conf:.2f})")
        else:
            st.info("No previous records found.")


def main() -> None:
    st.set_page_config(
        page_title="Emotion Detector",
        page_icon="🖼️",
        layout="centered",
    )

    # Custom CSS for wine background and white text
    st.markdown(
        """
        <style>
        .stApp, .block-container, body {
            background-color: #722F37 !important;
            color: #FFFFFF !important;
        }
        h1, h2, h3, h4, h5, h6 { color: #FFFFFF !important; text-align: center; }
        .stButton>button, .stTextInput>div>div>input, .stFileUploader, .stSelectbox, .stCheckbox>div, .stRadio>div {
            background-color: #8B3A3A !important;
            color: #FFFFFF !important;
        }
        .stImage>div>img { filter: brightness(1.05); border-radius: 8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Emotion Detector")
    st.markdown("Predict emotions in real-time from an image or live webcam capture.", unsafe_allow_html=True)

    db_conn = setup_db()
    user_name = st.text_input("Enter your name:", max_chars=50)
    device = "cuda" if st.checkbox("Use GPU if available") else "cpu"

    model_choice = st.selectbox("Choose a model:", get_model_list())
    recognizer = EmotiEffLibRecognizer(engine="torch", model_name=model_choice, device=device)

    # Image selection options
    st.markdown("### Input Image")
    option = st.radio("Select input method:", ("Upload Image", "Capture from Webcam"))

    face_img: Optional[np.ndarray] = None
    raw_bytes: Optional[bytes] = None

    if option == "Upload Image":
        uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            raw_bytes = uploaded_file.getvalue()
            st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            face_img = np.array(pil_img)

    else:  # Webcam capture
        webcam_file = st.camera_input("Capture from your webcam")
        if webcam_file:
            raw_bytes = webcam_file.getvalue()
            st.image(webcam_file, caption="Captured Image", use_column_width=True)
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            face_img = np.array(pil_img)

    if face_img is not None and raw_bytes and user_name:
        detected_face = extract_face(face_img, device)
        if detected_face is None:
            st.warning("No face detected.")
        else:
            emotion, confidence = predict_emotion(recognizer, detected_face)
            st.success(f"Predicted Emotion: {emotion} (Confidence: {confidence:.2f})")
            if st.button("Save Result"):
                record_result(db_conn, user_name, raw_bytes, emotion, confidence)
                st.info("Result saved successfully!")

    show_history(db_conn)


if __name__ == "__main__":
    main()