import streamlit as st
import cv2
import numpy as np
import time
import joblib
from fer import FER

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Emotion-Based Music Recommender",
    layout="centered"
)

st.title("🎧 Emotion-Based Music Recommender")
st.caption("Real-time emotion detection + ML-based music recommendation")

# ===============================
# LOAD MODELS (VERIFICATION SAFE)
# ===============================
@st.cache_resource
def load_models():
    emotion_detector = FER(mtcnn=True)
    music_model = joblib.load("music_knn.pkl")
    scaler = joblib.load("scaler.pkl")
    music_df = joblib.load("music_df.pkl")
    return emotion_detector, music_model, scaler, music_df

try:
    detector, music_model, scaler, music_df = load_models()
    st.success("✅ Models loaded successfully")
except Exception as e:
    st.error("❌ Model loading failed")
    st.stop()

# ===============================
# EMOTION → AUDIO FEATURE MAPPING
# ===============================
emotion_to_features = {
    "happy":     [0.8, 0.9, 120, 0.8, 0.2],
    "sad":       [0.3, 0.2, 70, 0.4, 0.7],
    "angry":     [0.9, 0.4, 150, 0.6, 0.1],
    "neutral":   [0.5, 0.5, 100, 0.5, 0.4],
    "fear":      [0.2, 0.1, 60, 0.3, 0.8],
    "surprise":  [0.85, 0.8, 130, 0.9, 0.15]
}

# ===============================
# RECOMMENDATION FUNCTION
# ===============================
def recommend_songs(emotion):
    vector = np.array([emotion_to_features[emotion]])
    vector_scaled = scaler.transform(vector)
    distances, indices = music_model.kneighbors(vector_scaled)

    results = music_df.iloc[indices[0]]
    return results[['name', 'artists', 'popularity']]

# ===============================
# CAMERA SETUP
# ===============================
run = st.checkbox("🎥 Start Camera")

frame_window = st.image([])
emotion_text = st.empty()
fps_text = st.empty()
song_box = st.empty()

if run:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    # Camera optimization
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)

    prev_time = time.time()
    frame_count = 0
    last_emotion = "neutral"

    while run:
        ret, frame = cap.read()
        if not ret:
            st.error(" Camera not accessible")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run emotion detection every 3rd frame (FPS optimization)
        if frame_count % 3 == 0:
            result = detector.detect_emotions(frame_rgb)
            if result:
                emotions = result[0]["emotions"]
                last_emotion = max(emotions, key=emotions.get)

        frame_count += 1

        # FPS calculation
        current_time = time.time()
        fps = int(1 / (current_time - prev_time))
        prev_time = current_time

        # Draw overlay
        cv2.putText(
            frame_rgb,
            f"Emotion: {last_emotion}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        frame_window.image(frame_rgb)
        emotion_text.subheader(f"Detected Emotion: **{last_emotion.upper()}**")
        fps_text.caption(f"📸 FPS: {fps}")

        # Song recommendation
        with song_box.container():
            st.subheader("🎶 Recommended Songs")
            songs = recommend_songs(last_emotion)

            for _, row in songs.iterrows():
                st.write(
                    f"🎵 **{row['name']}**  \n"
                    f"👤 {row['artists']}  \n"
                    f"🔥 Popularity: {row['popularity']}"
                )

        time.sleep(0.03)

    cap.release()
    cv2.destroyAllWindows()

else:
    st.info("Click **Start Camera** to begin.")
