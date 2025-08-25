import streamlit as st
import cv2
import tempfile
from deepface import DeepFace
import os

st.set_page_config(page_title="Emotion Music Recommender 🎧", layout="centered")

st.title("🎵 Emotion-Based Music Recommender")
st.markdown("Turn on your webcam, and we'll suggest music based on how you feel!")

# Emotion → Playlist mapping
emotion_music = {
    "happy": "https://open.spotify.com/playlist/37i9dQZF1DXdPec7aLTmlC",
    "sad": "https://open.spotify.com/playlist/37i9dQZF1DX7qK8ma5wgG1",
    "angry": "https://open.spotify.com/playlist/37i9dQZF1DX3rxVfibe1L0",
    "surprise": "https://open.spotify.com/playlist/37i9dQZF1DWYBO1MoTDhZI",
    "fear": "https://open.spotify.com/playlist/37i9dQZF1DX3YSRoSdA634",
    "disgust": "https://open.spotify.com/playlist/37i9dQZF1DWSqBruwoIXkA",
    "neutral": "https://open.spotify.com/playlist/37i9dQZF1DX3Ogo9pFvBkY"
}

# Capture photo
if st.button("📸 Capture Emotion"):
    st.info("Starting camera...")
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        st.error("Failed to capture image")
    else:
        st.image(frame, channels="BGR", caption="Captured Image")
        
        with st.spinner("Analyzing your emotion..."):
            try:
                result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
                emotion = result[0]['dominant_emotion']
                st.success(f"Detected Emotion: **{emotion.capitalize()}**")
                music_link = emotion_music.get(emotion, list(emotion_music.values())[0])
                st.markdown(f"[🎧 Listen to your vibe playlist!]({music_link})")
            except Exception as e:
                st.error(f"Error: {str(e)}")
