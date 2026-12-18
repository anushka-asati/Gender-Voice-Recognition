def extract_audio_features(audio, sr):
    y = np.asarray(audio, dtype=np.float32)

    if y.ndim == 2:
        y = np.mean(y, axis=0)

    if sr != 22050:
        y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        sr = 22050

    y, _ = librosa.effects.trim(y)

    if len(y) < 2048:
        raise ValueError("Audio too short")

    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    features = np.array([
        np.mean(zcr), np.std(zcr),
        np.median(y), np.percentile(y, 25),
        np.percentile(y, 75), np.percentile(y, 75)-np.percentile(y, 25),
        np.mean(np.abs(y)), np.std(y),
        np.mean(rms), np.std(rms),
        np.mean(centroid), np.mean(bandwidth),
        np.mean(mfcc[0]), np.mean(mfcc[1]),
        np.mean(mfcc[2]), np.mean(mfcc[3]),
        np.mean(rolloff), np.std(rolloff),
        np.mean(mfcc[4]), np.mean(mfcc[5])
    ], dtype=np.float32)

    return features
import streamlit as st
import librosa
import numpy as np
import joblib
from io import BytesIO

# Load trained model
model = joblib.load("audio_gender_model.pkl")

st.title("Gender Voice Recognition")
st.write("Upload your voice recording to identify the voice category.")

uploaded_file = st.file_uploader(
    "Upload WAV Audio",
    type=["wav"]
)

if uploaded_file is not None:

    st.audio(uploaded_file, format="audio/wav")

    if st.button("Predict Gender"):

        audio, sr = librosa.load(
            BytesIO(uploaded_file.getvalue()),
            sr=22050
        )
features = extract_audio_features(audio, sr)
        features = np.array(features).reshape(1, -1)

        print("Extracted Features:", features)
        print("Predicted:", model.predict(features))
        print("Probabilities:", model.predict_proba(features))

        prediction = model.predict(features)[0]

        st.subheader("Prediction Result")
        st.success(f"Predicted Voice Category: {prediction}")
