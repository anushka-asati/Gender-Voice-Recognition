def extract_audio_features(audio, sr):

    y = np.asarray(audio, dtype=np.float32)

    if y.ndim == 2:
        y = np.mean(y, axis=0)

    if sr != 22050:
        y = librosa.resample(
            y, orig_sr=sr, target_sr=22050
        )
        sr = 22050

    y, _ = librosa.effects.trim(y)

    if len(y) < 2048:
        raise ValueError("Audio too short")

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=13
    )

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr
    )

    zcr = librosa.feature.zero_crossing_rate(y)

    rms = librosa.feature.rms(y=y)

    pitch = librosa.yin(
        y, fmin=65, fmax=500, sr=sr
    )

    features = np.concatenate([
        mfcc_mean,
        mfcc_std,
        [np.mean(centroid)],
        [np.std(centroid)],
        [np.mean(zcr)],
        [np.mean(rms)],
        [np.mean(pitch)],
        [np.std(pitch)]
    ])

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

        prediction = model.predict(features)[0]

        st.subheader("Prediction Result")
        st.success(f"Predicted Voice Category: {prediction}")