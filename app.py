import streamlit as st
import numpy as np
import librosa
import joblib

# Load our robust raw-audio model (trained on CREMA-D with 32 features)
@st.cache_resource
def load_model():
    # We loaded and backed this up in our drive as well
    return joblib.load('audio_gender_model.pkl')

model = load_model()

def extract_audio_features(y, sr):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = np.mean(y, axis=0)
    if sr != 22050:
        y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        sr = 22050
    y, _ = librosa.effects.trim(y)
    if len(y) < 2048:
        raise ValueError("Audio too short")

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    pitch = librosa.yin(y, fmin=65, fmax=500, sr=sr)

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

st.title("🎙️ Robust Raw Voice Gender Recognition")
st.write("Upload any audio file to predict the speaker's gender using our deep-feature audio model (CREMA-D).")

uploaded_file = st.file_uploader("Upload voice (.ogg, .wav, .mp3)", type=['wav', 'ogg', 'mp3'])

if uploaded_file is not None:
    st.audio(uploaded_file)
    try:
        with open("temp_audio.wav", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        y, sr = librosa.load("temp_audio.wav", sr=None)
        features = extract_audio_features(y, sr).reshape(1, -1)
        
        prediction = model.predict(features)[0]
        probs = model.predict_proba(features)[0]
        
        # Map labels (0 = Male, 1 = Female)
        label_mapping = {0: "Male", 1: "Female"}
        gender_result = label_mapping[prediction]
        
        st.success(f"Predicted Gender: **{gender_result}**")
        st.write(f"Confidence: **{probs[prediction]:.2%}**")
        st.progress(float(probs[prediction]))
        
    except Exception as e:
        st.error(f"Error processing audio file: {e}")
