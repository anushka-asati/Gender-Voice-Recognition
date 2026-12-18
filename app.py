import streamlit as st
import pandas as pd
import numpy as np
import joblib
import librosa

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load('audio_gender_model.pkl')

model = load_model()
class_labels = model.classes_  # Dynamically gets ['female', 'male']

# Streamlit app layout
st.title("   Gender Voice Recognition")
st.write("Upload an audio file or manually input voice features to predict gender.")

tab1, tab2 = st.tabs(["  Upload Audio", "✏  Manual Input"])

with tab1:
    st.header("Upload Audio File")
    uploaded_file = st.file_uploader("Choose an audio file (wav, ogg, mp3)", type=['wav', 'ogg', 'mp3'])

    if uploaded_file is not None:
        st.audio(uploaded_file)
        try:
            # Save the file temporarily to load with librosa
            with open("temp.wav", "wb") as f:
                f.write(uploaded_file.getbuffer())

            y, sr = librosa.load("temp.wav", sr=22050)

            # Simple extraction aligning with the 20 tabular features from voice.csv
            meanfreq = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)) / sr
            sd = np.std(y)
            median = np.median(y)
            q25 = np.percentile(y, 25)
            q75 = np.percentile(y, 75)
            iqr = q75 - q25
            skew = pd.Series(y).skew()
            kurt = pd.Series(y).kurtosis()
            sp_ent = -np.sum(np.abs(y) * np.log2(np.abs(y) + 1e-10)) / len(y)
            sfm = librosa.feature.spectral_flatness(y=y).mean()
            mode = np.mean(librosa.feature.rms(y=y))
            centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()

            pitches = librosa.yin(y, fmin=65, fmax=500, sr=sr)
            meanfun = np.mean(pitches) / sr
            minfun = np.min(pitches) / sr
            maxfun = np.max(pitches) / sr

            rms_vals = librosa.feature.rms(y=y)[0]
            meandom = np.mean(rms_vals)
            mindom = np.min(rms_vals)
            maxdom = np.max(rms_vals)
            dfrange = maxdom - mindom
            modindx = np.std(rms_vals)

            features = np.array([
                meanfreq, sd, median, q25, q75, iqr,
                skew, kurt, sp_ent, sfm, mode, centroid,
                meanfun, minfun, maxfun, meandom, mindom,
                maxdom, dfrange, modindx
            ]).reshape(1, -1)

            prediction = model.predict(features)[0]
            probs = model.predict_proba(features)[0]

            st.success(f"Prediction: **{prediction.upper()}**")
            
            # Corrected: Dynamically match classes with probabilities
            for label, prob in zip(class_labels, probs):
                st.write(f"{label.title()}: {prob:.2%}")
        except Exception as e:
            st.error(f"Error processing audio: {e}")

with tab2:
    st.header("Manual Feature Input")
    st.write("Input values to see the model prediction.")

    # Default values from voice.csv snippet
    meanfreq = st.number_input("meanfreq", value=0.059781)
    sd = st.number_input("sd", value=0.064241)
    median = st.number_input("median", value=0.032027)
    q25 = st.number_input("Q25", value=0.015071)
    q75 = st.number_input("Q75", value=0.090193)
    iqr = st.number_input("IQR", value=0.075122)
    skew = st.number_input("skew", value=12.863462)
    kurt = st.number_input("kurt", value=274.402906)
    sp_ent = st.number_input("sp.ent", value=0.893369)
    sfm = st.number_input("sfm", value=0.491918)
    mode = st.number_input("mode", value=0.0)
    centroid = st.number_input("centroid", value=0.059781)
    meanfun = st.number_input("meanfun", value=0.084279)
    minfun = st.number_input("minfun", value=0.015702)
    maxfun = st.number_input("maxfun", value=0.275862)
    meandom = st.number_input("meandom", value=0.007812)
    mindom = st.number_input("mindom", value=0.007812)
    maxdom = st.number_input("maxdom", value=0.007812)
    dfrange = st.number_input("dfrange", value=0.0)
    modindx = st.number_input("modindx", value=0.0)

    if st.button("Predict"):
        features = np.array([
            meanfreq, sd, median, q25, q75, iqr,
            skew, kurt, sp_ent, sfm, mode, centroid,
            meanfun, minfun, maxfun, meandom, mindom,
            maxdom, dfrange, modindx
        ]).reshape(1, -1)

        prediction = model.predict(features)[0]
        probs = model.predict_proba(features)[0]

        st.success(f"Prediction: **{prediction.upper()}**")
        
        # Corrected: Dynamically match classes with probabilities
        for label, prob in zip(class_labels, probs):
            st.write(f"{label.title()}: {prob:.2%}")
