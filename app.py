# import libraries
import streamlit as st
import librosa
import numpy as np
import os
import joblib
import io
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from streamlit_mic_recorder import mic_recorder
from pydub import AudioSegment

# ffmpeg path
AudioSegment.converter = r"C:/Users/LENOVO/AppData/Local/ffmpegio/ffmpeg-downloader/ffmpeg/bin/ffmpeg.exe"

# SIMPLE BETTER CSS 
st.markdown("""
<style>
/* Background */
body {
    background-color: #0f172a;
    color: #e5e7eb;
}

/* Headings */
h1 {
    font-size: 34px;
    color: #38bdf8;
}
h2, h3 {
    color: #a5b4fc;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #6366f1, #3b82f6);
    color: white;
    border-radius: 8px;
    padding: 8px 20px;
    font-size: 14px;
    border: none;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #4f46e5, #2563eb);
}

/* Input boxes */
input, textarea {
    background-color: #020617 !important;
    color: #e5e7eb !important;
    border-radius: 6px;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: #c7d2fe;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background-color: #1e293b;
    border-radius: 6px;
}

/* Audio player */
audio {
    width: 100%;
    margin-top: 10px;
}

/* Page spacing */
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)


# FEATURE EXTRACTION
def extract_features(path):
    try:
        y, sr = librosa.load(path, duration=3)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        return np.mean(mfcc.T, axis=0)
    except:
        return None

# TRAIN MODEL 
def train_model(dataset_path):
    X, y = [], []

    for emotion in os.listdir(dataset_path):
        emotion_path = os.path.join(dataset_path, emotion)
        if not os.path.isdir(emotion_path):
            continue

        for file in os.listdir(emotion_path):
            if file.endswith(".wav"):
                file_path = os.path.join(emotion_path, file)
                features = extract_features(file_path)
                if features is not None:
                    X.append(features)
                    y.append(emotion)

    X = np.array(X)
    y = np.array(y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = SVC(kernel="linear", probability=True)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))

    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(encoder, "encoder.pkl")

    return acc

# STREAMLIT UI 
st.title("Emotion Recognition from Voice System")

st.subheader("Train Model")
dataset_path = st.text_input("Dataset path", "C:/BINIL/mlproject/emotion")

if st.button("Train"):
    if os.path.exists(dataset_path):
        acc = train_model(dataset_path)
        st.success("Training completed")
        st.write("Accuracy:", round(acc, 2))
    else:
        st.error("Invalid dataset path")

st.markdown("---")

st.subheader("Test Audio")

tab1, tab2 = st.tabs(["Record Audio", "Upload Audio"])

audio_path = None

# RECORD 
with tab1:
    audio = mic_recorder(start_prompt="Start Recording", stop_prompt="Stop Recording")
    if audio:
        sound = AudioSegment.from_file(io.BytesIO(audio["bytes"]), format="webm")
        sound.export("test.wav", format="wav")
        audio_path = "test.wav"

        st.write("Recorded Audio:")
        st.audio("test.wav")   # PLAY RECORDED VOICE

# UPLOAD 
with tab2:
    uploaded = st.file_uploader("Upload WAV file", type=["wav"])
    if uploaded:
        with open("test.wav", "wb") as f:
            f.write(uploaded.read())
        audio_path = "test.wav"

        st.write("Uploaded Audio:")
        st.audio("test.wav")   #  PLAY UPLOADED VOICE

# PREDICTION
if audio_path:
    if not os.path.exists("model.pkl"):
        st.warning("Please train the model first")
    else:
        model = joblib.load("model.pkl")
        scaler = joblib.load("scaler.pkl")
        encoder = joblib.load("encoder.pkl")

        features = extract_features(audio_path)

        if features is not None:
            features = scaler.transform([features])
            pred = model.predict(features)
            emotion = encoder.inverse_transform(pred)

            st.subheader("Predicted Emotion")
            st.write(emotion[0])
        else:
            st.error("Could not extract features from audio")
