import os
import numpy as np
import pickle
import librosa
from sklearn.metrics import accuracy_score, classification_report

def extract_features(file_path, n_mfcc=13, sr=44100):
    audio, _ = librosa.load(file_path, sr=sr)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=2048, hop_length=512)
    return np.mean(mfccs.T, axis=0)

X_test, y_test = [], []
for label, folder in [(1, "data/Gunshots"), (0, "data/Noise")]:
    for fname in os.listdir(folder):
        if not fname.endswith(".wav"):
            continue
        feats = extract_features(os.path.join(folder, fname))
        if feats is not None:
            X_test.append(feats)
            y_test.append(label)
X_test = np.vstack(X_test)
y_test = np.array(y_test)

with open("model/gunshot_classifier.pkl", "rb") as f:
    model = pickle.load(f)
with open("saved_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
X_test_scaled = scaler.transform(X_test)
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {acc*100:.2f}%")
print(classification_report(y_test, y_pred, target_names=["Noise", "Gunshot"]))
