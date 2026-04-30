import os
import numpy as np
import librosa
import tensorflow as tf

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

model = tf.keras.models.load_model("model/gunshot_classifier.keras")
loss, accuracy = model.evaluate(X_test, y_test, batch_size=32, verbose=1)
print(f"Test accuracy: {accuracy*100:.2f}%")
