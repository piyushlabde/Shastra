import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import sounddevice as sd
import librosa
import os
import threading
import datetime
import queue
import pickle
from scipy import signal

class GunshotDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Kshastra - Advanced Gunshot Detection System")
        self.root.geometry("1200x900")
        self.root.configure(bg='#2c3e50')

        # Variables
        self.is_recording = False
        self.sample_rate = 44100
        self.recording_duration = 10.0
        self.detection_threshold = 0.85
        self.correlation_threshold = 0.75
        self.audio_queue = queue.Queue()
        self.detection_results = []
        self.gunshot_templates = []
        self.template_metadata = []

        # Load trained model and scaler
        self.model = None
        self.scaler = None
        self.load_model_and_scaler()

        # Setup GUI
        self.setup_gui()
        self.get_audio_devices()

    def load_model_and_scaler(self):
        base = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base, "saved_model.pkl")
        scaler_path = os.path.join(base, "saved_scaler.pkl")
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            try:
                with open(model_path, "rb") as f:
                    self.model = pickle.load(f)
                with open(scaler_path, "rb") as f:
                    self.scaler = pickle.load(f)
                print("Model and scaler loaded successfully.")
            except Exception as e:
                messagebox.showerror("Model Load Error", f"Failed to load model/scaler: {e}")
        else:
            messagebox.showerror("Missing Files", "saved_model.pkl or saved_scaler.pkl not found. Please train the model first.")

    def setup_gui(self):
        # GUI setup code (copy your existing setup_gui code here as is)
        # For brevity, only the essential parts are shown. You should include your entire setup_gui method.
        pass

    def update_threshold(self, val):
        self.detection_threshold = float(val)

    def update_corr_threshold(self, val):
        self.correlation_threshold = float(val)

    def extract_features(self, audio, sr):
        try:
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, n_fft=2048, hop_length=512)
            return np.mean(mfccs.T, axis=0)
        except Exception as e:
            print(f"Error in feature extraction: {e}")
            return None

    def predict(self, features):
        if self.model is None or self.scaler is None or features is None:
            return 0
        try:
            x = features.reshape(1, -1)
            x_scaled = self.scaler.transform(x)
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(x_scaled)
                return float(proba[0][1])  # probability for mock class
            else:
                pred = self.model.predict(x_scaled)
                return float(pred[0])
        except Exception as e:
            print(f"Prediction Error: {e}")
            return 0

    def process_audio_recording(self, audio):
        feats = self.extract_features(audio.flatten(), self.sample_rate)
        confidence = self.predict(feats)
        if confidence >= self.detection_threshold:
            time_str = datetime.datetime.now().strftime("%H:%M:%S")
            self.detection_results.append({"time": time_str, "confidence": confidence})
            self.root.after(0, self.update_results)
            self.root.after(0, lambda: self.status_label.config(text=f"Gunshot Detected! ({confidence:.2f})"))
        else:
            self.root.after(0, lambda: self.status_label.config(text=f"No Gunshot ({confidence:.2f})"))

    def update_results(self):
        self.results_list.delete(0, tk.END)
        for res in self.detection_results:
            self.results_list.insert(tk.END, f"{res['time']}: {res['confidence']:.2f}")

    # Other functions (for GUI, recording, upload, etc) stay as your original

def main():
    root = tk.Tk()
    app = GunshotDetectorGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == '__main__':
    main()
