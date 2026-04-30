import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import sounddevice as sd
import librosa
import tensorflow as tf
import threading
import datetime
import os
import queue
import pickle


class GunshotDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("shastra - Gunshot Detection System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2c3e50')
        
        # Variables
        self.model = None
        self.scaler = None
        self.is_recording = False
        self.sample_rate = 44100
        self.chunk_duration = 1.0  # 1-second chunks
        self.detection_threshold = 0.8  # stricter default threshold
        self.audio_queue = queue.Queue()
        self.detection_results = []
        
        # Setup GUI
        self.setup_gui()
        self.load_model()
        self.get_audio_devices()
        
    def setup_gui(self):
        # Title
        tk.Label(self.root, text="shastra - Gunshot Detection System",
                 font=("Arial", 20, "bold"), bg='#2c3e50', fg='white').pack(pady=10)
        
        # Control frame
        cf = tk.Frame(self.root, bg='#34495e', bd=2, relief='ridge')
        cf.pack(fill='x', padx=10, pady=5)
        
        # Mic selector
        micf = tk.Frame(cf, bg='#34495e')
        micf.pack(fill='x', padx=10, pady=5)
        tk.Label(micf, text="Select Microphone:", font=("Arial", 12),
                 bg='#34495e', fg='white').pack(side='left')
        self.mic_var = tk.StringVar()
        self.mic_dropdown = ttk.Combobox(micf, textvariable=self.mic_var,
                                         width=40, state='readonly')
        self.mic_dropdown.pack(side='left', padx=10)
        
        # Buttons
        bf = tk.Frame(cf, bg='#34495e')
        bf.pack(fill='x', padx=10, pady=5)
        self.record_button = tk.Button(bf, text="Start Recording",
                                       command=self.toggle_recording,
                                       bg='#27ae60', fg='white',
                                       font=("Arial", 12, "bold"),
                                       width=15, height=2)
        self.record_button.pack(side='left', padx=5)
        self.upload_button = tk.Button(bf, text="Upload Audio File",
                                       command=self.upload_audio_file,
                                       bg='#3498db', fg='white',
                                       font=("Arial", 12, "bold"),
                                       width=15, height=2)
        self.upload_button.pack(side='left', padx=5)
        self.clear_button = tk.Button(bf, text="Clear Results",
                                      command=self.clear_results,
                                      bg='#e74c3c', fg='white',
                                      font=("Arial", 12, "bold"),
                                      width=15, height=2)
        self.clear_button.pack(side='left', padx=5)
        
        # Threshold slider
        tf = tk.Frame(cf, bg='#34495e')
        tf.pack(fill='x', padx=10, pady=5)
        tk.Label(tf, text="Detection Threshold:", font=("Arial", 12),
                 bg='#34495e', fg='white').pack(side='left')
        self.threshold_var = tk.DoubleVar(value=0.8)
        self.threshold_scale = tk.Scale(tf, from_=0.1, to=0.9, resolution=0.05,
                                        orient='horizontal',
                                        variable=self.threshold_var,
                                        command=self.update_threshold,
                                        bg='#34495e', fg='white', length=200)
        self.threshold_scale.pack(side='left', padx=10)
        self.threshold_label = tk.Label(tf, text="0.80",
                                        font=("Arial", 12),
                                        bg='#34495e', fg='white')
        self.threshold_label.pack(side='left')
        
        # Status & progress
        sf = tk.Frame(self.root, bg='#34495e', bd=2, relief='ridge')
        sf.pack(fill='x', padx=10, pady=5)
        self.status_label = tk.Label(sf, text="Ready – load model and select mic",
                                     font=("Arial", 12), bg='#34495e', fg='white')
        self.status_label.pack(pady=5)
        self.progress = ttk.Progressbar(sf, mode='indeterminate')
        self.progress.pack(fill='x', padx=10, pady=5)
        
        # Content frame
        cf2 = tk.Frame(self.root, bg='#2c3e50')
        cf2.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Timeline plot
        lf = tk.Frame(cf2, bg='#34495e', bd=2, relief='ridge')
        lf.pack(side='left', fill='both', expand=True, padx=(0,5))
        tk.Label(lf, text="Detection Timeline",
                 font=("Arial", 14, "bold"), bg='#34495e', fg='white').pack(pady=5)
        self.fig, self.ax = plt.subplots(figsize=(10,6), facecolor='#34495e')
        self.ax.set_facecolor('#2c3e50')
        self.ax.set_xlabel('Time (s)', color='white')
        self.ax.set_ylabel('Confidence', color='white')
        self.ax.tick_params(colors='white')
        self.ax.grid(True, alpha=0.3)
        self.canvas = FigureCanvasTkAgg(self.fig, lf)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=5, pady=5)
        
        # Results list
        rf = tk.Frame(cf2, bg='#34495e', bd=2, relief='ridge', width=300)
        rf.pack(side='right', fill='y', padx=(5,0))
        rf.pack_propagate(False)
        tk.Label(rf, text="Detection Results",
                 font=("Arial", 14, "bold"), bg='#34495e', fg='white').pack(pady=5)
        resf = tk.Frame(rf, bg='#34495e')
        resf.pack(fill='both', expand=True, padx=10, pady=5)
        self.results_listbox = tk.Listbox(resf, font=("Arial",10),
                                          bg='#ecf0f1', fg='#2c3e50')
        sb = tk.Scrollbar(resf, orient='vertical',
                          command=self.results_listbox.yview)
        self.results_listbox.configure(yscrollcommand=sb.set)
        self.results_listbox.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        sf2 = tk.Frame(rf, bg='#34495e')
        sf2.pack(fill='x', padx=10, pady=5)
        self.summary_label = tk.Label(sf2, text="Total Detections: 0",
                                      font=("Arial",12,"bold"),
                                      bg='#34495e', fg='white')
        self.summary_label.pack()
        
    def get_audio_devices(self):
        try:
            devs = sd.query_devices()
            inputs = [f"{i}: {d['name']}" for i,d in enumerate(devs)
                      if d['max_input_channels']>0]
            self.mic_dropdown['values'] = inputs
            if inputs: self.mic_dropdown.set(inputs[0])
        except Exception as e:
            messagebox.showerror("Error", f"Mic list failed: {e}")
        
    def load_model(self):
        self.status_label.config(text="Loading model...")
        base = os.path.dirname(__file__)
        # Try TF model
        mpath = os.path.join(base,'model','gunshot_classifier.keras')
        if os.path.exists(mpath):
            self.model = tf.keras.models.load_model(mpath)
            self.status_label.config(text="TF model loaded")
            return
        # Try pickle
        pmp = os.path.join(base,'saved_model.pkl')
        psp = os.path.join(base,'saved_scaler.pkl')
        if os.path.exists(pmp) and os.path.exists(psp):
            with open(pmp,'rb') as f: self.model = pickle.load(f)
            with open(psp,'rb') as f: self.scaler = pickle.load(f)
            self.status_label.config(text="SKLearn model loaded")
            return
        messagebox.showwarning("Model Missing",
                               "No trained model found. Train via train_model.py")
        self.status_label.config(text="No model loaded")
        
    def extract_features(self, audio, sr):
        try:
            mfccs = librosa.feature.mfcc(y=audio, sr=sr,
                                         n_mfcc=13, n_fft=2048, hop_length=512)
            return np.mean(mfccs.T, axis=0)
        except:
            return None
        
    def predict_gunshot(self, feats):
        if self.model is None:
            return 0.0
        x = feats.reshape(1, -1)
        # sklearn
        if hasattr(self.model, "predict_proba"):
            if self.scaler is not None:
                x = self.scaler.transform(x)
            p = self.model.predict_proba(x)[0]
            return float(p[1] if len(p) > 1 else p[0])
        # tf
        return float(self.model.predict(x, verbose=0)[0][0])
    
    def process_audio_chunk(self, audio_chunk, start_time):
        audio_flat = audio_chunk.flatten()
        # Skip very quiet chunks
        if np.max(np.abs(audio_flat)) < 0.01:
            return
        features = self.extract_features(audio_flat, self.sample_rate)
        if features is None:
            return
        confidence = self.predict_gunshot(features)
        # Peak to RMS energy ratio for impulsive sound check
        rms_energy = np.sqrt(np.mean(audio_flat**2))
        peak_amplitude = np.max(np.abs(audio_flat))
        peak_to_rms_ratio = peak_amplitude / (rms_energy + 1e-6)  # avoid zero div
        
        if confidence >= self.detection_threshold and peak_to_rms_ratio > 2.5:
            detection_time = start_time
            self.detection_results.append({
                "time": detection_time,
                "confidence": confidence,
                "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
            })
            self.root.after(0, self.update_results_display)
    
    def process_audio_queue(self):
        start_time = 0
        while self.is_recording:
            try:
                audio_chunk = self.audio_queue.get(timeout=0.1)
                threading.Thread(target=self.process_audio_chunk,
                                 args=(audio_chunk, start_time), daemon=True).start()
                start_time += self.chunk_duration
            except queue.Empty:
                continue
    
    def update_results_display(self):
        self.results_listbox.delete(0, tk.END)
        for d in self.detection_results:
            self.results_listbox.insert(tk.END,
                                        f"{d['timestamp']}: {d['confidence']:.3f}")
        self.summary_label.config(text=f"Total Detections: {len(self.detection_results)}")
        
        self.ax.clear()
        self.ax.set_facecolor("#2c3e50")
        self.ax.set_xlabel("Time (s)", color="white")
        self.ax.set_ylabel("Confidence", color="white")
        self.ax.set_title("Gunshot Detection Timeline", color="white", fontsize=14, fontweight="bold")
        self.ax.tick_params(colors="white")
        self.ax.grid(True, alpha=0.3)
        if self.detection_results:
            times = [d["time"] for d in self.detection_results]
            confs = [d["confidence"] for d in self.detection_results]
            self.ax.scatter(times, confs, c="red", s=50, alpha=0.7, label="Detections")
            self.ax.axhline(self.detection_threshold, color="yellow", linestyle="--", label="Threshold")
            self.ax.set_ylim(0, 1)
            self.ax.legend(facecolor="#34495e", edgecolor="white", labelcolor="white")
        self.canvas.draw()
    
    def update_threshold(self, val):
        self.detection_threshold = float(val)
        self.threshold_label.config(text=f"{self.detection_threshold:.2f}")
    
    def toggle_recording(self):
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        if self.model is None:
            messagebox.showerror("No Model", "Load model first")
            return
        dev_str = self.mic_var.get()
        if not dev_str:
            messagebox.showerror("No Mic", "Select microphone")
            return
        dev = int(dev_str.split(":")[0])
        self.clear_results()
        self.is_recording = True
        self.record_button.config(text="Stop Recording", bg="#e74c3c")
        self.status_label.config(text="Recording...")
        self.progress.start()
        
        chunk_size = int(self.sample_rate * self.chunk_duration)

        # Define proper callback to fix Queue.put error
        def audio_callback(indata, frames, time, status):
            if status:
                print(f"Audio callback status: {status}")
            self.audio_queue.put(indata.copy())
        
        self.stream = sd.InputStream(device=dev, channels=1, samplerate=self.sample_rate,
                                     blocksize=chunk_size, callback=audio_callback)
        self.stream.start()
        
        threading.Thread(target=self.process_audio_queue, daemon=True).start()
    
    def stop_recording(self):
        self.is_recording = False
        if hasattr(self, "stream"):
            self.stream.stop()
            self.stream.close()
        self.record_button.config(text="Start Recording", bg="#27ae60")
        self.status_label.config(text="Stopped")
        self.progress.stop()
    
    def upload_audio_file(self):
        if self.model is None:
            messagebox.showerror("No Model", "Load model first")
            return
        file_path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio Files", "*.wav *.mp3 *.flac *.m4a")],
        )
        if not file_path:
            return
        self.clear_results()
        self.status_label.config(text="Analyzing file...")
        self.progress.start()
        threading.Thread(target=self.analyze_file, args=(file_path,), daemon=True).start()
    
    def analyze_file(self, file_path):
        audio, sr = librosa.load(file_path, sr=None)
        chunk_len = int(sr * self.chunk_duration)
        for i in range(0, len(audio), chunk_len):
            chunk = audio[i : i + chunk_len]
            if len(chunk) < chunk_len:
                chunk = np.pad(chunk, (0, chunk_len - len(chunk)))
            self.process_audio_chunk(chunk, i / sr)
        self.root.after(
            0,
            lambda: [
                self.update_results_display(),
                self.status_label.config(f"File analysis done - {len(self.detection_results)} detections"),
                self.progress.stop(),
            ],
        )
    
    def clear_results(self):
        self.detection_results.clear()
        self.results_listbox.delete(0, tk.END)
        self.summary_label.config(text="Total Detections: 0")
        self.ax.clear()
        self.canvas.draw()
    
    def on_closing(self):
        if self.is_recording:
            self.stop_recording()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = GunshotDetectorGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
