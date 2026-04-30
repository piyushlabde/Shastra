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
from scipy.signal import butter, filtfilt
from scipy.stats import kurtosis
import time

class GunshotDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Shastra - Gunshot Detection System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2c3e50')

        # --- Core Variables ---
        self.model = None
        self.scaler = None
        self.is_recording = False
        self.sample_rate = 44100
        self.chunk_duration = 1.0
        self.detection_threshold = 0.55 # Slightly raised default for better initial accuracy
        self.audio_queue = queue.Queue()
        self.detection_results = []
        
        # --- Pre-processing settings ---
        self.lowcut = 200.0
        self.highcut = 8000.0

        # --- GUI Setup ---
        self.setup_gui()
        self.load_model()
        self.get_audio_devices()

    def setup_gui(self):
        # Title
        tk.Label(self.root, text="शस्त्र - SHASTRA - Gunshot Detection System",
                 font=("Arial", 20, "bold"), bg='#2c3e50', fg='white').pack(pady=10)

        # Control frame
        control_frame = tk.Frame(self.root, bg='#34495e', bd=2, relief='ridge')
        control_frame.pack(fill='x', padx=10, pady=5)

        # Mic selector
        mic_frame = tk.Frame(control_frame, bg='#34495e')
        mic_frame.pack(fill='x', padx=10, pady=5, side='left', expand=True)
        tk.Label(mic_frame, text="Select Microphone:", font=("Arial", 12),
                 bg='#34495e', fg='white').pack(side='left')
        self.mic_var = tk.StringVar()
        self.mic_dropdown = ttk.Combobox(mic_frame, textvariable=self.mic_var,
                                         width=50, state='readonly')
        self.mic_dropdown.pack(side='left', padx=10)

        # Threshold slider
        thresh_frame = tk.Frame(control_frame, bg='#34495e')
        thresh_frame.pack(fill='x', padx=10, pady=5, side='right')
        tk.Label(thresh_frame, text="Threshold:", font=("Arial", 12),
                 bg='#34495e', fg='white').pack(side='left')
        self.threshold_var = tk.DoubleVar(value=self.detection_threshold)
        self.threshold_scale = tk.Scale(thresh_frame, from_=0.1, to=1.0, resolution=0.05,
                                        orient='horizontal', variable=self.threshold_var,
                                        command=self.update_threshold, bg='#34495e', fg='white',
                                        length=200, troughcolor='#2c3e50')
        self.threshold_scale.pack(side='left', padx=5)
        self.threshold_label = tk.Label(thresh_frame, text=f"{self.detection_threshold:.2f}",
                                        font=("Arial", 12), bg='#34495e', fg='white')
        self.threshold_label.pack(side='left')

        # Buttons
        button_frame = tk.Frame(self.root, bg='#34495e', bd=2, relief='ridge')
        button_frame.pack(fill='x', padx=10, pady=5)
        
        button_style = {
            "font": ("Arial", 12, "bold"), "fg": "white", "width": 18, "height": 2
        }
        self.record_button = tk.Button(button_frame, text="Start Live Detection",
                                       command=self.toggle_recording, bg='#27ae60', **button_style)
        self.record_button.pack(side='left', padx=10, pady=5, expand=True)

        self.upload_button = tk.Button(button_frame, text="Analyze Audio File",
                                       command=self.upload_audio_file, bg='#9b59b6', **button_style)
        self.upload_button.pack(side='left', padx=10, pady=5, expand=True)

        self.clear_button = tk.Button(button_frame, text="Clear Results",
                                      command=self.clear_results, bg='#e74c3c', **button_style)
        self.clear_button.pack(side='left', padx=10, pady=5, expand=True)
        
        # Status & progress
        status_frame = tk.Frame(self.root, bg='#2c3e50')
        status_frame.pack(fill='x', padx=10, pady=5)
        self.status_label = tk.Label(status_frame, text="Ready – Load a file or start live detection.",
                                     font=("Arial", 12), bg='#2c3e50', fg='white')
        self.status_label.pack(pady=5)
        self.progress = ttk.Progressbar(status_frame, mode='indeterminate')
        self.progress.pack(fill='x', padx=10, pady=5)

        # Content frame (Timeline and Results)
        content_frame = tk.Frame(self.root, bg='#2c3e50')
        content_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Timeline Plot
        timeline_frame = tk.Frame(content_frame, bg='#34495e', bd=2, relief='ridge')
        timeline_frame.pack(side='left', fill='both', expand=True, padx=(0, 5))
        self.setup_timeline_tab(timeline_frame)

        # Results List
        results_frame = tk.Frame(content_frame, bg='#34495e', bd=2, relief='ridge', width=350)
        results_frame.pack(side='right', fill='y', padx=(5, 0))
        results_frame.pack_propagate(False)
        tk.Label(results_frame, text="Detection Log",
                 font=("Arial", 14, "bold"), bg='#34495e', fg='white').pack(pady=5)
        
        list_frame = tk.Frame(results_frame, bg='#34495e')
        list_frame.pack(fill='both', expand=True, padx=10, pady=5)
        self.results_listbox = tk.Listbox(list_frame, font=("Courier", 10),
                                          bg='#ecf0f1', fg='#2c3e50')
        sb = tk.Scrollbar(list_frame, orient='vertical', command=self.results_listbox.yview)
        self.results_listbox.configure(yscrollcommand=sb.set)
        self.results_listbox.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')

        summary_frame = tk.Frame(results_frame, bg='#34495e')
        summary_frame.pack(fill='x', padx=10, pady=5)
        self.summary_label = tk.Label(summary_frame, text="Total Detections: 0",
                                      font=("Arial", 12, "bold"), bg='#34495e', fg='white')
        self.summary_label.pack()

    def setup_timeline_tab(self, frame):
        self.fig, self.ax = plt.subplots(facecolor='#34495e')
        self.ax.set_facecolor('#2c3e50')
        self.ax.set_title("Gunshot Detection Timeline", color="white", fontsize=14, fontweight="bold")
        self.ax.set_xlabel('Time (s)', color='white')
        self.ax.set_ylabel('Confidence Score', color='white')
        self.ax.tick_params(colors='white')
        self.ax.grid(True, alpha=0.3, linestyle='--')
        self.canvas = FigureCanvasTkAgg(self.fig, frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=5, pady=5)

    def bandpass_filter(self, data, fs, order=5):
        nyq = 0.5 * fs
        low = self.lowcut / nyq
        high = self.highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return filtfilt(b, a, data)

    def calculate_waveform_confidence(self, audio):
        """
        This is the new, more accurate core logic.
        It analyzes multiple acoustic properties to distinguish gunshots from other sharp noises.
        """
        try:
            # 1. Basic properties
            rms_energy = np.sqrt(np.mean(audio**2))
            if rms_energy < 1e-6: return 0.0

            peak_amp = np.max(np.abs(audio))
            peak_index = np.argmax(np.abs(audio))

            # --- Feature 1: Impulsiveness (the "Bang") ---
            crest_factor = peak_amp / (rms_energy + 1e-9)
            kurtosis_val = kurtosis(audio)
            crest_score = min(crest_factor / 15.0, 1.0)
            kurtosis_score = min(kurtosis_val / 20.0, 1.0) if kurtosis_val > 0 else 0
            impulsiveness_score = (crest_score * 0.6) + (kurtosis_score * 0.4)

            # --- Feature 2: Attack Speed (the "Crack") ---
            attack_time = peak_index / self.sample_rate
            attack_score = max(0, 1.0 - (attack_time / 0.05))

            # --- ACCURACY UPGRADE 1: Decay Analysis (the "Echo") ---
            # Checks for energy immediately following the peak. Gunshots have it, simple claps don't.
            decay_start_index = peak_index + int(0.005 * self.sample_rate) # 5ms after peak
            decay_end_index = peak_index + int(0.100 * self.sample_rate)   # 100ms after peak
            if decay_end_index > len(audio):
                decay_score = 0.0
            else:
                post_peak_segment = audio[decay_start_index:decay_end_index]
                post_peak_rms = np.sqrt(np.mean(post_peak_segment**2)) if len(post_peak_segment) > 0 else 0
                decay_ratio = post_peak_rms / (rms_energy + 1e-9)
                # Gunshots should have a healthy decay ratio (e.g., > 0.3)
                decay_score = np.clip(decay_ratio * 2.0, 0, 1.0) 

            # --- ACCURACY UPGRADE 2: Spectral Profile (the "Character") ---
            fft_vals = np.abs(np.fft.rfft(audio))
            fft_freqs = np.fft.rfftfreq(len(audio), 1.0/self.sample_rate)
            dominant_freq = fft_freqs[np.argmax(fft_vals)]
            
            # Score based on whether the dominant frequency is in the typical gunshot range
            if 400 < dominant_freq < 2500:
                spectral_peak_score = 1.0
            else:
                spectral_peak_score = 0.25 # Penalize if peak is too low or high

            spectral_flatness = librosa.feature.spectral_flatness(y=audio)[0, 0]
            flatness_score = np.clip(spectral_flatness * 5.0, 0, 1.0) # How "noise-like" it is
            
            spectral_score = (spectral_peak_score * 0.6) + (flatness_score * 0.4)

            # --- Final Weighted Combination ---
            # Re-balanced to prioritize the new, more specific features.
            final_score = (
                impulsiveness_score * 0.40 +  # Important, but less unique
                spectral_score      * 0.30 +  # Very important for character
                decay_score         * 0.20 +  # Good for rejecting "dry" claps
                attack_score        * 0.10    # A basic check
            )
            return np.clip(final_score, 0, 1.0)

        except Exception as e:
            print(f"Waveform analysis error: {e}")
            return 0.0

    def get_audio_devices(self):
        try:
            devs = sd.query_devices()
            inputs = [f"{i}: {d['name']}" for i, d in enumerate(devs) if d['max_input_channels'] > 0]
            self.mic_dropdown['values'] = inputs
            if inputs: self.mic_dropdown.set(inputs[0])
        except Exception as e:
            messagebox.showerror("Audio Device Error", f"Could not list microphones: {e}")

    def load_model(self):
        self.status_label.config(text="Searching for ML model...")
        try:
            # Determine the script's directory to find model files reliably
            try:
                script_dir = os.path.dirname(os.path.abspath(__file__))
            except NameError: # Fallback for interactive interpreters
                script_dir = os.getcwd()
                
            model_path = os.path.join(script_dir, 'model', 'gunshot_classifier.keras')
            if os.path.exists(model_path):
                self.model = tf.keras.models.load_model(model_path)
                self.status_label.config(text="TensorFlow ML model loaded successfully.")
                return

            model_pkl_path = os.path.join(script_dir, 'saved_model.pkl')
            scaler_pkl_path = os.path.join(script_dir, 'saved_scaler.pkl')
            if os.path.exists(model_pkl_path) and os.path.exists(scaler_pkl_path):
                with open(model_pkl_path, 'rb') as f_model: self.model = pickle.load(f_model)
                with open(scaler_pkl_path, 'rb') as f_scaler: self.scaler = pickle.load(f_scaler)
                self.status_label.config(text="Scikit-learn ML model loaded successfully.")
                return
            
            self.model = "WAVEFORM_ONLY"
            self.status_label.config(text="Ready (Waveform Analysis Mode - No ML model found)")
        except Exception as e:
            messagebox.showerror("Model Load Error", f"Failed to load ML model: {e}")
            self.model = "WAVEFORM_ONLY"
            self.status_label.config(text="Ready (Waveform Analysis Mode)")
            
    def extract_mfcc_features(self, audio, sr):
        try:
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20, n_fft=2048, hop_length=512)
            return np.mean(mfccs.T, axis=0)
        except Exception as e:
            print(f"MFCC feature extraction failed: {e}")
            return None

    def predict_with_ml_model(self, features):
        if self.model is None or self.model == "WAVEFORM_ONLY": return 0.0
        try:
            x = features.reshape(1, -1)
            if hasattr(self.model, "predict_proba"):
                if self.scaler: x = self.scaler.transform(x)
                proba = self.model.predict_proba(x)[0]
                return float(proba[1] if len(proba) > 1 else proba[0])
            else:
                return float(self.model.predict(x, verbose=0)[0][0])
        except Exception as e:
            print(f"ML prediction failed: {e}")
            return 0.0

    def process_audio_chunk(self, audio_chunk, start_time):
        try:
            audio_flat = audio_chunk.flatten()
            filtered_audio = self.bandpass_filter(audio_flat, self.sample_rate)
            peak_amp = np.max(np.abs(filtered_audio))
            if peak_amp < 0.005: return # Ignore quiet chunks
            normalized_audio = filtered_audio / peak_amp

            waveform_confidence = self.calculate_waveform_confidence(normalized_audio)
            
            ml_confidence = 0.0
            if self.model != "WAVEFORM_ONLY":
                features = self.extract_mfcc_features(normalized_audio, self.sample_rate)
                if features is not None:
                    ml_confidence = self.predict_with_ml_model(features)
            
            final_confidence = (waveform_confidence * 0.75) + (ml_confidence * 0.25)
            
            if final_confidence > 0.30: # Log potentially interesting sounds
                print(f"Event at {start_time:.2f}s | Waveform Conf: {waveform_confidence:.2f} | Final Conf: {final_confidence:.2f}")

            if final_confidence >= self.detection_threshold:
                detection_info = {
                    "time": start_time + self.chunk_duration / 2,
                    "confidence": final_confidence,
                    "timestamp": datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3],
                }
                self.detection_results.append(detection_info)
                print(f"🚨🚨🚨 GUNSHOT DETECTED 🚨🚨🚨")
                self.root.after(0, self.update_results_display)
        
        except Exception as e:
            print(f"Error processing audio chunk: {e}")

    def process_queue_and_update(self):
        start_time = 0
        while self.is_recording:
            try:
                audio_chunk = self.audio_queue.get(timeout=0.1)
                self.process_audio_chunk(audio_chunk, start_time)
                start_time += self.chunk_duration
            except queue.Empty:
                if not self.is_recording: break
                continue

    def update_results_display(self):
        self.results_listbox.delete(0, tk.END)
        for d in sorted(self.detection_results, key=lambda x: x['time']):
            log_entry = f"🚨 {d['timestamp']} | Conf: {d['confidence']:.2%}"
            self.results_listbox.insert(tk.END, log_entry)
        self.results_listbox.yview_moveto(1)
        
        self.summary_label.config(text=f"Total Detections: {len(self.detection_results)}")
        
        self.ax.clear()
        self.ax.set_facecolor("#2c3e50")
        self.ax.set_title("Gunshot Detection Timeline", color="white", fontsize=14, fontweight="bold")
        self.ax.set_xlabel("Time (s)", color="white")
        self.ax.set_ylabel("Confidence Score", color="white")
        self.ax.tick_params(colors="white")
        self.ax.grid(True, alpha=0.3, linestyle='--')
        self.ax.set_ylim(0, 1.05)
        
        if self.detection_results:
            times = [d["time"] for d in self.detection_results]
            confs = [d["confidence"] for d in self.detection_results]
            self.ax.stem(times, confs, linefmt='r-', markerfmt='ro', basefmt=' ')
            self.ax.set_xlim(left=max(0, min(times)-1), right=max(times) + 1)

        self.ax.axhline(self.detection_threshold, color="yellow", linestyle="--", alpha=0.8, label=f"Threshold: {self.detection_threshold:.2f}")
        self.ax.legend(facecolor="#34495e", edgecolor="white", labelcolor="white")
        self.canvas.draw()
        
    def upload_audio_file(self):
        if self.is_recording:
            messagebox.showwarning("Recording Active", "Please stop live detection before analyzing a file.")
            return
            
        filepath = filedialog.askopenfilename(
            title="Select an Audio File",
            filetypes=(("Audio Files", "*.wav *.mp3 *.flac"), ("All files", "*.*"))
        )
        if not filepath: return

        self.clear_results()
        self.status_label.config(text=f"Analyzing file: {os.path.basename(filepath)}...")
        self.progress.start()
        
        def analysis_thread():
            try:
                audio, sr = librosa.load(filepath, sr=self.sample_rate, mono=True)
                chunk_size = int(self.sample_rate * self.chunk_duration)
                
                for i in range(0, len(audio), chunk_size):
                    chunk = audio[i : i + chunk_size]
                    if len(chunk) < chunk_size: break
                    start_time = i / sr
                    self.process_audio_chunk(chunk, start_time)
                
                self.status_label.config(text="File analysis complete.")
            except Exception as e:
                messagebox.showerror("Analysis Error", f"Failed to analyze audio file: {e}")
                self.status_label.config(text="Analysis failed.")
            finally:
                self.progress.stop()
                self.root.after(0, self.update_results_display)

        threading.Thread(target=analysis_thread, daemon=True).start()

    def update_threshold(self, val):
        self.detection_threshold = float(val)
        self.threshold_label.config(text=f"{self.detection_threshold:.2f}")
        if not self.is_recording:
            self.update_results_display()

    def clear_results(self):
        self.detection_results.clear()
        self.update_results_display()

    def toggle_recording(self):
        if not self.is_recording: self.start_recording()
        else: self.stop_recording()

    def start_recording(self):
        dev_str = self.mic_var.get()
        if not dev_str:
            messagebox.showerror("No Microphone Selected", "Please select a microphone.")
            return
            
        dev_id = int(dev_str.split(":")[0])
        self.clear_results()
        self.is_recording = True
        self.record_button.config(text="Stop Detection", bg="#e74c3c")
        self.status_label.config(text="Live detection active...")
        self.upload_button.config(state='disabled')
        self.progress.start()
        
        chunk_size = int(self.sample_rate * self.chunk_duration)
        
        def audio_callback(indata, frames, time, status):
            if status: print(f"Audio callback status: {status}")
            if self.is_recording: self.audio_queue.put(indata.copy())
        
        try:
            self.stream = sd.InputStream(device=dev_id, channels=1, samplerate=self.sample_rate,
                                         blocksize=chunk_size, callback=audio_callback)
            self.stream.start()
            threading.Thread(target=self.process_queue_and_update, daemon=True).start()
        except Exception as e:
            messagebox.showerror("Stream Error", f"Could not start audio stream: {e}")
            self.stop_recording()

    def stop_recording(self):
        self.is_recording = False
        if hasattr(self, 'stream') and self.stream and self.stream.active:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception as e:
                print(f"Error stopping stream: {e}")
        
        with self.audio_queue.mutex:
            self.audio_queue.queue.clear()

        self.record_button.config(text="Start Live Detection", bg="#27ae60")
        self.upload_button.config(state='normal')
        self.status_label.config(text="Detection stopped.")
        self.progress.stop()

if __name__ == "__main__":
    root = tk.Tk()
    app = GunshotDetectorGUI(root)
    
    def on_closing():
        app.stop_recording()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()