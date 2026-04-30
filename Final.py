import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import sounddevice as sd
import librosa
import tensorflow as tf
import threading
import datetime
import os
import queue
import pickle
from scipy.signal import butter, filtfilt
import pywt
import time

NUM_MICS = 6
MIC_DISTANCE = 0.5
SOUND_SPEED = 343
NUM_ANGLES = 360

class GunshotDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Shastra - Gunshot Detection System with Radar")
        self.root.geometry("1600x900")
        self.root.configure(bg='#2c3e50')
        
        self.model = None
        self.scaler = None
        self.is_recording = False
        self.is_radar_active = False
        self.sample_rate = 44100
        self.chunk_duration = 1.0
        self.detection_threshold = 0.8
        self.audio_queue = queue.Queue()
        self.detection_results = []
        
        self.detected_angle = 0
        self.detection_confidence = 0.0
        self.lowcut = 300
        self.highcut = 5000
        
        angles = np.linspace(0, 2 * np.pi, NUM_MICS, endpoint=False)
        self.mic_positions = np.column_stack((np.cos(angles), np.sin(angles))) * MIC_DISTANCE
        self.weights = np.ones(NUM_MICS)
        
        self.setup_gui()
        self.load_model()
        self.get_audio_devices()
        
    def setup_gui(self):
        tk.Label(self.root, text="शस्त्र - SHASTRA - Gunshot Detection System with Radar",
                 font=("Arial", 20, "bold"), bg='#2c3e50', fg='white').pack(pady=10)
        cf = tk.Frame(self.root, bg='#34495e', bd=2, relief='ridge')
        cf.pack(fill='x', padx=10, pady=5)
        micf = tk.Frame(cf, bg='#34495e')
        micf.pack(fill='x', padx=10, pady=5)
        tk.Label(micf, text="Select Microphone:", font=("Arial", 12),
                 bg='#34495e', fg='white').pack(side='left')
        self.mic_var = tk.StringVar()
        self.mic_dropdown = ttk.Combobox(micf, textvariable=self.mic_var, width=40, state='readonly')
        self.mic_dropdown.pack(side='left', padx=10)
        bf = tk.Frame(cf, bg='#34495e')
        bf.pack(fill='x', padx=10, pady=5)
        self.record_button = tk.Button(bf, text="Start Recording",
                                       command=self.toggle_recording,
                                       bg='#27ae60', fg='white',
                                       font=("Arial", 12, "bold"),
                                       width=15, height=2)
        self.record_button.pack(side='left', padx=5)
        self.radar_button = tk.Button(bf, text="Start Radar Mode",
                                      command=self.toggle_radar,
                                      bg='#3498db', fg='white',
                                      font=("Arial", 12, "bold"),
                                      width=15, height=2)
        self.radar_button.pack(side='left', padx=5)
        self.upload_button = tk.Button(bf, text="Upload Audio File",
                                       command=self.upload_audio_file,
                                       bg='#9b59b6', fg='white',
                                       font=("Arial", 12, "bold"),
                                       width=15, height=2)
        self.upload_button.pack(side='left', padx=5)
        self.clear_button = tk.Button(bf, text="Clear Results",
                                      command=self.clear_results,
                                      bg='#e74c3c', fg='white',
                                      font=("Arial", 12, "bold"),
                                      width=15, height=2)
        self.clear_button.pack(side='left', padx=5)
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
        sf = tk.Frame(self.root, bg='#34495e', bd=2, relief='ridge')
        sf.pack(fill='x', padx=10, pady=5)
        self.status_label = tk.Label(sf, text="Ready – load model and select mic",
                                     font=("Arial", 12), bg='#34495e', fg='white')
        self.status_label.pack(pady=5)
        self.progress = ttk.Progressbar(sf, mode='indeterminate')
        self.progress.pack(fill='x', padx=10, pady=5)
        cf2 = tk.Frame(self.root, bg='#2c3e50')
        cf2.pack(fill='both', expand=True, padx=10, pady=5)
        left_panel = tk.Frame(cf2, bg='#34495e', bd=2, relief='ridge')
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 5))
        self.notebook = ttk.Notebook(left_panel)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        timeline_frame = tk.Frame(self.notebook, bg='#34495e')
        self.notebook.add(timeline_frame, text="📊 Detection Timeline")
        self.setup_timeline_tab(timeline_frame)
        radar_frame = tk.Frame(self.notebook, bg='#34495e')
        self.notebook.add(radar_frame, text="📡 Radar View")
        self.setup_radar_tab(radar_frame)
        rf = tk.Frame(cf2, bg='#34495e', bd=2, relief='ridge', width=300)
        rf.pack(side='right', fill='y', padx=(5, 0))
        rf.pack_propagate(False)
        tk.Label(rf, text="Detection Results",
                 font=("Arial", 14, "bold"), bg='#34495e', fg='white').pack(pady=5)
        resf = tk.Frame(rf, bg='#34495e')
        resf.pack(fill='both', expand=True, padx=10, pady=5)
        self.results_listbox = tk.Listbox(resf, font=("Arial", 10),
                                          bg='#ecf0f1', fg='#2c3e50')
        sb = tk.Scrollbar(resf, orient='vertical', command=self.results_listbox.yview)
        self.results_listbox.configure(yscrollcommand=sb.set)
        self.results_listbox.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        sf2 = tk.Frame(rf, bg='#34495e')
        sf2.pack(fill='x', padx=10, pady=5)
        self.summary_label = tk.Label(sf2, text="Total Detections: 0",
                                      font=("Arial", 12, "bold"),
                                      bg='#34495e', fg='white')
        self.summary_label.pack()
    
    def setup_timeline_tab(self, frame):
        tk.Label(frame, text="Detection Timeline",
                 font=("Arial", 14, "bold"), bg='#34495e', fg='white').pack(pady=5)
        self.fig, self.ax = plt.subplots(figsize=(10, 6), facecolor='#34495e')
        self.ax.set_facecolor('#2c3e50')
        self.ax.set_xlabel('Time (s)', color='white')
        self.ax.set_ylabel('Confidence', color='white')
        self.ax.tick_params(colors='white')
        self.ax.grid(True, alpha=0.3)
        self.canvas = FigureCanvasTkAgg(self.fig, frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=5, pady=5)

    # --- RADAR TAB (simple view, classic) ---
    def setup_radar_tab(self, frame):
        import matplotlib.patches as patches

        radar_info_frame = tk.Frame(frame, bg='#34495e')
        radar_info_frame.pack(fill='x', pady=10)
        
        self.angle_label = tk.Label(radar_info_frame, text="Detected Direction: 0°",
                                   font=("Courier New", 14, "bold"),
                                   fg='#00FF00', bg='#34495e')
        self.angle_label.pack(side='left', padx=20)

        self.confidence_label = tk.Label(radar_info_frame, text="Gunshot Confidence: 0.0000",
                                         font=("Courier New", 14, "bold"),
                                         fg='#00FF00', bg='#34495e')
        self.confidence_label.pack(side='right', padx=20)

        self.radar_fig = Figure(figsize=(8, 8), facecolor='#34495e')
        self.radar_ax = self.radar_fig.add_subplot(111)
        self.radar_ax.set_facecolor('#112611')
        self.radar_ax.set_aspect('equal')
        self.radar_ax.set_xlim(-1, 1)
        self.radar_ax.set_ylim(-1, 1)
        self.radar_ax.axis('off')

        # Draw grid lines & circles
        for r in np.linspace(0.25, 1, 4):
            self.radar_ax.add_patch(plt.Circle((0, 0), r, fill=False, color='#66FF66', lw=1, alpha=0.6))
        ticks = np.linspace(-1, 1, 5)
        for v in ticks:
            self.radar_ax.axhline(v, color='#33FF33', lw=0.7, alpha=0.4)
            self.radar_ax.axvline(v, color='#33FF33', lw=0.7, alpha=0.4)

        # Sweeping line
        self.sweep_line, = self.radar_ax.plot([], [], color='#A1FFA1', lw=4, alpha=0.7)
        # Red detection dot (for angle)
        self.detection_dot, = self.radar_ax.plot([], [], 'ro', markersize=15, alpha=0.8)

        self.radar_canvas = FigureCanvasTkAgg(self.radar_fig, frame)
        self.radar_canvas.draw()
        self.radar_canvas.get_tk_widget().pack(fill='both', expand=True)

        # Demo slider for angle (remove for live/prod if desired)
        demo_slider = tk.Scale(frame, from_=0, to=359, orient='horizontal', label="Angle (Demo)", length=400,
                               bg='#34495e', fg='white', highlightthickness=0, command=lambda v:self.update_simple_radar(float(v)))
        demo_slider.set(0)
        demo_slider.pack()
        self.current_sweep = 0  # for sweep animation
        self.animate_simple_radar()

    def update_simple_radar(self, angle):
        # Detection dot at angle (degrees, on rim)
        rad = np.deg2rad(angle)
        self.detection_dot.set_data([np.cos(rad)], [np.sin(rad)])
        self.angle_label.config(text=f"Detected Direction: {int(angle)}°")
        self.radar_canvas.draw()

    def animate_simple_radar(self):
        sweep_rad = np.deg2rad(self.current_sweep)
        self.sweep_line.set_data([0, np.cos(sweep_rad)], [0, np.sin(sweep_rad)])
        self.radar_canvas.draw()
        self.current_sweep = (self.current_sweep + 2) % 360
        self.root.after(20, self.animate_simple_radar)

    # ... [REMAINDER OF YOUR CODE - all methods unchanged from your last version]
    def bandpass_filter(self, data, lowcut, highcut, fs, order=5):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return filtfilt(b, a, data)
        
    def wavelet_denoising(self, data, wavelet='haar', level=4):
        coeffs = pywt.wavedec(data, wavelet, level=level)
        threshold = np.sqrt(2 * np.log(len(data)))
        coeffs[1:] = [pywt.threshold(i, threshold, mode='soft') for i in coeffs[1:]]
        return pywt.waverec(coeffs, wavelet)
        
    def noise_reduction_radar(self, data):
        denoised_data = self.wavelet_denoising(data)
        filtered_data = self.bandpass_filter(denoised_data, self.lowcut, self.highcut, self.sample_rate)
        return filtered_data
        
    def simulate_microphone_array(self, recorded_sound):
        sensitivities = np.ones(NUM_MICS)
        max_delay = int(np.max(np.linalg.norm(self.mic_positions, axis=1)) / SOUND_SPEED * self.sample_rate)
        output_length = len(recorded_sound) + max_delay
        recordings = np.zeros((NUM_MICS, output_length))
        for i, (mic_pos, sensitivity) in enumerate(zip(self.mic_positions, sensitivities)):
            delay_samples = int(np.linalg.norm(mic_pos) / SOUND_SPEED * self.sample_rate)
            attenuated_signal = self.noise_reduction_radar(recorded_sound) / (sensitivity ** 2)
            recordings[i, delay_samples:delay_samples + len(recorded_sound)] = attenuated_signal
        return recordings, sensitivities
        
    def weighted_delay_and_sum(self, recordings, weights):
        angle_range = np.linspace(0, 2 * np.pi, NUM_ANGLES)
        beamformed_signals = np.zeros(NUM_ANGLES)
        for i, angle in enumerate(angle_range):
            delays = np.dot(self.mic_positions, [np.cos(angle), np.sin(angle)]) / SOUND_SPEED * self.sample_rate
            aligned_signals = np.sum([np.roll(recordings[j], int(round(delays[j]))) * weights[j]
                                     for j in range(NUM_MICS)], axis=0)
            beamformed_signals[i] = np.max(np.abs(aligned_signals))
        best_angle_index = np.argmax(beamformed_signals)
        best_angle = angle_range[best_angle_index] * 180 / np.pi
        return best_angle, beamformed_signals
        
    def detect_gunshot_simple(self, audio_data):
        try:
            rms = np.sqrt(np.mean(audio_data**2))
            peak_to_rms = np.max(np.abs(audio_data)) / (rms + 1e-10)
            fft = np.fft.fft(audio_data)
            magnitude = np.abs(fft)
            freqs = np.fft.fftfreq(len(audio_data), 1/self.sample_rate)
            spectral_centroid = np.sum(freqs[:len(freqs)//2] * magnitude[:len(magnitude)//2]) / (np.sum(magnitude[:len(magnitude)//2]) + 1e-10)
            energy_score = min(rms * 10, 1.0)
            impulse_score = min(peak_to_rms / 20, 1.0)
            frequency_score = 1.0 if 1000 < spectral_centroid < 4000 else 0.5
            confidence = (energy_score + impulse_score + frequency_score) / 3
            return confidence
        except Exception as e:
            print(f"Detection error: {e}")
            return 0.0
    # ... [keep your other functions unchanged below here!]
    def radar_detection_loop(self): # UNCHANGED
        while self.is_radar_active:
            try:
                if self.mic_var.get():
                    device_id = int(self.mic_var.get().split(':')[0])
                    audio_data = sd.rec(int(1 * self.sample_rate), 
                                        samplerate=self.sample_rate, 
                                        channels=1, 
                                        device=device_id,
                                        dtype='float32')
                    sd.wait()
                    audio_flat = audio_data.flatten()
                    confidence = self.detect_gunshot_simple(audio_flat)
                    recordings, _ = self.simulate_microphone_array(audio_flat)
                    angle, _ = self.weighted_delay_and_sum(recordings, self.weights)
                    self.root.after(0, lambda: self.update_simple_radar(angle))
            except Exception as e:
                print(f"Radar detection error: {e}")
            time.sleep(0.5)
    
    def toggle_radar(self):
        if not self.is_radar_active:
            if not self.mic_var.get():
                messagebox.showerror("No Microphone", "Please select a microphone first")
                return
            self.is_radar_active = True
            self.radar_button.config(text="Stop Radar", bg='#e74c3c')
            self.notebook.select(1)
            threading.Thread(target=self.radar_detection_loop, daemon=True).start()
        else:
            self.is_radar_active = False
            self.radar_button.config(text="Start Radar Mode", bg='#3498db')
            self.notebook.select(0)
    #... [unchanged code for audio pipeline, model load, etc]

    def get_audio_devices(self):
        try:
            devs = sd.query_devices()
            inputs = [f"{i}: {d['name']}" for i,d in enumerate(devs) if d['max_input_channels']>0]
            self.mic_dropdown['values'] = inputs
            if inputs: self.mic_dropdown.set(inputs[0])
        except Exception as e:
            messagebox.showerror("Error", f"Mic list failed: {e}")
    
    def load_model(self):
        self.status_label.config(text="Loading model...")
        base = os.path.dirname(__file__)
        mpath = os.path.join(base,'model','gunshot_classifier.keras')
        if os.path.exists(mpath):
            self.model = tf.keras.models.load_model(mpath)
            self.status_label.config(text="TF model loaded")
            return
        pmp = os.path.join(base,'saved_model.pkl')
        psp = os.path.join(base,'saved_scaler.pkl')
        if os.path.exists(pmp) and os.path.exists(psp):
            with open(pmp,'rb') as f: self.model = pickle.load(f)
            with open(psp,'rb') as f: self.scaler = pickle.load(f)
            self.status_label.config(text="SKLearn model loaded")
            return
        messagebox.showwarning("Model Missing", "No trained model found. Using demo mode.")
        self.model = "dummy"
        self.status_label.config(text="Demo mode - no trained model")

    def extract_features(self, audio, sr):
        try:
            mfccs = librosa.feature.mfcc(y=audio, sr=sr,
                                         n_mfcc=13, n_fft=2048, hop_length=512)
            return np.mean(mfccs.T, axis=0)
        except:
            return None
    
    def predict_gunshot(self, feats):
        if self.model is None or self.model == "dummy":
            return min(np.mean(np.abs(feats)), 1.0) if feats is not None else 0.0
        x = feats.reshape(1, -1)
        if hasattr(self.model, "predict_proba"):
            if self.scaler is not None:
                x = self.scaler.transform(x)
            p = self.model.predict_proba(x)[0]
            return float(p[1] if len(p) > 1 else p[0])
        return float(self.model.predict(x, verbose=0)[0][0])

    def process_audio_chunk(self, audio_chunk, start_time):
        audio_flat = audio_chunk.flatten()
        if np.max(np.abs(audio_flat)) < 0.01:
            return
        features = self.extract_features(audio_flat, self.sample_rate)
        if features is None:
            return
        confidence = self.predict_gunshot(features)
        rms_energy = np.sqrt(np.mean(audio_flat**2))
        peak_amplitude = np.max(np.abs(audio_flat))
        peak_to_rms_ratio = peak_amplitude / (rms_energy + 1e-6)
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
        if self.model is None and self.model != "dummy":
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
                self.status_label.config(text=f"File analysis done - {len(self.detection_results)} detections"),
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
        if self.is_radar_active:
            self.is_radar_active = False
        self.root.destroy()

def main():
    root = tk.Tk()
    app = GunshotDetectorGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()
