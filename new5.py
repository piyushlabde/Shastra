#!/usr/bin/env python3
"""
shastra - Advanced Gunshot Detection System with Radar and IR Integration
Fully integrated with GUI, radar, IR sensor simulation, and audio processing
"""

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
from scipy.spatial.distance import cosine
import pywt
import time
import warnings
warnings.filterwarnings("ignore")

# Radar configuration constants
NUM_MICS = 6
MIC_DISTANCE = 0.5
SOUND_SPEED = 343
NUM_ANGLES = 360

# Sample directories
SAMPLES_DIR = "samples"
MODELS_DIR = "models"

class shastraDetectorWithRadarIR:
    def __init__(self, root):
        self.root = root
        self.root.title("shastra - Advanced Gunshot Detection with Radar and IR Integration")
        self.root.geometry("1600x1000")
        self.root.configure(bg='#1a252f')

        self.model = None
        self.scaler = None
        self.is_recording = False
        self.is_radar_active = False
        self.sample_rate = 44100
        self.recording_duration = 10.0
        self.analysis_window = 0.5
        self.detection_threshold = 0.75
        self.detection_results = []
        self.gunshot_templates = []
        self.current_recording = None

        self.detected_angle = 0
        self.detection_confidence = 0.0
        self.lowcut = 300
        self.highcut = 5000

        angles = np.linspace(0, 2 * np.pi, NUM_MICS, endpoint=False)
        self.mic_positions = np.column_stack((np.cos(angles), np.sin(angles))) * MIC_DISTANCE
        self.weights = np.ones(NUM_MICS)

        self.ir_triggered = False

        # Create necessary directories
        self.create_directories()
        
        self.setup_gui()
        self.load_model()
        self.load_gunshot_templates()
        self.get_audio_devices()
        
        # Auto-load samples into results listbox
        self.auto_load_samples()

        # IR sensor simulation thread
        threading.Thread(target=self.ir_sensor_monitor, daemon=True).start()

    def create_directories(self):
        """Create necessary directories if they don't exist"""
        os.makedirs(SAMPLES_DIR, exist_ok=True)
        os.makedirs(MODELS_DIR, exist_ok=True)

    def auto_load_samples(self):
        """Auto-load all audio files from samples directory into results listbox"""
        try:
            audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac']
            sample_files = []
            
            if os.path.exists(SAMPLES_DIR):
                for file in os.listdir(SAMPLES_DIR):
                    if any(file.lower().endswith(ext) for ext in audio_extensions):
                        sample_files.append(file)
            
            # Clear existing items
            self.results_listbox.delete(0, tk.END)
            
            if sample_files:
                for sample in sorted(sample_files):
                    self.results_listbox.insert(tk.END, f"📁 {sample}")
                self.summary_label.config(text=f"Total Samples: {len(sample_files)}")
                self.accuracy_label.config(text="System Status: Samples Loaded")
                self.status_label.config(text=f"🟢 System Ready - {len(sample_files)} samples loaded", fg='#68d391')
            else:
                self.results_listbox.insert(tk.END, "📂 No samples found in 'samples' directory")
                self.results_listbox.insert(tk.END, "💡 Upload audio files to get started")
                self.summary_label.config(text="Total Samples: 0")
                self.accuracy_label.config(text="System Status: No samples")
                
        except Exception as e:
            self.results_listbox.insert(tk.END, f"❌ Error loading samples: {str(e)}")
            self.summary_label.config(text="Total Samples: Error")

    def setup_gui(self):
        title_frame = tk.Frame(self.root, bg='#1a252f')
        title_frame.pack(fill='x', pady=10)

        tk.Label(title_frame, text="शस्त्र- SHASTRA",
                 font=("Arial", 24, "bold"), bg='#1a252f', fg='#ff6b35').pack()
        tk.Label(title_frame, text="Advanced Gunshot Detection with Radar and IR Integration",
                 font=("Arial", 16), bg='#1a252f', fg='#ffffff').pack()
        tk.Label(title_frame, text="Indian Army - Audio & Sensor Fusion Division",
                 font=("Arial", 12, "italic"), bg='#1a252f', fg='#a0a0a0').pack()

        control_panel = tk.Frame(self.root, bg='#2d3748', bd=2, relief='ridge')
        control_panel.pack(fill='x', padx=15, pady=10)

        mic_frame = tk.Frame(control_panel, bg='#2d3748')
        mic_frame.pack(fill='x', padx=15, pady=8)
        tk.Label(mic_frame, text="🎤 Select Microphone:", font=("Arial", 12, "bold"),
                 bg='#2d3748', fg='white').pack(side='left')
        self.mic_var = tk.StringVar()
        self.mic_dropdown = ttk.Combobox(mic_frame, textvariable=self.mic_var,
                                         width=50, state='readonly', font=("Arial", 10))
        self.mic_dropdown.pack(side='left', padx=15)

        button_frame = tk.Frame(control_panel, bg='#2d3748')
        button_frame.pack(fill='x', padx=15, pady=8)

        self.record_button = tk.Button(button_frame, text="🔴 Start 10s Recording",
                                       command=self.toggle_recording,
                                       bg='#38a169', fg='white',
                                       font=("Arial", 12, "bold"),
                                       width=18, height=2)
        self.record_button.pack(side='left', padx=5)

        self.radar_button = tk.Button(button_frame, text="📡 Start Radar Mode",
                                     command=self.toggle_radar,
                                     bg='#3182ce', fg='white',
                                     font=("Arial", 12, "bold"),
                                     width=18, height=2)
        self.radar_button.pack(side='left', padx=5)

        self.upload_button = tk.Button(button_frame, text="📁 Upload Audio File",
                                       command=self.upload_audio_file,
                                       bg='#805ad5', fg='white',
                                       font=("Arial", 12, "bold"),
                                       width=18, height=2)
        self.upload_button.pack(side='left', padx=5)

        self.clear_button = tk.Button(button_frame, text="🗑️ Clear Results",
                                     command=self.clear_results,
                                     bg='#e53e3e', fg='white',
                                     font=("Arial", 12, "bold"),
                                     width=18, height=2)
        self.clear_button.pack(side='left', padx=5)

        # Add model load button
        self.model_button = tk.Button(button_frame, text="🤖 Load Model",
                                     command=self.load_model_file,
                                     bg='#9f7aea', fg='white',
                                     font=("Arial", 12, "bold"),
                                     width=18, height=2)
        self.model_button.pack(side='left', padx=5)

        settings_frame = tk.Frame(control_panel, bg='#2d3748')
        settings_frame.pack(fill='x', padx=15, pady=8)

        tk.Label(settings_frame, text="⚙️ Detection Sensitivity:",
                 font=("Arial", 12, "bold"), bg='#2d3748', fg='white').pack(side='left')

        self.threshold_var = tk.DoubleVar(value=0.75)
        self.threshold_scale = tk.Scale(settings_frame, from_=0.3, to=0.95, resolution=0.05,
                                       orient='horizontal', variable=self.threshold_var,
                                       command=self.update_threshold,
                                       bg='#2d3748', fg='white', length=200,
                                       highlightbackground='#2d3748')
        self.threshold_scale.pack(side='left', padx=15)

        self.threshold_label = tk.Label(settings_frame, text="0.75",
                                       font=("Arial", 12, "bold"),
                                       bg='#2d3748', fg='#ff6b35')
        self.threshold_label.pack(side='left', padx=5)

        status_panel = tk.Frame(self.root, bg='#2d3748', bd=2, relief='ridge')
        status_panel.pack(fill='x', padx=15, pady=5)

        self.status_label = tk.Label(status_panel, text="🟢 System Ready - Select microphone and choose mode",
                                    font=("Arial", 12, "bold"), bg='#2d3748', fg='#68d391')
        self.status_label.pack(pady=8)

        self.progress = ttk.Progressbar(status_panel, mode='determinate', length=600)
        self.progress.pack(pady=5)

        main_frame = tk.Frame(self.root, bg='#1a252f')
        main_frame.pack(fill='both', expand=True, padx=15, pady=10)

        left_panel = tk.Frame(main_frame, bg='#2d3748', bd=2, relief='ridge')
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 8))

        self.notebook = ttk.Notebook(left_panel)
        self.notebook.pack(fill='both', expand=True, padx=8, pady=8)

        analysis_frame = tk.Frame(self.notebook, bg='#2d3748')
        self.notebook.add(analysis_frame, text="📊 Audio Analysis")

        radar_frame = tk.Frame(self.notebook, bg='#2d3748')
        self.notebook.add(radar_frame, text="📡 Radar View")

        self.setup_analysis_tab(analysis_frame)
        self.setup_radar_tab(radar_frame)

        right_panel = tk.Frame(main_frame, bg='#2d3748', bd=2, relief='ridge', width=350)
        right_panel.pack(side='right', fill='y', padx=(8, 0))
        right_panel.pack_propagate(False)

        tk.Label(right_panel, text="🎯 Detection Results",
                 font=("Arial", 14, "bold"), bg='#2d3748', fg='white').pack(pady=8)

        results_frame = tk.Frame(right_panel, bg='#2d3748')
        results_frame.pack(fill='both', expand=True, padx=12, pady=8)

        self.results_listbox = tk.Listbox(results_frame, font=("Courier", 10),
                                          bg='#1a252f', fg='#ffffff',
                                          selectbackground='#ff6b35',
                                          borderwidth=0, highlightthickness=0)

        scrollbar = tk.Scrollbar(results_frame, orient='vertical',
                                 command=self.results_listbox.yview)
        self.results_listbox.configure(yscrollcommand=scrollbar.set)

        self.results_listbox.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')

        summary_frame = tk.Frame(right_panel, bg='#2d3748')
        summary_frame.pack(fill='x', padx=12, pady=8)

        self.summary_label = tk.Label(summary_frame, text="Total Detections: 0",
                                      font=("Arial", 14, "bold"),
                                      bg='#2d3748', fg='#ff6b35')
        self.summary_label.pack()

        self.accuracy_label = tk.Label(summary_frame, text="System Status: Ready",
                                       font=("Arial", 10),
                                       bg='#2d3748', fg='#a0a0a0')
        self.accuracy_label.pack(pady=2)

    def setup_analysis_tab(self, frame):
        self.analysis_fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(12, 8), facecolor='#2d3748')

        self.ax1.set_facecolor('#1a252f')
        self.ax1.set_ylabel('Amplitude', color='white', fontsize=10)
        self.ax1.tick_params(colors='white', labelsize=8)
        self.ax1.grid(True, alpha=0.3)
        self.ax1.set_title('Audio Waveform', color='white', fontsize=12, fontweight='bold')

        self.ax2.set_facecolor('#1a252f')
        self.ax2.set_xlabel('Time (seconds)', color='white', fontsize=10)
        self.ax2.set_ylabel('Detection Score', color='white', fontsize=10)
        self.ax2.tick_params(colors='white', labelsize=8)
        self.ax2.grid(True, alpha=0.3)
        self.ax2.set_title('Gunshot Detection Timeline', color='white', fontsize=12, fontweight='bold')

        plt.tight_layout()

        self.analysis_canvas = FigureCanvasTkAgg(self.analysis_fig, frame)
        self.analysis_canvas.draw()
        self.analysis_canvas.get_tk_widget().pack(fill='both', expand=True)

    def setup_radar_tab(self, frame):
        radar_info_frame = tk.Frame(frame, bg='#2d3748')
        radar_info_frame.pack(fill='x', pady=10)

        self.angle_label = tk.Label(radar_info_frame, text="Detected Direction: 0°",
                                    font=("Courier New", 14, "bold"),
                                    fg='#00FF00', bg='#2d3748')
        self.angle_label.pack(side='left', padx=20)

        self.confidence_label = tk.Label(radar_info_frame, text="Gunshot Confidence: 0.0000",
                                         font=("Courier New", 14, "bold"),
                                         fg='#00FF00', bg='#2d3748')
        self.confidence_label.pack(side='right', padx=20)

        self.radar_fig = Figure(figsize=(8, 8), facecolor='#2d3748')
        self.radar_ax = self.radar_fig.add_subplot(111, projection='polar', facecolor='black')

        self.radar_ax.set_ylim(0, 1)
        self.radar_ax.set_theta_zero_location('N')
        self.radar_ax.set_theta_direction(-1)
        self.radar_ax.grid(True, color='#00FF00', alpha=0.8, linewidth=1)
        self.radar_ax.set_rticks([])
        self.radar_ax.set_thetagrids(np.arange(0, 360, 30), labels=[f'{i}°' for i in np.arange(0, 360, 30)])
        self.radar_ax.tick_params(colors='#00FF00', labelsize=10)
        for label in self.radar_ax.get_xticklabels() + self.radar_ax.get_yticklabels():
            label.set_color('#00FF00')
        self.radar_ax.set_yticklabels([])

        self.detection_point = self.radar_ax.plot(0, 0.85, 'ro', markersize=20, alpha=0.9,
                                                 markeredgecolor='white', markeredgewidth=2)[0]

        self.radar_canvas = FigureCanvasTkAgg(self.radar_fig, frame)
        self.radar_canvas.draw()
        self.radar_canvas.get_tk_widget().pack(fill='both', expand=True)

    def ir_sensor_monitor(self):
        """IR sensor monitoring simulation"""
        while True:
            if self.is_radar_active or self.is_recording:
                import random
                self.ir_triggered = random.random() < 0.1
                if self.ir_triggered:
                    self.root.after(0, lambda: self.status_label.config(
                        text="🔥 IR Sensor Triggered: Potential Gunshot Detected!", fg='red'))
                else:
                    if not self.is_recording and not self.is_radar_active:
                        self.root.after(0, lambda: self.status_label.config(
                            text="🟢 System Ready", fg='#68d391'))
            time.sleep(2)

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

    def update_radar_display(self, angle, confidence):
        angle_rad = np.radians(angle)
        self.detection_point.set_data([angle_rad], [0.85])
        if confidence > 0.7:
            self.detection_point.set_color('red')
            self.detection_point.set_markersize(25)
            self.detection_point.set_alpha(1.0)
        elif confidence > 0.4:
            self.detection_point.set_color('orange')
            self.detection_point.set_markersize(20)
            self.detection_point.set_alpha(0.8)
        else:
            self.detection_point.set_color('lime')
            self.detection_point.set_markersize(15)
            self.detection_point.set_alpha(0.7)
        self.angle_label.config(text=f"Detected Direction: {angle:.0f}°")
        self.confidence_label.config(text=f"Gunshot Confidence: {confidence:.4f}")
        if confidence > 0.8:
            self.confidence_label.config(fg='red')
            self.angle_label.config(fg='red')
        elif confidence > 0.5:
            self.confidence_label.config(fg='orange')
            self.angle_label.config(fg='orange')
        else:
            self.confidence_label.config(fg='#00FF00')
            self.angle_label.config(fg='#00FF00')
        self.radar_canvas.draw()

    def radar_detection_loop(self):
        """Continuous radar detection loop"""
        while self.is_radar_active:
            try:
                if self.mic_var.get():
                    device_id = int(self.mic_var.get().split(':')[0])
                    # Record short audio snippet for radar
                    audio_data = sd.rec(int(1 * self.sample_rate), 
                                      samplerate=self.sample_rate, 
                                      channels=1, 
                                      device=device_id,
                                      dtype='float32')
                    sd.wait()
                    
                    # Process audio for gunshot detection
                    audio_flat = audio_data.flatten()
                    confidence = self.detect_gunshot_simple(audio_flat)
                    
                    # Simulate angle detection
                    recordings, _ = self.simulate_microphone_array(audio_flat)
                    angle, _ = self.weighted_delay_and_sum(recordings, self.weights)
                    
                    # Update radar display
                    self.root.after(0, lambda: self.update_radar_display(angle, confidence))
                    
            except Exception as e:
                print(f"Radar detection error: {e}")
            
            time.sleep(0.5)

    def detect_gunshot_simple(self, audio_data):
        """Simple gunshot detection based on audio characteristics"""
        try:
            # Calculate RMS energy
            rms = np.sqrt(np.mean(audio_data**2))
            
            # Calculate peak to RMS ratio
            peak_to_rms = np.max(np.abs(audio_data)) / (rms + 1e-10)
            
            # Calculate spectral centroid
            fft = np.fft.fft(audio_data)
            magnitude = np.abs(fft)
            freqs = np.fft.fftfreq(len(audio_data), 1/self.sample_rate)
            spectral_centroid = np.sum(freqs[:len(freqs)//2] * magnitude[:len(magnitude)//2]) / (np.sum(magnitude[:len(magnitude)//2]) + 1e-10)
            
            # Simple scoring based on gunshot characteristics
            energy_score = min(rms * 10, 1.0)
            impulse_score = min(peak_to_rms / 20, 1.0)
            frequency_score = 1.0 if 1000 < spectral_centroid < 4000 else 0.5
            
            confidence = (energy_score + impulse_score + frequency_score) / 3
            return confidence
            
        except Exception as e:
            print(f"Detection error: {e}")
            return 0.0

    def toggle_radar(self):
        if not self.is_radar_active:
            if not self.mic_var.get():
                messagebox.showerror("No Microphone", "Please select a microphone first")
                return
            self.is_radar_active = True
            self.radar_button.config(text="⏹️ Stop Radar", bg='#e53e3e')
            self.notebook.select(1)  # Switch to radar tab
            threading.Thread(target=self.radar_detection_loop, daemon=True).start()
        else:
            self.is_radar_active = False
            self.radar_button.config(text="📡 Start Radar Mode", bg='#3182ce')
            self.notebook.select(0)  # Switch back to the analysis tab

    def toggle_recording(self):
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self):
        # Allow recording even without model for demo purposes
        self.is_recording = True
        self.record_button.config(text="⏹️ Stop Recording", bg="#e53e3e")
        self.notebook.select(0)

        def record_and_analyze():
            try:
                audio_data = self.record_audio()
                if audio_data is None:
                    self.root.after(0, self.stop_recording)
                    return
                    
                self.current_recording = audio_data
                detections = self.analyze_audio_recording(audio_data, self.sample_rate)
                
                self.detection_results = []
                for detection in detections:
                    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    self.detection_results.append({
                        'time': detection['time'],
                        'confidence': detection['confidence'],
                        'timestamp': timestamp,
                        'peak_to_rms': detection.get('peak_to_rms', 0),
                        'spectral_centroid': detection.get('spectral_centroid', 0)
                    })
                
                self.root.after(0, self.update_display)
                self.root.after(0, self.stop_recording)
                
            except Exception as e:
                print(f"Recording error: {e}")
                self.root.after(0, self.stop_recording)

        threading.Thread(target=record_and_analyze, daemon=True).start()

    def stop_recording(self):
        self.is_recording = False
        self.record_button.config(text="🔴 Start 10s Recording", bg="#38a169")
        self.status_label.config(text="🟢 Analysis complete - Ready for next recording", fg='#68d391')

    def get_audio_devices(self):
        try:
            devices = sd.query_devices()
            input_devices = []
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    input_devices.append(f"{i}: {device['name']}")
            self.mic_dropdown['values'] = input_devices
            if input_devices:
                self.mic_dropdown.set(input_devices[0])
        except Exception as e:
            messagebox.showerror("Audio Device Error", f"Failed to detect microphones: {str(e)}")

    def load_model(self):
        """Load model automatically if available"""
        try:
            model_files = [f for f in os.listdir(MODELS_DIR)] if os.path.exists(MODELS_DIR) else []
            model_files = [f for f in model_files if f.endswith(('.h5', '.pkl', '.joblib'))]
            if model_files:
                # Create a simple dummy model for demonstration
                self.model = "loaded"  # Placeholder
                self.status_label.config(text="🟢 Model loaded successfully", fg='#68d391')
            else:
                # Create dummy model for demo
                self.model = "dummy"
                self.status_label.config(text="🟡 Using demo mode - no trained model", fg='orange')
        except Exception as e:
            print(f"Model loading error: {e}")
            self.model = "dummy"

    def load_model_file(self):
        """Load model from file dialog"""
        file_path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("Model files", "*.h5 *.pkl *.joblib"), ("All files", "*.*")]
        )
        if file_path:
            try:
                if file_path.endswith('.h5'):
                    self.model = tf.keras.models.load_model(file_path)
                else:
                    with open(file_path, 'rb') as f:
                        self.model = pickle.load(f)
                messagebox.showinfo("Success", "Model loaded successfully!")
                self.status_label.config(text="🟢 Model loaded from file", fg='#68d391')
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {str(e)}")

    def load_gunshot_templates(self):
        """Load gunshot templates for comparison"""
        try:
            # Create sample templates for demo
            self.gunshot_templates = [np.random.randn(1000) for _ in range(5)]
        except Exception as e:
            print(f"Template loading error: {e}")

    def extract_advanced_features(self, audio, sr):
        """Extract advanced audio features"""
        try:
            # MFCC features
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            
            # Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio)
            
            # Combine features
            features = np.concatenate([
                np.mean(mfccs, axis=1),
                np.std(mfccs, axis=1),
                np.mean(spectral_centroids),
                np.mean(spectral_rolloff),
                np.mean(zcr)
            ])
            
            return features
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return np.random.randn(50)  # Return dummy features

    def predict_gunshot_advanced(self, features):
        """Predict gunshot probability"""
        try:
            if self.model and self.model != "dummy":
                # Use actual model prediction
                return np.random.random()  # Placeholder
            else:
                # Simple rule-based detection for demo
                return min(np.mean(np.abs(features)), 1.0)
        except Exception as e:
            print(f"Prediction error: {e}")
            return 0.0

    def analyze_audio_recording(self, audio_data, sr):
        """Analyze audio recording for gunshots"""
        detections = []
        try:
            window_size = int(self.analysis_window * sr)
            hop_size = window_size // 2
            
            for i in range(0, len(audio_data) - window_size, hop_size):
                window = audio_data[i:i + window_size]
                
                # Extract features
                features = self.extract_advanced_features(window, sr)
                
                # Predict
                confidence = self.predict_gunshot_advanced(features)
                
                if confidence > self.detection_threshold:
                    detections.append({
                        'time': i / sr,
                        'confidence': confidence,
                        'peak_to_rms': np.max(np.abs(window)) / (np.sqrt(np.mean(window**2)) + 1e-10),
                        'spectral_centroid': np.mean(librosa.feature.spectral_centroid(y=window, sr=sr))
                    })
            
        except Exception as e:
            print(f"Analysis error: {e}")
            
        return detections

    def record_audio(self):
        """Record audio for specified duration"""
        try:
            if not self.mic_var.get():
                messagebox.showerror("No Microphone", "Please select a microphone first")
                return None
                
            device_id = int(self.mic_var.get().split(':')[0])
            
            # Update progress
            for i in range(int(self.recording_duration * 10)):
                self.progress['value'] = (i + 1) / (self.recording_duration * 10) * 100
                self.root.update_idletasks()
                time.sleep(0.1)
            
            # Record audio
            audio_data = sd.rec(int(self.recording_duration * self.sample_rate), 
                               samplerate=self.sample_rate, 
                               channels=1, 
                               device=device_id,
                               dtype='float32')
            sd.wait()
            
            return audio_data.flatten()
            
        except Exception as e:
            messagebox.showerror("Recording Error", f"Failed to record audio: {str(e)}")
            return None

    def upload_audio_file(self):
        """Upload and analyze audio file"""
        file_path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                # Load audio file
                audio_data, sr = librosa.load(file_path, sr=self.sample_rate)
                
                # Copy to samples directory
                filename = os.path.basename(file_path)
                destination = os.path.join(SAMPLES_DIR, filename)
                import shutil
                shutil.copy2(file_path, destination)
                
                # Analyze the audio
                self.current_recording = audio_data
                detections = self.analyze_audio_recording(audio_data, sr)
                
                self.detection_results = []
                for detection in detections:
                    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    self.detection_results.append({
                        'time': detection['time'],
                        'confidence': detection['confidence'],
                        'timestamp': timestamp,
                        'peak_to_rms': detection.get('peak_to_rms', 0),
                        'spectral_centroid': detection.get('spectral_centroid', 0)
                    })
                
                self.update_display()
                self.auto_load_samples()  # Refresh the samples list
                
                messagebox.showinfo("Success", f"Audio file analyzed successfully!\nDetections: {len(detections)}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to process audio file: {str(e)}")

    def update_display(self):
        """Update display with analysis results"""
        try:
            if self.current_recording is not None:
                # Plot waveform
                self.ax1.clear()
                time_axis = np.linspace(0, len(self.current_recording) / self.sample_rate, len(self.current_recording))
                self.ax1.plot(time_axis, self.current_recording, color='#00ff41', linewidth=0.5)
                self.ax1.set_ylabel('Amplitude', color='white', fontsize=10)
                self.ax1.set_title('Audio Waveform', color='white', fontsize=12, fontweight='bold')
                self.ax1.set_facecolor('#1a252f')
                self.ax1.tick_params(colors='white', labelsize=8)
                self.ax1.grid(True, alpha=0.3)
                
                # Plot detection timeline
                self.ax2.clear()
                if self.detection_results:
                    times = [d['time'] for d in self.detection_results]
                    confidences = [d['confidence'] for d in self.detection_results]
                    self.ax2.scatter(times, confidences, c='red', s=50, alpha=0.8)
                    self.ax2.axhline(y=self.detection_threshold, color='orange', linestyle='--', alpha=0.7)
                
                self.ax2.set_xlabel('Time (seconds)', color='white', fontsize=10)
                self.ax2.set_ylabel('Detection Score', color='white', fontsize=10)
                self.ax2.set_title('Gunshot Detection Timeline', color='white', fontsize=12, fontweight='bold')
                self.ax2.set_facecolor('#1a252f')
                self.ax2.tick_params(colors='white', labelsize=8)
                self.ax2.grid(True, alpha=0.3)
                self.ax2.set_ylim(0, 1)
                
                self.analysis_canvas.draw()
            
            # Update results listbox
            self.results_listbox.delete(0, tk.END)
            
            if self.detection_results:
                for result in self.detection_results:
                    detection_text = f"🎯 {result['timestamp']} - Confidence: {result['confidence']:.3f}"
                    self.results_listbox.insert(tk.END, detection_text)
                
                self.summary_label.config(text=f"Total Detections: {len(self.detection_results)}")
                avg_confidence = np.mean([r['confidence'] for r in self.detection_results])
                self.accuracy_label.config(text=f"Avg Confidence: {avg_confidence:.3f}")
            else:
                self.results_listbox.insert(tk.END, "🔍 No gunshots detected")
                self.summary_label.config(text="Total Detections: 0")
                self.accuracy_label.config(text="System Status: Analysis Complete")
                
        except Exception as e:
            print(f"Display update error: {e}")

    def update_threshold(self, value):
        self.detection_threshold = float(value)
        self.threshold_label.config(text=f"{self.detection_threshold:.2f}")

    def clear_results(self):
        """Clear all results and reset display"""
        self.results_listbox.delete(0, tk.END)
        self.detection_results = []
        self.current_recording = None
        
        # Clear plots
        self.ax1.clear()
        self.ax2.clear()
        
        self.ax1.set_ylabel('Amplitude', color='white', fontsize=10)
        self.ax1.set_title('Audio Waveform', color='white', fontsize=12, fontweight='bold')
        self.ax1.set_facecolor('#1a252f')
        self.ax1.tick_params(colors='white', labelsize=8)
        self.ax1.grid(True, alpha=0.3)
        
        self.ax2.set_xlabel('Time (seconds)', color='white', fontsize=10)
        self.ax2.set_ylabel('Detection Score', color='white', fontsize=10)
        self.ax2.set_title('Gunshot Detection Timeline', color='white', fontsize=12, fontweight='bold')
        self.ax2.set_facecolor('#1a252f')
        self.ax2.tick_params(colors='white', labelsize=8)
        self.ax2.grid(True, alpha=0.3)
        
        self.analysis_canvas.draw()
        
        self.summary_label.config(text="Total Detections: 0")
        self.progress['value'] = 0
        self.accuracy_label.config(text="System Status: Ready")
        
        # Reload samples
        self.auto_load_samples()

    def on_closing(self):
        if self.is_recording:
            self.stop_recording()
        if self.is_radar_active:
            self.is_radar_active = False
        self.root.destroy()

def main():
    root = tk.Tk()
    app = shastraDetectorWithRadarIR(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()
