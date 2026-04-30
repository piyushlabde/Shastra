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
from scipy import signal
from scipy.spatial.distance import cosine
import warnings
warnings.filterwarnings("ignore")


class shastraGunshotDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("shastra - Advanced Gunshot Detection System")
        self.root.geometry("1400x900")
        self.root.configure(bg='#1a252f')
        
        # Variables
        self.model = None
        self.scaler = None
        self.is_recording = False
        self.sample_rate = 44100
        self.recording_duration = 10.0  # 10-second recording
        self.analysis_window = 0.5  # 500ms sliding window for analysis
        self.detection_threshold = 0.75
        self.audio_queue = queue.Queue()
        self.detection_results = []
        self.gunshot_templates = []  # Store gunshot feature templates
        self.current_recording = None
        
        # Setup GUI
        self.setup_gui()
        self.load_model()
        self.load_gunshot_templates()
        self.get_audio_devices()
        
    def setup_gui(self):
        # Title with Indian Army styling
        title_frame = tk.Frame(self.root, bg='#1a252f')
        title_frame.pack(fill='x', pady=10)
        
        tk.Label(title_frame, text="शस्त्र - shastra", 
                font=("Arial", 24, "bold"), bg='#1a252f', fg='#ff6b35').pack()
        tk.Label(title_frame, text="Advanced Gunshot Detection System", 
                font=("Arial", 16), bg='#1a252f', fg='#ffffff').pack()
        tk.Label(title_frame, text="Indian Army - Audio Intelligence Division", 
                font=("Arial", 12, "italic"), bg='#1a252f', fg='#a0a0a0').pack()
        
        # Control panel
        control_panel = tk.Frame(self.root, bg='#2d3748', bd=2, relief='ridge')
        control_panel.pack(fill='x', padx=15, pady=10)
        
        # Microphone selection
        mic_frame = tk.Frame(control_panel, bg='#2d3748')
        mic_frame.pack(fill='x', padx=15, pady=8)
        tk.Label(mic_frame, text="🎤 Select Microphone:", font=("Arial", 12, "bold"),
                bg='#2d3748', fg='white').pack(side='left')
        self.mic_var = tk.StringVar()
        self.mic_dropdown = ttk.Combobox(mic_frame, textvariable=self.mic_var,
                                        width=50, state='readonly', font=("Arial", 10))
        self.mic_dropdown.pack(side='left', padx=15)
        
        # Recording controls
        button_frame = tk.Frame(control_panel, bg='#2d3748')
        button_frame.pack(fill='x', padx=15, pady=8)
        
        self.record_button = tk.Button(button_frame, text="🔴 Start 10s Recording",
                                      command=self.toggle_recording,
                                      bg='#38a169', fg='white',
                                      font=("Arial", 14, "bold"),
                                      width=20, height=2)
        self.record_button.pack(side='left', padx=8)
        
        self.upload_button = tk.Button(button_frame, text="📁 Upload Audio File",
                                      command=self.upload_audio_file,
                                      bg='#3182ce', fg='white',
                                      font=("Arial", 14, "bold"),
                                      width=20, height=2)
        self.upload_button.pack(side='left', padx=8)
        
        self.clear_button = tk.Button(button_frame, text="🗑️ Clear Results",
                                     command=self.clear_results,
                                     bg='#e53e3e', fg='white',
                                     font=("Arial", 14, "bold"),
                                     width=20, height=2)
        self.clear_button.pack(side='left', padx=8)
        
        # Advanced settings
        settings_frame = tk.Frame(control_panel, bg='#2d3748')
        settings_frame.pack(fill='x', padx=15, pady=8)
        
        tk.Label(settings_frame, text="⚙️ Detection Sensitivity:", 
                font=("Arial", 12, "bold"), bg='#2d3748', fg='white').pack(side='left')
        
        self.threshold_var = tk.DoubleVar(value=0.75)
        self.threshold_scale = tk.Scale(settings_frame, from_=0.3, to=0.95, resolution=0.05,
                                       orient='horizontal', variable=self.threshold_var,
                                       command=self.update_threshold,
                                       bg='#2d3748', fg='white', length=250,
                                       highlightbackground='#2d3748')
        self.threshold_scale.pack(side='left', padx=15)
        
        self.threshold_label = tk.Label(settings_frame, text="0.75",
                                       font=("Arial", 12, "bold"), 
                                       bg='#2d3748', fg='#ff6b35')
        self.threshold_label.pack(side='left', padx=5)
        
        # Status panel
        status_panel = tk.Frame(self.root, bg='#2d3748', bd=2, relief='ridge')
        status_panel.pack(fill='x', padx=15, pady=5)
        
        self.status_label = tk.Label(status_panel, text="🟢 System Ready - Select microphone and start recording",
                                    font=("Arial", 12, "bold"), bg='#2d3748', fg='#68d391')
        self.status_label.pack(pady=8)
        
        self.progress = ttk.Progressbar(status_panel, mode='determinate', length=600)
        self.progress.pack(pady=5)
        
        # Main analysis area
        main_frame = tk.Frame(self.root, bg='#1a252f')
        main_frame.pack(fill='both', expand=True, padx=15, pady=10)
        
        # Waveform and timeline
        left_panel = tk.Frame(main_frame, bg='#2d3748', bd=2, relief='ridge')
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 8))
        
        tk.Label(left_panel, text="📊 Audio Analysis & Detection Timeline",
                font=("Arial", 14, "bold"), bg='#2d3748', fg='white').pack(pady=8)
        
        # Create matplotlib figure with subplots
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(12, 8), 
                                                      facecolor='#2d3748')
        
        # Waveform plot
        self.ax1.set_facecolor('#1a252f')
        self.ax1.set_ylabel('Amplitude', color='white', fontsize=10)
        self.ax1.tick_params(colors='white', labelsize=8)
        self.ax1.grid(True, alpha=0.3)
        self.ax1.set_title('Audio Waveform', color='white', fontsize=12, fontweight='bold')
        
        # Detection timeline
        self.ax2.set_facecolor('#1a252f')
        self.ax2.set_xlabel('Time (seconds)', color='white', fontsize=10)
        self.ax2.set_ylabel('Detection Score', color='white', fontsize=10)
        self.ax2.tick_params(colors='white', labelsize=8)
        self.ax2.grid(True, alpha=0.3)
        self.ax2.set_title('Gunshot Detection Timeline', color='white', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        self.canvas = FigureCanvasTkAgg(self.fig, left_panel)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=8, pady=8)
        
        # Results panel
        right_panel = tk.Frame(main_frame, bg='#2d3748', bd=2, relief='ridge', width=350)
        right_panel.pack(side='right', fill='y', padx=(8, 0))
        right_panel.pack_propagate(False)
        
        tk.Label(right_panel, text="🎯 Detection Results",
                font=("Arial", 14, "bold"), bg='#2d3748', fg='white').pack(pady=8)
        
        # Results list with enhanced styling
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
        
        # Summary panel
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
        self.status_label.config(text="🔄 Loading detection model...", fg='#ffd700')
        base_dir = os.path.dirname(__file__)
        
        # Try TensorFlow model first
        tf_model_path = os.path.join(base_dir, 'model', 'gunshot_classifier.keras')
        if os.path.exists(tf_model_path):
            self.model = tf.keras.models.load_model(tf_model_path)
            self.status_label.config(text="✅ TensorFlow model loaded successfully", fg='#68d391')
            return
        
        # Try scikit-learn model
        sklearn_model_path = os.path.join(base_dir, 'saved_model.pkl')
        sklearn_scaler_path = os.path.join(base_dir, 'saved_scaler.pkl')
        
        if os.path.exists(sklearn_model_path) and os.path.exists(sklearn_scaler_path):
            with open(sklearn_model_path, 'rb') as f:
                self.model = pickle.load(f)
            with open(sklearn_scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            self.status_label.config(text="✅ Scikit-learn model loaded successfully", fg='#68d391')
            return
        
        messagebox.showwarning("Model Missing", 
                              "No trained model found. Please train a model using train_model.py")
        self.status_label.config(text="❌ No model loaded - Train model first", fg='#e53e3e')
    
    def load_gunshot_templates(self):
        """Load gunshot audio templates for similarity matching"""
        base_dir = os.path.dirname(__file__)
        gunshot_dir = os.path.join(base_dir, 'data', 'gunshots')
        
        if not os.path.exists(gunshot_dir):
            return
        
        self.gunshot_templates = []
        for filename in os.listdir(gunshot_dir)[:10]:  # Load first 10 as templates
            if filename.endswith('.wav'):
                try:
                    file_path = os.path.join(gunshot_dir, filename)
                    audio, sr = librosa.load(file_path, sr=self.sample_rate, duration=1.0)
                    features = self.extract_advanced_features(audio, sr)
                    if features is not None:
                        self.gunshot_templates.append(features)
                except:
                    continue
    
    def extract_advanced_features(self, audio, sr):
        """Extract comprehensive audio features for gunshot detection"""
        try:
            features = []
            
            # 1. MFCC features (13 coefficients + derivatives)
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            features.extend(np.mean(mfccs, axis=1))
            features.extend(np.std(mfccs, axis=1))
            
            # 2. Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
            zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)[0]
            
            features.extend([
                np.mean(spectral_centroids), np.std(spectral_centroids),
                np.mean(spectral_rolloff), np.std(spectral_rolloff),
                np.mean(spectral_bandwidth), np.std(spectral_bandwidth),
                np.mean(zero_crossing_rate), np.std(zero_crossing_rate)
            ])
            
            # 3. Energy and temporal features
            rms_energy = librosa.feature.rms(y=audio)[0]
            features.extend([
                np.mean(rms_energy), np.std(rms_energy),
                np.max(rms_energy), np.min(rms_energy)
            ])
            
            # 4. Onset strength
            onset_envelope = librosa.onset.onset_strength(y=audio, sr=sr)
            features.extend([
                np.mean(onset_envelope), np.std(onset_envelope), np.max(onset_envelope)
            ])
            
            # 5. Harmonic-percussive separation
            harmonic, percussive = librosa.effects.hpss(audio)
            harmonic_energy = np.mean(librosa.feature.rms(y=harmonic)[0])
            percussive_energy = np.mean(librosa.feature.rms(y=percussive)[0])
            features.extend([harmonic_energy, percussive_energy])
            
            return np.array(features)
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None
    
    def predict_gunshot_advanced(self, features):
        """Advanced gunshot prediction using model + template matching"""
        if self.model is None or features is None:
            return 0.0
        
        try:
            # Get basic model prediction
            x = features[:13].reshape(1, -1)  # Use only MFCC for model compatibility
            
            if hasattr(self.model, "predict_proba"):
                if self.scaler is not None:
                    x = self.scaler.transform(x)
                model_prob = self.model.predict_proba(x)[0]
                model_confidence = float(model_prob[1] if len(model_prob) > 1 else model_prob[0])
            else:
                model_confidence = float(self.model.predict(x, verbose=0)[0][0])
            
            # Template matching score
            template_score = 0.0
            if self.gunshot_templates:
                similarities = []
                for template in self.gunshot_templates:
                    # Compare features (cosine similarity)
                    min_len = min(len(features), len(template))
                    sim = 1 - cosine(features[:min_len], template[:min_len])
                    similarities.append(max(0, sim))  # Ensure non-negative
                template_score = np.mean(similarities) if similarities else 0.0
            
            # Combined score (weighted average)
            combined_score = 0.7 * model_confidence + 0.3 * template_score
            return min(1.0, combined_score)
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return 0.0
    
    def analyze_audio_recording(self, audio_data, sr):
        """Analyze 10-second recording for gunshot detection"""
        detections = []
        window_samples = int(self.analysis_window * sr)
        step_samples = window_samples // 2  # 50% overlap
        
        self.progress['maximum'] = len(range(0, len(audio_data) - window_samples, step_samples))
        self.progress['value'] = 0
        
        for i, start in enumerate(range(0, len(audio_data) - window_samples, step_samples)):
            window = audio_data[start:start + window_samples]
            window_time = start / sr
            
            # Skip very quiet windows
            if np.max(np.abs(window)) < 0.005:
                self.progress['value'] = i
                self.root.update_idletasks()
                continue
            
            # Extract features
            features = self.extract_advanced_features(window, sr)
            
            if features is not None:
                # Get prediction
                confidence = self.predict_gunshot_advanced(features)
                
                # Additional filtering for gunshot characteristics
                rms_energy = np.sqrt(np.mean(window**2))
                peak_amplitude = np.max(np.abs(window))
                peak_to_rms = peak_amplitude / (rms_energy + 1e-6)
                
                # Spectral characteristics
                spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=window, sr=sr))
                
                # Gunshot-specific filtering
                is_impulsive = peak_to_rms > 3.0
                has_right_spectrum = 1000 < spectral_centroid < 8000
                
                if (confidence >= self.detection_threshold and 
                    is_impulsive and has_right_spectrum):
                    
                    detections.append({
                        'time': window_time,
                        'confidence': confidence,
                        'peak_to_rms': peak_to_rms,
                        'spectral_centroid': spectral_centroid
                    })
            
            self.progress['value'] = i
            self.root.update_idletasks()
        
        # Remove overlapping detections (keep highest confidence)
        filtered_detections = []
        for detection in sorted(detections, key=lambda x: x['confidence'], reverse=True):
            is_duplicate = False
            for existing in filtered_detections:
                if abs(detection['time'] - existing['time']) < 0.5:  # Within 500ms
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_detections.append(detection)
        
        return sorted(filtered_detections, key=lambda x: x['time'])
    
    def record_audio(self):
        """Record 10 seconds of audio"""
        try:
            device_str = self.mic_var.get()
            if not device_str:
                messagebox.showerror("No Microphone", "Please select a microphone")
                return None
            
            device_id = int(device_str.split(':')[0])
            
            self.status_label.config(text="🔴 Recording 10 seconds...", fg='#e53e3e')
            self.progress['mode'] = 'indeterminate'
            self.progress.start()
            
            # Record audio
            recording = sd.rec(int(self.recording_duration * self.sample_rate),
                             samplerate=self.sample_rate, channels=1, device=device_id)
            sd.wait()  # Wait for recording to complete
            
            self.progress.stop()
            self.progress['mode'] = 'determinate'
            self.status_label.config(text="✅ Recording completed, analyzing...", fg='#ffd700')
            
            return recording.flatten()
            
        except Exception as e:
            messagebox.showerror("Recording Error", f"Failed to record audio: {str(e)}")
            return None
    
    def toggle_recording(self):
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        if self.model is None:
            messagebox.showerror("No Model", "Please load a trained model first")
            return
        
        self.is_recording = True
        self.record_button.config(text="⏹️ Stop Recording", bg="#e53e3e")
        self.clear_results()
        
        def record_and_analyze():
            # Record audio
            audio_data = self.record_audio()
            if audio_data is None:
                self.stop_recording()
                return
            
            self.current_recording = audio_data
            
            # Analyze recording
            detections = self.analyze_audio_recording(audio_data, self.sample_rate)
            
            # Update results
            self.detection_results = []
            for detection in detections:
                timestamp = datetime.datetime.now().replace(
                    second=int(detection['time']), 
                    microsecond=int((detection['time'] % 1) * 1000000)
                ).strftime("%H:%M:%S.%f")[:-3]
                
                self.detection_results.append({
                    'time': detection['time'],
                    'confidence': detection['confidence'],
                    'timestamp': timestamp,
                    'peak_to_rms': detection['peak_to_rms'],
                    'spectral_centroid': detection['spectral_centroid']
                })
            
            # Update GUI
            self.root.after(0, self.update_display)
            self.root.after(0, self.stop_recording)
        
        # Start recording in background thread
        threading.Thread(target=record_and_analyze, daemon=True).start()
    
    def stop_recording(self):
        self.is_recording = False
        self.record_button.config(text="🔴 Start 10s Recording", bg="#38a169")
        self.status_label.config(text="🟢 Analysis complete - Ready for next recording", fg='#68d391')
    
    def upload_audio_file(self):
        if self.model is None:
            messagebox.showerror("No Model", "Please load a trained model first")
            return
        
        file_path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio Files", "*.wav *.mp3 *.flac *.m4a *.ogg")]
        )
        
        if not file_path:
            return
        
        self.clear_results()
        self.status_label.config(text="📁 Loading and analyzing audio file...", fg='#ffd700')
        
        def analyze_file():
            try:
                # Load audio file
                audio_data, sr = librosa.load(file_path, sr=self.sample_rate)
                self.current_recording = audio_data
                
                # Analyze audio
                detections = self.analyze_audio_recording(audio_data, sr)
                
                # Update results
                self.detection_results = []
                for detection in detections:
                    self.detection_results.append({
                        'time': detection['time'],
                        'confidence': detection['confidence'],
                        'timestamp': f"File: {detection['time']:.3f}s",
                        'peak_to_rms': detection['peak_to_rms'],
                        'spectral_centroid': detection['spectral_centroid']
                    })
                
                # Update GUI
                self.root.after(0, self.update_display)
                self.root.after(0, lambda: self.status_label.config(
                    text=f"✅ File analysis complete - {len(self.detection_results)} gunshots detected", 
                    fg='#68d391'))
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror(
                    "File Analysis Error", f"Failed to analyze audio file: {str(e)}"))
        
        threading.Thread(target=analyze_file, daemon=True).start()
    
    def update_display(self):
        """Update all GUI displays with detection results"""
        # Update results list
        self.results_listbox.delete(0, tk.END)
        for i, detection in enumerate(self.detection_results):
            result_text = (f"#{i+1:02d} | {detection['timestamp']} | "
                          f"Conf: {detection['confidence']:.3f} | "
                          f"P/R: {detection['peak_to_rms']:.1f}")
            self.results_listbox.insert(tk.END, result_text)
        
        # Update summary
        self.summary_label.config(text=f"Total Detections: {len(self.detection_results)}")
        
        if self.detection_results:
            avg_confidence = np.mean([d['confidence'] for d in self.detection_results])
            self.accuracy_label.config(text=f"Avg Confidence: {avg_confidence:.3f}")
        else:
            self.accuracy_label.config(text="No detections found")
        
        # Update plots
        self.update_plots()
    
    def update_plots(self):
        """Update waveform and detection timeline plots"""
        # Clear previous plots
        self.ax1.clear()
        self.ax2.clear()
        
        if self.current_recording is not None:
            # Plot waveform
            time_axis = np.linspace(0, len(self.current_recording) / self.sample_rate, 
                                   len(self.current_recording))
            
            self.ax1.plot(time_axis, self.current_recording, color='#4a90e2', linewidth=0.5)
            self.ax1.set_ylabel('Amplitude', color='white', fontsize=10)
            self.ax1.set_title('Audio Waveform', color='white', fontsize=12, fontweight='bold')
            self.ax1.tick_params(colors='white', labelsize=8)
            self.ax1.grid(True, alpha=0.3)
            self.ax1.set_facecolor('#1a252f')
            
            # Mark detections on waveform
            for detection in self.detection_results:
                self.ax1.axvline(x=detection['time'], color='#ff6b35', alpha=0.8, linewidth=2)
                self.ax1.text(detection['time'], np.max(self.current_recording) * 0.8,
                            f"{detection['confidence']:.2f}", rotation=90, 
                            color='#ff6b35', fontsize=8, ha='center')
        
        # Plot detection timeline
        if self.detection_results:
            times = [d['time'] for d in self.detection_results]
            confidences = [d['confidence'] for d in self.detection_results]
            
            # Scatter plot of detections
            self.ax2.scatter(times, confidences, c='#ff6b35', s=100, alpha=0.8, 
                           edgecolors='white', linewidth=1, label='Gunshot Detections')
            
            # Add threshold line
            if times:
                self.ax2.axhline(y=self.detection_threshold, color='#ffd700', 
                               linestyle='--', alpha=0.7, linewidth=2, label='Detection Threshold')
        
        self.ax2.set_xlabel('Time (seconds)', color='white', fontsize=10)
        self.ax2.set_ylabel('Detection Score', color='white', fontsize=10)
        self.ax2.set_title('Gunshot Detection Timeline', color='white', fontsize=12, fontweight='bold')
        self.ax2.tick_params(colors='white', labelsize=8)
        self.ax2.grid(True, alpha=0.3)
        self.ax2.set_facecolor('#1a252f')
        self.ax2.set_ylim(0, 1)
        
        if self.detection_results:
            self.ax2.legend(facecolor='#2d3748', edgecolor='white', labelcolor='white')
        
        plt.tight_layout()
        self.canvas.draw()
    
    def update_threshold(self, value):
        self.detection_threshold = float(value)
        self.threshold_label.config(text=f"{self.detection_threshold:.2f}")
    
    def clear_results(self):
        self.detection_results.clear()
        self.current_recording = None
        self.results_listbox.delete(0, tk.END)
        self.summary_label.config(text="Total Detections: 0")
        self.accuracy_label.config(text="System Status: Ready")
        
        # Clear plots
        self.ax1.clear()
        self.ax2.clear()
        
        self.ax1.set_facecolor('#1a252f')
        self.ax1.set_ylabel('Amplitude', color='white', fontsize=10)
        self.ax1.set_title('Audio Waveform', color='white', fontsize=12, fontweight='bold')
        self.ax1.tick_params(colors='white', labelsize=8)
        self.ax1.grid(True, alpha=0.3)
        
        self.ax2.set_facecolor('#1a252f')
        self.ax2.set_xlabel('Time (seconds)', color='white', fontsize=10)
        self.ax2.set_ylabel('Detection Score', color='white', fontsize=10)
        self.ax2.set_title('Gunshot Detection Timeline', color='white', fontsize=12, fontweight='bold')
        self.ax2.tick_params(colors='white', labelsize=8)
        self.ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self.canvas.draw()
        
        self.progress['value'] = 0
    
    def on_closing(self):
        if self.is_recording:
            self.stop_recording()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = shastraGunshotDetector(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
