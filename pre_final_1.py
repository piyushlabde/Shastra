import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import librosa
import sounddevice as sd
import threading
import datetime
import os
import queue
import pickle
import warnings
import tensorflow as tf
from scipy.signal import butter, filtfilt
from scipy.spatial.distance import cosine, euclidean
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Circle
warnings.filterwarnings("ignore")

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut=100, highcut=6000, fs=44100, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return filtfilt(b, a, data)

class shastraGunshotDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("शस्त्र - Khastra: Ultra-Accurate Gunshot Detector")
        self.root.geometry("1400x900")
        self.root.configure(bg='#1a1a1a')
        
        # Parameters
        self.sample_rate = 44100
        self.record_seconds = 10
        self.analysis_window = 0.4
        self.overlap = 0.1
        self.detection_threshold = 0.85
        self.template_similarity_threshold = 0.75
        self.min_templates_match = 3
        self.model = None
        self.scaler = None
        self.gunshot_templates = []
        self.gunshot_raw = []
        self.gunshot_filenames = []
        self.audio_queue = queue.Queue()
        self.detection_results = []
        self.current_recording = None
        self.is_recording = False
        
        # Create GUI first - CRITICAL: Must be done before any method calls
        self.setup_gui()
        self.get_audio_devices()
        
        # Defer heavy loading to prevent GUI blocking
        self.root.after(500, self.load_model)
        self.root.after(1000, self.load_all_gunshot_samples)

    def setup_gui(self):
        """Setup the complete GUI with all widgets"""
        # Title Frame
        title_frame = tk.Frame(self.root, bg='#0a0a0a')
        title_frame.pack(fill=tk.X, pady=10)
        
        tk.Label(title_frame, text="क्षत्र - Khastra",
                 fg="#ff6600", bg='#0a0a0a', font=("Arial", 32, "bold")).pack()
        tk.Label(title_frame, text="Ultra-Accurate Gunshot Detection System",
                 fg="white", bg='#0a0a0a', font=("Arial", 16)).pack()
        tk.Label(title_frame, text="भारतीय सेना - Audio Intelligence Division",
                 fg="#cccccc", bg='#0a0a0a', font=("Arial", 12, "italic")).pack()
        
        # Controls Frame
        controls = tk.Frame(self.root, bg="#1a1a1a", relief='ridge', bd=2)
        controls.pack(fill=tk.X, padx=15, pady=10)
        
        # Microphone Selection
        mic_frame = tk.Frame(controls, bg="#1a1a1a")
        mic_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(mic_frame, text="🎤 Select Microphone:",
                 fg="white", bg="#1a1a1a", font=("Arial", 12, "bold")).pack(side=tk.LEFT, padx=5)
        
        self.mic_var = tk.StringVar()
        self.mic_dropdown = ttk.Combobox(mic_frame, textvariable=self.mic_var, 
                                        width=50, state="readonly")
        self.mic_dropdown.pack(side=tk.LEFT, padx=10)
        
        # Buttons Frame
        button_frame = tk.Frame(controls, bg="#1a1a1a")
        button_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.record_button = tk.Button(button_frame, text="🔴 Start Gunshot Detection (10s)",
                                      command=self.toggle_record,
                                      bg="#2e7d32", fg="white", font=("Arial", 12, "bold"),
                                      width=25, height=2)
        self.record_button.pack(side=tk.LEFT, padx=5)
        
        self.upload_button = tk.Button(button_frame, text="📁 Upload Audio File",
                                      command=self.upload_audio_file,
                                      bg="#1565c0", fg="white", font=("Arial", 12, "bold"),
                                      width=18, height=2)
        self.upload_button.pack(side=tk.LEFT, padx=5)
        
        self.clear_button = tk.Button(button_frame, text="🗑️ Clear Results",
                                     command=self.clear_results,
                                     bg="#c62828", fg="white", font=("Arial", 12, "bold"),
                                     width=15, height=2)
        self.clear_button.pack(side=tk.LEFT, padx=5)
        
        # Settings Frame
        settings_frame = tk.Frame(controls, bg="#1a1a1a")
        settings_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Detection Threshold
        tk.Label(settings_frame, text="🎯 Detection Threshold:",
                 fg="white", bg="#1a1a1a", font=("Arial", 11)).pack(side=tk.LEFT, padx=5)
        
        self.threshold_var = tk.DoubleVar(value=self.detection_threshold)
        self.threshold_slider = tk.Scale(settings_frame, from_=0.5, to=0.98, resolution=0.01,
                                        orient=tk.HORIZONTAL, variable=self.threshold_var,
                                        command=self.update_threshold, length=200,
                                        bg="#1a1a1a", fg="white")
        self.threshold_slider.pack(side=tk.LEFT, padx=5)
        
        self.threshold_label = tk.Label(settings_frame, text=f"{self.detection_threshold:.2f}",
                                       fg="#ff6600", bg="#1a1a1a", font=("Arial", 11, "bold"))
        self.threshold_label.pack(side=tk.LEFT, padx=5)
        
        # Template Similarity
        tk.Label(settings_frame, text="🔍 Template Similarity:",
                 fg="white", bg="#1a1a1a", font=("Arial", 11)).pack(side=tk.LEFT, padx=(20, 5))
        
        self.template_var = tk.DoubleVar(value=self.template_similarity_threshold)
        self.template_slider = tk.Scale(settings_frame, from_=0.5, to=0.95, resolution=0.05,
                                       orient=tk.HORIZONTAL, variable=self.template_var,
                                       command=self.update_template_threshold, length=180,
                                       bg="#1a1a1a", fg="white")
        self.template_slider.pack(side=tk.LEFT, padx=5)
        
        self.template_label = tk.Label(settings_frame, text=f"{self.template_similarity_threshold:.2f}",
                                      fg="#ff6600", bg="#1a1a1a", font=("Arial", 11, "bold"))
        self.template_label.pack(side=tk.LEFT, padx=5)
        
        # Status Frame
        status_frame = tk.Frame(self.root, bg="#1a1a1a", relief='ridge', bd=2)
        status_frame.pack(fill=tk.X, padx=15, pady=5)
        
        self.status_label = tk.Label(status_frame, text="🟢 System Initializing...",
                                    fg="#4caf50", bg="#1a1a1a", font=("Arial", 14, "bold"))
        self.status_label.pack(pady=5)
        
        self.progress = ttk.Progressbar(status_frame, length=600, mode='determinate')
        self.progress.pack(pady=5)
        
        self.template_status = tk.Label(status_frame, text="Ready to load gunshot samples...",
                                       fg="#ffa726", bg="#1a1a1a", font=("Arial", 11))
        self.template_status.pack(pady=2)
        
        # Main Content Frame
        main_frame = tk.Frame(self.root, bg="#1a1a1a")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)
        
        # Left side - Radar and Timeline
        plot_frame = tk.Frame(main_frame, bg="#1a1a1a")
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Create matplotlib plots with dark theme
        try:
            plt.style.use('dark_background')
        except:
            pass  # Fallback if style not available
            
        self.fig, (self.ax_radar, self.ax_timeline) = plt.subplots(2, 1, figsize=(10, 8),
                                                                  facecolor="#1a1a1a")
        
        # Setup Radar Plot
        self.ax_radar.set_facecolor("#0a0a0a")
        self.ax_radar.set_title("Gunshot Direction Detection Radar", color="white", fontsize=12)
        self.ax_radar.set_xlim(-1.2, 1.2)
        self.ax_radar.set_ylim(-1.2, 1.2)
        self.ax_radar.set_aspect('equal')
        
        # Setup Timeline Plot
        self.ax_timeline.set_facecolor("#0a0a0a")
        self.ax_timeline.set_title("Gunshot Detection Timeline", color="white", fontsize=12)
        self.ax_timeline.set_xlabel("Time (seconds)", color="white")
        self.ax_timeline.set_ylabel("Detection Confidence", color="white")
        self.ax_timeline.set_ylim([0, 1])
        self.ax_timeline.tick_params(colors="white")
        self.ax_timeline.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initialize radar display
        self.setup_radar()
        
        # Right side - Results
        results_frame = tk.Frame(main_frame, bg="#1a1a1a", width=350)
        results_frame.pack(side=tk.RIGHT, fill=tk.Y)
        results_frame.pack_propagate(False)
        
        tk.Label(results_frame, text="🎯 Detection Results",
                font=("Arial", 14, "bold"), fg="#ff6600", bg="#1a1a1a").pack(pady=5)
        
        # Results listbox with scrollbar
        list_frame = tk.Frame(results_frame, bg="#1a1a1a")
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.results_listbox = tk.Listbox(list_frame, font=("Courier New", 10),
                                         bg="#0a0a0a", fg="white",
                                         selectbackground="#ff6600")
        
        scrollbar = tk.Scrollbar(list_frame, command=self.results_listbox.yview)
        self.results_listbox.config(yscrollcommand=scrollbar.set)
        
        self.results_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Summary labels
        summary_frame = tk.Frame(results_frame, bg="#1a1a1a")
        summary_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.summary_label = tk.Label(summary_frame, text="Total Detected Gunshots: 0",
                                     fg="#ff6600", bg="#1a1a1a", font=("Arial", 12, "bold"))
        self.summary_label.pack()
        
        self.accuracy_label = tk.Label(summary_frame, text="",
                                      fg="white", bg="#1a1a1a", font=("Arial", 10))
        self.accuracy_label.pack()

    def setup_radar(self):
        """Setup the radar display with circles and grid lines"""
        self.ax_radar.clear()
        self.ax_radar.set_facecolor("#0a0a0a")
        self.ax_radar.set_title("Detected Direction: 0°", color="#00ff00", fontsize=14, fontweight='bold')
        self.ax_radar.set_xlim(-1.2, 1.2)
        self.ax_radar.set_ylim(-1.2, 1.2)
        self.ax_radar.set_aspect('equal')
        
        # Remove axis ticks and labels
        self.ax_radar.set_xticks([])
        self.ax_radar.set_yticks([])
        
        # Draw concentric circles (radar rings)
        for radius in [0.25, 0.5, 0.75, 1.0]:
            circle = Circle((0, 0), radius, fill=False, color='#00ff00', alpha=0.6, linewidth=1)
            self.ax_radar.add_patch(circle)
        
        # Draw cross lines (radar grid)
        # Horizontal line
        self.ax_radar.plot([-1, 1], [0, 0], color='#00ff00', alpha=0.6, linewidth=1)
        # Vertical line  
        self.ax_radar.plot([0, 0], [-1, 1], color='#00ff00', alpha=0.6, linewidth=1)
        
        # Draw diagonal lines
        self.ax_radar.plot([-0.707, 0.707], [-0.707, 0.707], color='#00ff00', alpha=0.6, linewidth=1)
        self.ax_radar.plot([-0.707, 0.707], [0.707, -0.707], color='#00ff00', alpha=0.6, linewidth=1)
        
        # Add direction markers
        directions = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
        angles = np.arange(0, 360, 45)
        
        for direction, angle in zip(directions, angles):
            x = 1.1 * np.sin(np.radians(angle))
            y = 1.1 * np.cos(np.radians(angle))
            self.ax_radar.text(x, y, direction, ha='center', va='center', 
                              color='#00ff00', fontsize=10, fontweight='bold')
        
        # Add the red detection dot at 0 degrees (top)
        detection_x = 0
        detection_y = 1.0
        self.ax_radar.plot(detection_x, detection_y, 'o', color='red', markersize=12, 
                          markeredgecolor='white', markeredgewidth=2)
        
        # Draw a border around the radar
        border = Circle((0, 0), 1.05, fill=False, color='#00ff00', alpha=0.8, linewidth=2)
        self.ax_radar.add_patch(border)

    def get_audio_devices(self):
        """Populate microphone dropdown with available devices"""
        try:
            devices = sd.query_devices()
            mics = [f"{i}: {d['name']}" for i, d in enumerate(devices) 
                   if d['max_input_channels'] > 0]
            self.mic_dropdown['values'] = mics
            if mics:
                self.mic_dropdown.set(mics[0])
            return True
        except Exception as e:
            messagebox.showerror("Audio Device Error", f"Failed to get microphones: {e}")
            return False

    def load_model(self):
        """Load the trained ML model (TensorFlow or scikit-learn)"""
        try:
            self.status_label.config(text="🔄 Loading detection model...", fg="orange")
            base_dir = os.path.dirname(os.path.abspath(__file__))
            
            # Try TensorFlow model first
            tf_model_path = os.path.join(base_dir, "model", "gunshot_classifier.keras")
            if os.path.exists(tf_model_path):
                try:
                    self.model = tf.keras.models.load_model(tf_model_path)
                    self.status_label.config(text="✅ TensorFlow model loaded successfully", fg="green")
                    return
                except Exception as e:
                    print(f"Error loading TF model: {e}")
            
            # Try scikit-learn model
            sklearn_model_path = os.path.join(base_dir, "saved_model.pkl")
            sklearn_scaler_path = os.path.join(base_dir, "saved_scaler.pkl")
            
            if os.path.exists(sklearn_model_path) and os.path.exists(sklearn_scaler_path):
                try:
                    with open(sklearn_model_path, "rb") as f:
                        self.model = pickle.load(f)
                    with open(sklearn_scaler_path, "rb") as f:
                        self.scaler = pickle.load(f)
                    self.status_label.config(text="✅ Scikit-learn model loaded successfully", fg="green")
                    return
                except Exception as e:
                    print(f"Error loading sklearn model: {e}")
            
            # No model found
            messagebox.showwarning("Model Missing", 
                                 "No trained model found. Please train and add the model.")
            self.status_label.config(text="❌ No model loaded", fg="red")
            
        except Exception as e:
            print(f"Model loading error: {e}")
            self.status_label.config(text="❌ Error loading model", fg="red")

    def load_all_gunshot_samples(self):
        """Load ALL gunshot samples from the data/gunshots folder"""
        try:
            self.template_status.config(text="🔄 Loading ALL gunshot samples...", fg="orange")
            base_dir = os.path.dirname(os.path.abspath(__file__))
            gunshot_dir = os.path.join(base_dir, "data", "gunshots")
            
            # Clear existing templates
            self.gunshot_templates.clear()
            self.gunshot_raw.clear()
            self.gunshot_filenames.clear()
            
            if not os.path.isdir(gunshot_dir):
                self.template_status.config(text="❌ Gunshot samples folder missing", fg="red")
                return
            
            # Get all audio files
            files = [f for f in os.listdir(gunshot_dir) 
                    if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a'))]
            
            if not files:
                self.template_status.config(text="❌ No audio files found in gunshot samples", fg="red")
                return
            
            loaded_count = 0
            failed_count = 0
            
            for i, fname in enumerate(files):
                path = os.path.join(gunshot_dir, fname)
                try:
                    self.template_status.config(
                        text=f"Loading sample {i+1}/{len(files)}: {fname}", fg="orange")
                    self.root.update_idletasks()
                    
                    # Load audio file
                    audio, sr = librosa.load(path, sr=self.sample_rate, duration=2.0)
                    
                    if len(audio) > 0:
                        # Apply bandpass filter
                        filtered = bandpass_filter(audio, fs=sr)
                        
                        # Extract features
                        feat = self.extract_features(filtered, sr)
                        
                        if feat is not None and len(filtered) > 0:
                            self.gunshot_templates.append(feat)
                            self.gunshot_raw.append(filtered)
                            self.gunshot_filenames.append(fname)
                            loaded_count += 1
                        else:
                            failed_count += 1
                    else:
                        failed_count += 1
                        
                except Exception as e:
                    print(f"Failed loading {fname}: {e}")
                    failed_count += 1
                    continue
            
            # Update status
            if loaded_count > 0:
                status_text = f"✅ Loaded {loaded_count} gunshot samples"
                if failed_count > 0:
                    status_text += f" ({failed_count} failed)"
                self.template_status.config(text=status_text, fg="green")
                
                # Update minimum templates match based on loaded count
                self.min_templates_match = max(3, min(10, loaded_count // 4))
            else:
                self.template_status.config(text="❌ Failed to load any gunshot samples", fg="red")
                
        except Exception as e:
            print(f"Template loading error: {e}")
            self.template_status.config(text="❌ Error loading templates", fg="red")

    def extract_features(self, audio, sr):
        """Extract comprehensive audio features using librosa - FIXED VERSION"""
        try:
            features = []
            
            # 1. MFCC features - FIXED: Use keyword arguments
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
            features.extend(np.mean(mfcc, axis=1))
            features.extend(np.std(mfcc, axis=1))
            features.extend(np.max(mfcc, axis=1))
            features.extend(np.min(mfcc, axis=1))
            
            # 2. Spectral features - FIXED: Use keyword arguments
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
            zcr = librosa.feature.zero_crossing_rate(y=audio)[0]
            
            features.extend([
                np.mean(spectral_centroid), np.std(spectral_centroid),
                np.mean(spectral_rolloff), np.std(spectral_rolloff),
                np.mean(spectral_bandwidth), np.std(spectral_bandwidth),
                np.mean(zcr), np.std(zcr)
            ])
            
            # 3. Spectral contrast - FIXED: Use keyword arguments
            spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            features.extend(np.mean(spectral_contrast, axis=1))
            
            # 4. RMS energy - FIXED: Use keyword arguments
            rms = librosa.feature.rms(y=audio)[0]
            features.extend([np.mean(rms), np.std(rms), np.max(rms), np.min(rms)])
            
            # 5. Onset features - FIXED: Use keyword arguments
            onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
            features.extend([
                np.mean(onset_env), 
                np.std(onset_env), 
                len(librosa.onset.onset_detect(y=audio, sr=sr))
            ])
            
            # 6. Harmonic-percussive separation - FIXED: Use keyword arguments
            harmonic, percussive = librosa.effects.hpss(y=audio)
            harm_rms = librosa.feature.rms(y=harmonic)[0]
            perc_rms = librosa.feature.rms(y=percussive)[0]
            
            features.extend([
                np.mean(harm_rms),
                np.mean(perc_rms),
                np.mean(perc_rms) / (np.mean(harm_rms) + 1e-8)
            ])
            
            # 7. Chroma features - FIXED: Use keyword arguments
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            features.extend(np.mean(chroma, axis=1))
            
            return np.array(features)
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None

    def comprehensive_sample_match(self, feats, segment):
        """Match audio segment against ALL loaded gunshot samples"""
        if not self.model or feats is None or len(self.gunshot_templates) == 0:
            return 0.0, False
        
        try:
            # Model prediction first
            x = feats[:13].reshape(1, -1)
            if self.scaler:
                x = self.scaler.transform(x)
                
            if hasattr(self.model, "predict_proba"):
                prob = self.model.predict_proba(x)[0][1]
            else:
                pred = self.model.predict(x)
                prob = float(pred[0]) if hasattr(pred, '__len__') else float(pred)
            
            # Template matching with ALL samples
            similarities = []
            match_count = 0
            
            for tmpl, tmpl_audio in zip(self.gunshot_templates, self.gunshot_raw):
                # Feature similarity
                min_feat_len = min(len(feats), len(tmpl))
                cosine_sim = max(0, 1 - cosine(feats[:min_feat_len], tmpl[:min_feat_len]))
                euclidean_sim = 1 / (1 + euclidean(feats[:min_feat_len], tmpl[:min_feat_len]))
                combined_sim = 0.7 * cosine_sim + 0.3 * euclidean_sim
                similarities.append(combined_sim)
                
                # Audio cross-correlation
                min_audio_len = min(len(segment), len(tmpl_audio))
                if min_audio_len > 100:  # Ensure sufficient samples
                    seg_norm = segment[:min_audio_len] / (np.max(np.abs(segment[:min_audio_len])) + 1e-8)
                    tmpl_norm = tmpl_audio[:min_audio_len] / (np.max(np.abs(tmpl_audio[:min_audio_len])) + 1e-8)
                    
                    try:
                        correlation = np.corrcoef(seg_norm, tmpl_norm)[0, 1]
                        audio_corr = max(0, correlation) if not np.isnan(correlation) else 0
                    except:
                        audio_corr = 0
                else:
                    audio_corr = 0
                
                # Combined similarity
                total_similarity = 0.6 * combined_sim + 0.4 * audio_corr
                if total_similarity > self.template_similarity_threshold:
                    match_count += 1
            
            # Calculate final confidence
            mean_sim = np.mean(similarities) if similarities else 0
            max_sim = np.max(similarities) if similarities else 0
            confidence = 0.4 * prob + 0.4 * mean_sim + 0.2 * max_sim
            
            # Determine if it's a gunshot
            is_gunshot = (
                confidence >= self.detection_threshold and
                match_count >= self.min_templates_match and
                max_sim > self.template_similarity_threshold
            )
            
            return min(1.0, confidence), is_gunshot
            
        except Exception as e:
            print(f"Sample matching error: {e}")
            return 0.0, False

    def analyze_audio(self, audio, sr):
        """Analyze audio using sliding window approach"""
        try:
            window_len = int(self.analysis_window * sr)
            step_len = int(self.overlap * sr)
            total_steps = max(1, (len(audio) - window_len) // step_len)
            detections = []
            
            self.progress['maximum'] = total_steps
            self.progress['value'] = 0
            self.status_label.config(text=f"🔍 Analyzing {total_steps} audio segments...", fg='orange')
            
            for i in range(total_steps):
                start = i * step_len
                segment = audio[start:start + window_len]
                
                # Skip very quiet segments
                if np.max(np.abs(segment)) < 0.008:
                    self.progress['value'] = i
                    self.root.update()
                    continue
                
                # Apply bandpass filter
                filtered_segment = bandpass_filter(segment, fs=sr)
                
                # Extract features
                feats = self.extract_features(filtered_segment, sr)
                
                if feats is not None:
                    # Check for gunshot match
                    confidence, is_gunshot = self.comprehensive_sample_match(feats, filtered_segment)
                    
                    if is_gunshot:
                        # Additional acoustic validation
                        rms = np.sqrt(np.mean(filtered_segment**2))
                        peak = np.max(np.abs(filtered_segment))
                        peak_rms = peak / (rms + 1e-6)
                        
                        # FIXED: Use keyword arguments for librosa
                        sc = np.mean(librosa.feature.spectral_centroid(y=filtered_segment, sr=sr))
                        ro = np.mean(librosa.feature.spectral_rolloff(y=filtered_segment, sr=sr))
                        
                        # Acoustic validation for gunshot characteristics
                        if (peak_rms > 3.5 and 400 < sc < 6000 and 
                            ro > 1500 and rms > 0.008):
                            
                            detections.append({
                                'time': start / sr,
                                'confidence': confidence,
                                'peak_rms': peak_rms,
                                'spectral_centroid': sc,
                                'spectral_rolloff': ro
                            })
                
                # Update progress
                self.progress['value'] = i
                if i % 10 == 0:
                    self.root.update()
            
            # Remove clustered detections (keep highest confidence in each cluster)
            filtered_detections = []
            for det in sorted(detections, key=lambda d: -d['confidence']):
                if all(abs(det['time'] - existing['time']) > 0.8 for existing in filtered_detections):
                    filtered_detections.append(det)
            
            return sorted(filtered_detections, key=lambda d: d['time'])
            
        except Exception as e:
            print(f"Audio analysis error: {e}")
            return []

    def record_audio(self):
        """Record audio from selected microphone"""
        if not self.mic_dropdown.get():
            messagebox.showerror("Error", "Please select a microphone.")
            return None
            
        try:
            device_index = int(self.mic_dropdown.get().split(':')[0])
            self.status_label.config(text="🔴 Recording 10 seconds...", fg='red')
            
            # Set progress to indeterminate during recording
            self.progress.config(mode='indeterminate')
            self.progress.start()
            
            # Record audio
            recording = sd.rec(
                int(self.sample_rate * self.record_seconds),
                samplerate=self.sample_rate,
                channels=1,
                device=device_index
            )
            sd.wait()  # Wait for recording to complete
            
            # Reset progress bar
            self.progress.stop()
            self.progress.config(mode='determinate')
            self.status_label.config(text="📊 Recording complete. Analyzing...", fg='orange')
            
            return recording.flatten()
            
        except Exception as e:
            messagebox.showerror("Recording Error", f"Failed to record audio: {str(e)}")
            self.progress.stop()
            self.progress.config(mode='determinate')
            return None

    def run_analysis(self):
        """Run complete analysis pipeline in separate thread"""
        try:
            # Record audio
            audio = self.record_audio()
            if audio is None:
                self.stop_record()
                return
            
            # Store recording
            self.current_recording = audio
            
            # Analyze audio
            detections = self.analyze_audio(audio, self.sample_rate)
            
            # Process results with timestamps
            self.detection_results.clear()
            for det in detections:
                # Create timestamp
                time_str = datetime.datetime.now().replace(
                    second=int(det['time']),
                    microsecond=int((det['time'] % 1) * 1e6)
                ).strftime('%H:%M:%S.%f')[:-3]
                
                det['timestamp'] = time_str
                self.detection_results.append(det)
            
            # Update GUI from main thread
            self.root.after(0, self.update_display)
            self.root.after(0, self.stop_record)
            
        except Exception as e:
            print(f"Analysis error: {e}")
            self.root.after(0, self.stop_record)

    def toggle_record(self):
        """Toggle recording state"""
        if self.is_recording:
            self.stop_record()
        else:
            self.start_record()

    def start_record(self):
        """Start recording and analysis"""
        # Validate prerequisites
        if not self.model:
            messagebox.showerror("Error", "Load model before starting detection.")
            return
            
        if len(self.gunshot_templates) < 1:
            messagebox.showerror("Error", "No gunshot samples loaded.")
            return
        
        # Start recording
        self.is_recording = True
        self.record_button.config(text="⏹️ Stop Detection", bg='red')
        self.status_label.config(text="🔴 Starting detection...", fg='red')
        self.progress['value'] = 0
        
        # Run analysis in separate thread
        threading.Thread(target=self.run_analysis, daemon=True).start()

    def stop_record(self):
        """Stop recording and reset UI"""
        self.is_recording = False
        self.record_button.config(text="🔴 Start Gunshot Detection (10s)", bg='#2e7d32')
        
        detections_count = len(self.detection_results)
        self.status_label.config(
            text=f"✅ Ready - {detections_count} gunshot(s) detected", fg='green')

    def upload_audio_file(self):
        """Upload and analyze audio file"""
        if not self.model:
            messagebox.showerror("Error", "Load model before analyzing file.")
            return
        
        # File dialog
        filename = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg *.m4a")]
        )
        
        if not filename:
            return
        
        self.status_label.config(text="📁 Loading and analyzing file...", fg='orange')
        
        def worker():
            """File processing worker thread"""
            try:
                # Load audio file
                audio, sr = librosa.load(filename, sr=self.sample_rate)
                self.current_recording = audio
                
                # Analyze audio
                detections = self.analyze_audio(audio, sr)
                
                # Process results
                self.detection_results.clear()
                for det in detections:
                    det['timestamp'] = f"File: {det['time']:.2f}s"
                    self.detection_results.append(det)
                
                # Update GUI from main thread
                self.root.after(0, self.update_display)
                self.root.after(0, lambda: self.status_label.config(
                    text=f"✅ File analysis completed. {len(detections)} detections found.",
                    fg='green'))
                    
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror(
                    "File Error", f"Failed to analyze file: {str(e)}"))
        
        # Run in separate thread
        threading.Thread(target=worker, daemon=True).start()

    def update_display(self):
        """Update results display and plots"""
        try:
            # Clear and update results list
            self.results_listbox.delete(0, tk.END)
            
            for i, det in enumerate(self.detection_results, 1):
                line = (f"#{i:02d} | {det['timestamp']} | "
                       f"Conf: {det['confidence']:.3f} | "
                       f"P/R: {det['peak_rms']:.1f} | "
                       f"SC: {det['spectral_centroid']:.0f} Hz")
                self.results_listbox.insert(tk.END, line)
            
            # Update summary
            total_detections = len(self.detection_results)
            self.summary_label.config(text=f"Total Detected Gunshots: {total_detections}")
            
            if self.detection_results:
                avg_conf = np.mean([d['confidence'] for d in self.detection_results])
                self.accuracy_label.config(
                    text=f"Average Confidence: {avg_conf:.3f} | "
                         f"Templates: {len(self.gunshot_templates)}")
            else:
                self.accuracy_label.config(
                    text=f"No gunshots detected | "
                         f"Templates Available: {len(self.gunshot_templates)}")
            
            # Update plots
            self.update_plot()
            
        except Exception as e:
            print(f"Display update error: {e}")

    def update_plot(self):
        """Update matplotlib plots"""
        try:
            # Clear and setup radar
            self.setup_radar()
            
            # Clear timeline
            self.ax_timeline.clear()
            self.ax_timeline.set_facecolor("#0a0a0a")
            
            if self.current_recording is not None:
                duration = len(self.current_recording) / self.sample_rate
                
                # Plot detection timeline
                if self.detection_results:
                    times = [det['time'] for det in self.detection_results]
                    confs = [det['confidence'] for det in self.detection_results]
                    
                    # Scatter plot of detections
                    self.ax_timeline.scatter(times, confs, c='#ff6600', s=100, 
                                           alpha=0.9, edgecolors='white', linewidth=1)
                    
                    # Add threshold lines
                    self.ax_timeline.axhline(self.detection_threshold, color='#ffd700', 
                                           linestyle='--', linewidth=2, alpha=0.8,
                                           label=f'Detection Threshold ({self.detection_threshold:.2f})')
                    
                    self.ax_timeline.axhline(self.template_similarity_threshold, color='#ff9800', 
                                           linestyle=':', linewidth=1.5, alpha=0.7,
                                           label=f'Template Match ({self.template_similarity_threshold:.2f})')
            
            # Configure timeline plot
            self.ax_timeline.set_title("Gunshot Detection Timeline", 
                                      color="white", fontsize=12)
            self.ax_timeline.set_xlabel("Time (seconds)", color="white")
            self.ax_timeline.set_ylabel("Detection Confidence", color="white")
            self.ax_timeline.set_ylim(0, 1)
            self.ax_timeline.tick_params(colors="white")
            self.ax_timeline.grid(True, alpha=0.3)
            
            if self.detection_results:
                self.ax_timeline.legend(facecolor="#1a1a1a", edgecolor="white", 
                                       labelcolor="white", loc='upper right')
            
            plt.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            print(f"Plot update error: {e}")

    def update_threshold(self, val):
        """Update detection threshold"""
        self.detection_threshold = float(val)
        self.threshold_label.config(text=f"{self.detection_threshold:.2f}")

    def update_template_threshold(self, val):
        """Update template similarity threshold"""
        self.template_similarity_threshold = float(val)
        self.template_label.config(text=f"{self.template_similarity_threshold:.2f}")

    def clear_results(self):
        """Clear all results and plots"""
        try:
            self.detection_results.clear()
            self.current_recording = None
            self.results_listbox.delete(0, tk.END)
            self.summary_label.config(text="Total Detected Gunshots: 0")
            self.accuracy_label.config(text="")
            
            # Reset radar and timeline
            self.setup_radar()
            
            self.ax_timeline.clear()
            self.ax_timeline.set_facecolor("#0a0a0a")
            self.ax_timeline.set_title("Gunshot Detection Timeline", color="white", fontsize=12)
            self.ax_timeline.set_xlabel("Time (seconds)", color="white")
            self.ax_timeline.set_ylabel("Detection Confidence", color="white")
            self.ax_timeline.set_ylim(0, 1)
            self.ax_timeline.tick_params(colors="white")
            self.ax_timeline.grid(True, alpha=0.3)
            
            plt.tight_layout()
            self.canvas.draw()
            self.progress['value'] = 0
            
        except Exception as e:
            print(f"Clear results error: {e}")

    def on_closing(self):
        """Handle application closing"""
        try:
            if self.is_recording:
                self.stop_record()
            self.root.destroy()
        except Exception as e:
            print(f"Closing error: {e}")

def main():
    """Main application entry point"""
    try:
        root = tk.Tk()
        app = shastraGunshotDetector(root)
        root.protocol("WM_DELETE_WINDOW", app.on_closing)
        root.mainloop()
    except Exception as e:
        print(f"Application error: {e}")
        messagebox.showerror("Application Error", f"Failed to start application: {str(e)}")

if __name__ == "__main__":
    main()
