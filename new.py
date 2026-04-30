import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import sounddevice as sd
import librosa
import tensorflow as tf
import threading
import time
import datetime
import os
from scipy.io import wavfile
import queue

class GunshotDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Kshastra - Gunshot Detection System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2c3e50')
        
        # Variables
        self.model = None
        self.scaler = None
        self.is_recording = False
        self.audio_data = []
        self.sample_rate = 44100
        self.chunk_duration = 1.0  # Analyze audio in 1-second chunks
        self.detection_threshold = 0.5
        self.audio_queue = queue.Queue()
        self.detection_results = []
        self.current_audio_file = None
        
        # Setup GUI
        self.setup_gui()
        self.load_model()
        self.get_audio_devices()
        
    def setup_gui(self):
        """Setup the main GUI layout"""
        # Main title
        title_label = tk.Label(self.root, text="Kshastra - Gunshot Detection System", 
                              font=("Arial", 20, "bold"), bg='#2c3e50', fg='white')
        title_label.pack(pady=10)
        
        # Top frame for controls
        control_frame = tk.Frame(self.root, bg='#34495e', relief='ridge', bd=2)
        control_frame.pack(fill='x', padx=10, pady=5)
        
        # Microphone selection
        mic_frame = tk.Frame(control_frame, bg='#34495e')
        mic_frame.pack(fill='x', padx=10, pady=5)
        
        tk.Label(mic_frame, text="Select Microphone:", font=("Arial", 12), 
                bg='#34495e', fg='white').pack(side='left')
        
        self.mic_var = tk.StringVar()
        self.mic_dropdown = ttk.Combobox(mic_frame, textvariable=self.mic_var, 
                                        width=40, state='readonly')
        self.mic_dropdown.pack(side='left', padx=10)
        
        # Control buttons frame
        button_frame = tk.Frame(control_frame, bg='#34495e')
        button_frame.pack(fill='x', padx=10, pady=5)
        
        # Recording controls
        self.record_button = tk.Button(button_frame, text="Start Recording", 
                                      command=self.toggle_recording,
                                      bg='#27ae60', fg='white', font=("Arial", 12, "bold"),
                                      width=15, height=2)
        self.record_button.pack(side='left', padx=5)
        
        # File upload button
        self.upload_button = tk.Button(button_frame, text="Upload Audio File", 
                                      command=self.upload_audio_file,
                                      bg='#3498db', fg='white', font=("Arial", 12, "bold"),
                                      width=15, height=2)
        self.upload_button.pack(side='left', padx=5)
        
        # Clear results button
        self.clear_button = tk.Button(button_frame, text="Clear Results", 
                                     command=self.clear_results,
                                     bg='#e74c3c', fg='white', font=("Arial", 12, "bold"),
                                     width=15, height=2)
        self.clear_button.pack(side='left', padx=5)
        
        # Threshold adjustment
        threshold_frame = tk.Frame(control_frame, bg='#34495e')
        threshold_frame.pack(fill='x', padx=10, pady=5)
        
        tk.Label(threshold_frame, text="Detection Threshold:", font=("Arial", 12), 
                bg='#34495e', fg='white').pack(side='left')
        
        self.threshold_var = tk.DoubleVar(value=0.5)
        self.threshold_scale = tk.Scale(threshold_frame, from_=0.1, to=0.9, 
                                       resolution=0.1, orient='horizontal',
                                       variable=self.threshold_var,
                                       command=self.update_threshold,
                                       bg='#34495e', fg='white', length=200)
        self.threshold_scale.pack(side='left', padx=10)
        
        self.threshold_label = tk.Label(threshold_frame, text="0.5", 
                                       font=("Arial", 12), bg='#34495e', fg='white')
        self.threshold_label.pack(side='left')
        
        # Status frame
        status_frame = tk.Frame(self.root, bg='#34495e', relief='ridge', bd=2)
        status_frame.pack(fill='x', padx=10, pady=5)
        
        self.status_label = tk.Label(status_frame, text="Ready - Load model and select microphone", 
                                    font=("Arial", 12), bg='#34495e', fg='white')
        self.status_label.pack(pady=5)
        
        # Progress bar
        self.progress = ttk.Progressbar(status_frame, mode='indeterminate')
        self.progress.pack(fill='x', padx=10, pady=5)
        
        # Main content frame
        content_frame = tk.Frame(self.root, bg='#2c3e50')
        content_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Left frame for timeline
        left_frame = tk.Frame(content_frame, bg='#34495e', relief='ridge', bd=2)
        left_frame.pack(side='left', fill='both', expand=True, padx=(0, 5))
        
        tk.Label(left_frame, text="Gunshot Detection Timeline", 
                font=("Arial", 14, "bold"), bg='#34495e', fg='white').pack(pady=5)
        
        # Timeline canvas
        self.setup_timeline(left_frame)
        
        # Right frame for results
        right_frame = tk.Frame(content_frame, bg='#34495e', relief='ridge', bd=2, width=300)
        right_frame.pack(side='right', fill='y', padx=(5, 0))
        right_frame.pack_propagate(False)
        
        tk.Label(right_frame, text="Detection Results", 
                font=("Arial", 14, "bold"), bg='#34495e', fg='white').pack(pady=5)
        
        # Results listbox with scrollbar
        results_frame = tk.Frame(right_frame, bg='#34495e')
        results_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.results_listbox = tk.Listbox(results_frame, font=("Arial", 10), 
                                         bg='#ecf0f1', fg='#2c3e50')
        scrollbar = tk.Scrollbar(results_frame, orient='vertical', command=self.results_listbox.yview)
        self.results_listbox.configure(yscrollcommand=scrollbar.set)
        
        self.results_listbox.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Summary frame
        summary_frame = tk.Frame(right_frame, bg='#34495e')
        summary_frame.pack(fill='x', padx=10, pady=5)
        
        self.summary_label = tk.Label(summary_frame, text="Total Detections: 0", 
                                     font=("Arial", 12, "bold"), bg='#34495e', fg='white')
        self.summary_label.pack()
        
    def setup_timeline(self, parent):
        """Setup the timeline matplotlib canvas"""
        self.fig, self.ax = plt.subplots(figsize=(10, 6), facecolor='#34495e')
        self.ax.set_facecolor('#2c3e50')
        self.ax.set_xlabel('Time (seconds)', color='white')
        self.ax.set_ylabel('Detection Confidence', color='white')
        self.ax.set_title('Gunshot Detection Timeline', color='white', fontsize=14, fontweight='bold')
        self.ax.tick_params(colors='white')
        self.ax.grid(True, alpha=0.3)
        
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=5, pady=5)
        
    def get_audio_devices(self):
        """Get available audio input devices"""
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
            messagebox.showerror("Error", f"Failed to get audio devices: {str(e)}")
    
    def load_model(self):
        """Load the trained gunshot detection model"""
        try:
            # Try to load TensorFlow model first
            script_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(script_dir, 'model', 'gunshot_classifier.keras')
            
            if os.path.exists(model_path):
                self.model = tf.keras.models.load_model(model_path)
                self.status_label.config(text="TensorFlow model loaded successfully - Ready to detect gunshots")
                return
            
            # Try loading pickle model
            import pickle
            model_path = os.path.join(script_dir, 'saved_model.pkl')
            scaler_path = os.path.join(script_dir, 'saved_scaler.pkl')
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                self.status_label.config(text="Scikit-learn model loaded successfully - Ready to detect gunshots")
                return
            
            # No model found
            messagebox.showwarning("Model Not Found", 
                                 "No trained model found. Please train a model first using train_model.py or train_pkl.py")
            self.status_label.config(text="No model loaded - Train a model first")
            
        except Exception as e:
            messagebox.showerror("Model Loading Error", f"Failed to load model: {str(e)}")
            self.status_label.config(text="Model loading failed")
    
    def extract_features(self, audio_data, sr=44100):
        """Extract MFCC features from audio data"""
        try:
            mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=13, n_fft=2048, hop_length=512)
            return np.mean(mfccs.T, axis=0)
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None
    
    def predict_gunshot(self, features):
        """Predict if audio contains gunshot"""
        if self.model is None:
            return 0.0
            
        try:
            features = features.reshape(1, -1)
            
            # Check if it's a TensorFlow model or sklearn model
            if hasattr(self.model, 'predict_proba'):
                # sklearn model
                if self.scaler is not None:
                    features = self.scaler.transform(features)
                prediction = self.model.predict_proba(features)[0]
                return prediction[1] if len(prediction) > 1 else prediction[0]
            else:
                # TensorFlow model
                prediction = self.model.predict(features, verbose=0)
                return prediction[0][0]
                
        except Exception as e:
            print(f"Prediction error: {e}")
            return 0.0
    
    def audio_callback(self, indata, frames, time_info, status):
        """Callback function for audio recording"""
        if status:
            print(f"Audio callback status: {status}")
        
        # Add audio data to queue for processing
        self.audio_queue.put(indata.copy())
    
    def process_audio_chunk(self, audio_chunk, start_time):
        """Process a chunk of audio data"""
        audio_flat = audio_chunk.flatten()
        
        # Extract features
        features = self.extract_features(audio_flat, self.sample_rate)
        if features is None:
            return
        
        # Predict gunshot
        confidence = self.predict_gunshot(features)
        
        # Check if detection exceeds threshold
        if confidence > self.detection_threshold:
            detection_time = start_time + len(audio_flat) / (2 * self.sample_rate)
            
            # Add to results
            self.detection_results.append({
                'time': detection_time,
                'confidence': confidence,
                'timestamp': datetime.datetime.now().strftime("%H:%M:%S")
            })
            
            # Update GUI
            self.root.after(0, self.update_results_display)
    
    def process_audio_queue(self):
        """Process audio data from queue"""
        start_time = 0
        
        while self.is_recording:
            try:
                # Get audio chunk from queue
                audio_chunk = self.audio_queue.get(timeout=0.1)
                
                # Process the chunk
                threading.Thread(target=self.process_audio_chunk, 
                               args=(audio_chunk, start_time), daemon=True).start()
                
                start_time += self.chunk_duration
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Audio processing error: {e}")
    
    def toggle_recording(self):
        """Start or stop audio recording"""
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        """Start recording audio from selected microphone"""
        if self.model is None:
            messagebox.showerror("Error", "No model loaded. Please load a model first.")
            return
        
        try:
            # Get selected device
            device_str = self.mic_var.get()
            if not device_str:
                messagebox.showerror("Error", "Please select a microphone.")
                return
            
            device_id = int(device_str.split(':')[0])
            
            # Clear previous results
            self.clear_results()
            
            # Update UI
            self.is_recording = True
            self.record_button.config(text="Stop Recording", bg='#e74c3c')
            self.status_label.config(text="Recording and analyzing audio...")
            self.progress.start()
            
            # Start recording
            chunk_size = int(self.sample_rate * self.chunk_duration)
            self.stream = sd.InputStream(
                device=device_id,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=chunk_size,
                callback=self.audio_callback
            )
            self.stream.start()
            
            # Start audio processing thread
            self.processing_thread = threading.Thread(target=self.process_audio_queue, daemon=True)
            self.processing_thread.start()
            
        except Exception as e:
            messagebox.showerror("Recording Error", f"Failed to start recording: {str(e)}")
            self.is_recording = False
            self.record_button.config(text="Start Recording", bg='#27ae60')
            self.progress.stop()
    
    def stop_recording(self):
        """Stop audio recording"""
        try:
            self.is_recording = False
            
            if hasattr(self, 'stream'):
                self.stream.stop()
                self.stream.close()
            
            # Update UI
            self.record_button.config(text="Start Recording", bg='#27ae60')
            self.status_label.config(text="Recording stopped")
            self.progress.stop()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to stop recording: {str(e)}")
    
    def upload_audio_file(self):
        """Upload and analyze an audio file"""
        if self.model is None:
            messagebox.showerror("Error", "No model loaded. Please load a model first.")
            return
        
        file_path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio Files", "*.wav *.mp3 *.flac *.m4a")]
        )
        
        if not file_path:
            return
        
        try:
            self.current_audio_file = file_path
            self.status_label.config(text="Analyzing uploaded audio file...")
            self.progress.start()
            
            # Clear previous results
            self.clear_results()
            
            # Process file in a separate thread
            threading.Thread(target=self.analyze_audio_file, args=(file_path,), daemon=True).start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process audio file: {str(e)}")
            self.progress.stop()
    
    def analyze_audio_file(self, file_path):
        """Analyze an uploaded audio file"""
        try:
            # Load audio file
            audio_data, sr = librosa.load(file_path, sr=None)
            duration = len(audio_data) / sr
            
            # Process file in chunks
            chunk_size = int(sr * self.chunk_duration)
            
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i + chunk_size]
                
                if len(chunk) < chunk_size:
                    # Pad the last chunk
                    chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
                
                # Extract features and predict
                features = self.extract_features(chunk, sr)
                if features is not None:
                    confidence = self.predict_gunshot(features)
                    
                    if confidence > self.detection_threshold:
                        detection_time = i / sr
                        
                        self.detection_results.append({
                            'time': detection_time,
                            'confidence': confidence,
                            'timestamp': f"File: {detection_time:.1f}s"
                        })
            
            # Update GUI
            self.root.after(0, lambda: [
                self.update_results_display(),
                self.status_label.config(text=f"File analysis complete - {len(self.detection_results)} detections found"),
                self.progress.stop()
            ])
            
        except Exception as e:
            self.root.after(0, lambda: [
                messagebox.showerror("Error", f"Failed to analyze audio file: {str(e)}"),
                self.progress.stop()
            ])
    
    def update_results_display(self):
        """Update the results display"""
        # Update results listbox
        self.results_listbox.delete(0, tk.END)
        
        for detection in self.detection_results:
            result_text = f"{detection['timestamp']}: {detection['confidence']:.3f} confidence"
            self.results_listbox.insert(tk.END, result_text)
        
        # Update summary
        self.summary_label.config(text=f"Total Detections: {len(self.detection_results)}")
        
        # Update timeline
        self.update_timeline()
    
    def update_timeline(self):
        """Update the timeline plot"""
        self.ax.clear()
        self.ax.set_facecolor('#2c3e50')
        self.ax.set_xlabel('Time (seconds)', color='white')
        self.ax.set_ylabel('Detection Confidence', color='white')
        self.ax.set_title('Gunshot Detection Timeline', color='white', fontsize=14, fontweight='bold')
        self.ax.tick_params(colors='white')
        self.ax.grid(True, alpha=0.3)
        
        if self.detection_results:
            times = [d['time'] for d in self.detection_results]
            confidences = [d['confidence'] for d in self.detection_results]
            
            # Plot detections as scatter points
            self.ax.scatter(times, confidences, c='red', s=50, alpha=0.7, label='Gunshot Detection')
            
            # Add threshold line
            if times:
                self.ax.axhline(y=self.detection_threshold, color='yellow', 
                               linestyle='--', alpha=0.7, label=f'Threshold ({self.detection_threshold})')
            
            self.ax.legend()
            
            # Set y-axis limits
            self.ax.set_ylim(0, 1)
        
        self.canvas.draw()
    
    def update_threshold(self, value):
        """Update detection threshold"""
        self.detection_threshold = float(value)
        self.threshold_label.config(text=f"{self.detection_threshold:.1f}")
        
        # Re-filter results based on new threshold
        original_results = self.detection_results.copy()
        self.detection_results = [d for d in original_results if d['confidence'] > self.detection_threshold]
        self.update_results_display()
    
    def clear_results(self):
        """Clear all detection results"""
        self.detection_results.clear()
        self.results_listbox.delete(0, tk.END)
        self.summary_label.config(text="Total Detections: 0")
        
        # Clear timeline
        self.ax.clear()
        self.ax.set_facecolor('#2c3e50')
        self.ax.set_xlabel('Time (seconds)', color='white')
        self.ax.set_ylabel('Detection Confidence', color='white')
        self.ax.set_title('Gunshot Detection Timeline', color='white', fontsize=14, fontweight='bold')
        self.ax.tick_params(colors='white')
        self.ax.grid(True, alpha=0.3)
        self.canvas.draw()
    
    def on_closing(self):
        """Handle application closing"""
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
