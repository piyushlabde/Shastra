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
import pickle
import time

class GunshotDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("शस्त्र(Shastra) - Gunshot Detection")
        self.root.geometry("1200x900")
        self.root.configure(bg='#2c3e50')
        
        # Variables
        self.model = None
        self.scaler = None
        self.is_recording = False
        self.sample_rate = 22050  # Reduced for better performance
        self.recording_duration = 10.0
        self.audio_buffer = []
        self.detection_threshold = 0.8
        self.detection_results = []
        
        # Recording state
        self.recording_start_time = 0
        self.stream = None
        
        # Setup GUI
        self.setup_gui()
        self.root.after(100, self.load_model)
        self.root.after(200, self.get_audio_devices)
        
    def setup_gui(self):
        # Title
        title_label = tk.Label(self.root, text="शस्त्र(shastra) - Gunshot Detection",
                              font=("Arial", 18, "bold"), bg='#2c3e50', fg='white')
        title_label.pack(pady=10)
        
        # Control frame
        control_frame = tk.Frame(self.root, bg='#34495e', bd=2, relief='ridge')
        control_frame.pack(fill='x', padx=10, pady=5)
        
        # Device selection
        device_frame = tk.Frame(control_frame, bg='#34495e')
        device_frame.pack(fill='x', padx=10, pady=5)
        tk.Label(device_frame, text="Microphone:", font=("Arial", 11),
                 bg='#34495e', fg='white').pack(side='left')
        self.mic_var = tk.StringVar()
        self.mic_dropdown = ttk.Combobox(device_frame, textvariable=self.mic_var,
                                         width=35, state='readonly')
        self.mic_dropdown.pack(side='left', padx=10)
        
        # Buttons
        button_frame = tk.Frame(control_frame, bg='#34495e')
        button_frame.pack(fill='x', padx=10, pady=5)
        
        self.record_button = tk.Button(button_frame, text="🎤 Record 10 Seconds",
                                       command=self.toggle_recording,
                                       bg='#27ae60', fg='white',
                                       font=("Arial", 12, "bold"),
                                       width=18, height=2)
        self.record_button.pack(side='left', padx=5)
        
        upload_button = tk.Button(button_frame, text="📁 Upload File",
                                  command=self.upload_audio_file,
                                  bg='#3498db', fg='white',
                                  font=("Arial", 12, "bold"),
                                  width=12, height=2)
        upload_button.pack(side='left', padx=5)
        
        clear_button = tk.Button(button_frame, text="🗑️ Clear",
                                 command=self.clear_results,
                                 bg='#e74c3c', fg='white',
                                 font=("Arial", 12, "bold"),
                                 width=8, height=2)
        clear_button.pack(side='left', padx=5)
        
        # Threshold
        threshold_frame = tk.Frame(control_frame, bg='#34495e')
        threshold_frame.pack(fill='x', padx=10, pady=5)
        tk.Label(threshold_frame, text="Threshold:", font=("Arial", 11),
                 bg='#34495e', fg='white').pack(side='left')
        self.threshold_var = tk.DoubleVar(value=0.8)
        threshold_scale = tk.Scale(threshold_frame, from_=0.5, to=0.95, resolution=0.05,
                                   orient='horizontal', variable=self.threshold_var,
                                   bg='#34495e', fg='white', length=150)
        threshold_scale.pack(side='left', padx=10)
        self.threshold_label = tk.Label(threshold_frame, text="0.80",
                                        font=("Arial", 11), bg='#34495e', fg='white')
        self.threshold_label.pack(side='left')
        threshold_scale.config(command=self.update_threshold)
        
        # Status area
        status_frame = tk.Frame(self.root, bg='#34495e', bd=2, relief='ridge')
        status_frame.pack(fill='x', padx=10, pady=5)
        
        self.status_label = tk.Label(status_frame, text="🔄 Loading model...",
                                     font=("Arial", 12), bg='#34495e', fg='white')
        self.status_label.pack(pady=5)
        
        # Progress and countdown
        progress_frame = tk.Frame(status_frame, bg='#34495e')
        progress_frame.pack(fill='x', padx=10, pady=5)
        
        self.countdown_label = tk.Label(progress_frame, text="",
                                        font=("Arial", 14, "bold"), bg='#34495e', fg='#e74c3c')
        self.countdown_label.pack()
        
        self.progress = ttk.Progressbar(progress_frame, mode='determinate', length=400)
        self.progress.pack(fill='x', pady=5)
        
        # Main content frame
        main_frame = tk.Frame(self.root, bg='#2c3e50')
        main_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Results area (left side)
        results_frame = tk.Frame(main_frame, bg='#34495e', bd=2, relief='ridge')
        results_frame.pack(side='left', fill='both', expand=True, padx=(0, 5))
        
        tk.Label(results_frame, text="🎯 Detection Results",
                 font=("Arial", 14, "bold"), bg='#34495e', fg='white').pack(pady=5)
        
        # Results list
        list_frame = tk.Frame(results_frame, bg='#34495e')
        list_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.results_listbox = tk.Listbox(list_frame, font=("Arial", 10),
                                          bg='#ecf0f1', fg='#2c3e50', height=10)
        scrollbar = tk.Scrollbar(list_frame, orient='vertical', command=self.results_listbox.yview)
        self.results_listbox.configure(yscrollcommand=scrollbar.set)
        self.results_listbox.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Summary
        self.summary_label = tk.Label(results_frame, text="Sessions: 0 | Detections: 0",
                                      font=("Arial", 12, "bold"), bg='#34495e', fg='white')
        self.summary_label.pack(pady=5)
        
        self.latest_label = tk.Label(results_frame, text="Ready to record",
                                     font=("Arial", 10), bg='#34495e', fg='#bdc3c7',
                                     wraplength=400)
        self.latest_label.pack(pady=5)
        
        # Timeline graph area (right side)
        graph_frame = tk.Frame(main_frame, bg='#34495e', bd=2, relief='ridge')
        graph_frame.pack(side='right', fill='both', expand=True, padx=(5, 0))
        
        tk.Label(graph_frame, text="📊 Detection Timeline",
                 font=("Arial", 14, "bold"), bg='#34495e', fg='white').pack(pady=5)
        
        # Create matplotlib figure
        try:
            plt.style.use('dark_background')
            self.fig, self.ax = plt.subplots(figsize=(6, 8), facecolor='#34495e')
            self.ax.set_facecolor('#2c3e50')
            
            # Initial plot setup
            self.ax.set_xlabel('Session Number', color='white', fontsize=10)
            self.ax.set_ylabel('Confidence Score', color='white', fontsize=10)
            self.ax.set_title('Gunshot Detection Timeline', color='white', fontsize=12, fontweight='bold')
            self.ax.tick_params(colors='white', labelsize=9)
            self.ax.grid(True, alpha=0.3, color='white')
            self.ax.set_ylim(0, 1)
            
            # Add threshold line
            self.threshold_line = self.ax.axhline(self.detection_threshold, color='yellow', 
                                                 linestyle='--', alpha=0.8, label='Threshold')
            
            # Initialize empty scatter plots
            self.gunshot_scatter = self.ax.scatter([], [], c='red', s=60, alpha=0.8, 
                                                  label='Gunshot Detected', marker='o')
            self.no_gunshot_scatter = self.ax.scatter([], [], c='green', s=40, alpha=0.6, 
                                                     label='No Gunshot', marker='x')
            
            self.ax.legend(facecolor='#34495e', edgecolor='white', labelcolor='white', fontsize=9)
            
            # Create canvas
            self.canvas = FigureCanvasTkAgg(self.fig, graph_frame)
            self.canvas.draw()
            self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=5, pady=5)
            
        except Exception as e:
            print(f"❌ Graph setup error: {e}")
            # Fallback label if matplotlib fails
            tk.Label(graph_frame, text="Graph unavailable", 
                    bg='#34495e', fg='#e74c3c', font=("Arial", 12)).pack(expand=True)
        
    def update_timeline_graph(self):
        """Update the timeline graph with latest results"""
        try:
            if not hasattr(self, 'ax') or not self.detection_results:
                return
            
            # Clear previous scatter plots
            self.ax.clear()
            
            # Recreate plot setup
            self.ax.set_facecolor('#2c3e50')
            self.ax.set_xlabel('Session Number', color='white', fontsize=10)
            self.ax.set_ylabel('Confidence Score', color='white', fontsize=10)
            self.ax.set_title('Gunshot Detection Timeline', color='white', fontsize=12, fontweight='bold')
            self.ax.tick_params(colors='white', labelsize=9)
            self.ax.grid(True, alpha=0.3, color='white')
            self.ax.set_ylim(0, 1)
            
            # Add threshold line
            self.ax.axhline(self.detection_threshold, color='yellow', linestyle='--', 
                           alpha=0.8, label='Threshold')
            
            # Separate gunshot and no-gunshot detections
            gunshot_sessions = []
            gunshot_confidences = []
            no_gunshot_sessions = []
            no_gunshot_confidences = []
            
            for result in self.detection_results:
                session = result['session']
                confidence = result['confidence']
                
                if result['is_gunshot']:
                    gunshot_sessions.append(session)
                    gunshot_confidences.append(confidence)
                else:
                    no_gunshot_sessions.append(session)
                    no_gunshot_confidences.append(confidence)
            
            # Plot gunshot detections
            if gunshot_sessions:
                self.ax.scatter(gunshot_sessions, gunshot_confidences, c='red', s=80, 
                               alpha=0.9, label='🚨 Gunshot Detected', marker='o', edgecolors='white')
            
            # Plot no-gunshot detections
            if no_gunshot_sessions:
                self.ax.scatter(no_gunshot_sessions, no_gunshot_confidences, c='green', s=50, 
                               alpha=0.7, label='✅ No Gunshot', marker='x', linewidths=2)
            
            # Set x-axis limits
            if self.detection_results:
                max_session = max(r['session'] for r in self.detection_results)
                self.ax.set_xlim(0, max(max_session + 1, 5))
            else:
                self.ax.set_xlim(0, 5)
            
            # Add legend
            self.ax.legend(facecolor='#34495e', edgecolor='white', labelcolor='white', fontsize=9)
            
            # Add annotations for recent detections
            if len(self.detection_results) <= 10:  # Only annotate if not too crowded
                for result in self.detection_results[-3:]:  # Last 3 results
                    session = result['session']
                    confidence = result['confidence']
                    if result['is_gunshot']:
                        self.ax.annotate(f'{confidence:.2f}', 
                                        (session, confidence),
                                        xytext=(5, 5), textcoords='offset points',
                                        fontsize=8, color='white', alpha=0.8)
            
            # Refresh canvas
            self.canvas.draw()
            
        except Exception as e:
            print(f"❌ Graph update error: {e}")
    
    def get_audio_devices(self):
        """Get available audio devices"""
        try:
            devices = sd.query_devices()
            inputs = [f"{i}: {d['name']}" for i, d in enumerate(devices) 
                     if d['max_input_channels'] > 0]
            
            if inputs:
                self.mic_dropdown['values'] = inputs
                self.mic_dropdown.set(inputs[0])
            else:
                self.mic_dropdown['values'] = ["No devices available"]
                
        except Exception as e:
            print(f"❌ Audio device error: {e}")
            self.mic_dropdown['values'] = ["Error loading devices"]
        
    def load_model(self):
        """Load ML model in background"""
        def load_in_background():
            try:
                base = os.path.dirname(__file__)
                
                # Try TensorFlow model
                keras_path = os.path.join(base, 'model', 'gunshot_classifier.keras')
                if os.path.exists(keras_path):
                    self.model = tf.keras.models.load_model(keras_path)
                    self.root.after(0, lambda: self.status_label.config(text="✅ TensorFlow model loaded"))
                    return
                
                # Try scikit-learn model
                model_path = os.path.join(base, 'saved_model.pkl')
                scaler_path = os.path.join(base, 'saved_scaler.pkl')
                
                if os.path.exists(model_path) and os.path.exists(scaler_path):
                    with open(model_path, 'rb') as f:
                        self.model = pickle.load(f)
                    with open(scaler_path, 'rb') as f:
                        self.scaler = pickle.load(f)
                    self.root.after(0, lambda: self.status_label.config(text="✅ Scikit-learn model loaded"))
                    return
                
                self.root.after(0, lambda: self.status_label.config(text="❌ No model found"))
                
            except Exception as e:
                print(f"❌ Model loading error: {e}")
                self.root.after(0, lambda: self.status_label.config(text="❌ Model loading failed"))
        
        threading.Thread(target=load_in_background, daemon=True).start()
    
    def audio_callback(self, indata, frames, time, status):
        """Non-blocking audio callback"""
        if self.is_recording:
            self.audio_buffer.append(indata[:, 0].copy())  # Take first channel
    
    def update_progress(self):
        """Update progress during recording"""
        if not self.is_recording:
            return
            
        elapsed = time.time() - self.recording_start_time
        remaining = max(0, self.recording_duration - elapsed)
        
        if remaining > 0:
            # Update countdown and progress
            self.countdown_label.config(text=f"Recording: {remaining:.1f}s")
            progress_val = (elapsed / self.recording_duration) * 100
            self.progress['value'] = min(100, progress_val)
            
            # Schedule next update
            self.root.after(100, self.update_progress)
        else:
            # Recording finished
            self.stop_recording()
    
    def toggle_recording(self):
        """Start or stop recording"""
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        """Start non-blocking recording"""
        if self.model is None:
            messagebox.showerror("No Model", "Please wait for model to load!")
            return
            
        device_str = self.mic_var.get()
        if not device_str or "No devices" in device_str or "Error" in device_str:
            messagebox.showerror("No Device", "Please select a valid microphone!")
            return
        
        try:
            device_id = int(device_str.split(":")[0])
        except:
            messagebox.showerror("Invalid Device", "Please select a valid microphone!")
            return
        
        try:
            # Clear buffer and setup
            self.audio_buffer.clear()
            self.is_recording = True
            self.recording_start_time = time.time()
            
            # Update UI
            self.record_button.config(text="⏹️ Stop Recording", bg='#e74c3c')
            self.status_label.config(text="🎤 Recording in progress...")
            self.progress['value'] = 0
            
            # Start audio stream
            self.stream = sd.InputStream(
                device=device_id,
                channels=1,
                samplerate=self.sample_rate,
                callback=self.audio_callback,
                blocksize=1024  # Small blocks for responsiveness
            )
            self.stream.start()
            
            # Start progress updates
            self.update_progress()
            
            print(f"🎤 Started recording for {self.recording_duration} seconds")
            
        except Exception as e:
            print(f"❌ Recording start error: {e}")
            messagebox.showerror("Recording Error", f"Failed to start recording: {e}")
            self.reset_ui()
    
    def stop_recording(self):
        """Stop recording and analyze"""
        if not self.is_recording:
            return
            
        self.is_recording = False
        
        try:
            if self.stream:
                self.stream.stop()
                self.stream.close()
                self.stream = None
        except:
            pass
        
        # Update UI
        self.countdown_label.config(text="🔍 Analyzing...", fg='#f39c12')
        self.progress['value'] = 100
        self.record_button.config(text="🔄 Analyzing...", bg='#f39c12', state='disabled')
        
        # Analyze in background
        if self.audio_buffer:
            threading.Thread(target=self.analyze_audio, daemon=True).start()
        else:
            self.show_result(False, 0.0, "No audio recorded")
    
    def analyze_audio(self):
        """Analyze recorded audio in background"""
        try:
            # Combine audio chunks
            if not self.audio_buffer:
                self.root.after(0, lambda: self.show_result(False, 0.0, "No audio data"))
                return
            
            audio_data = np.concatenate(self.audio_buffer)
            
            # Basic checks
            max_amp = np.max(np.abs(audio_data))
            if max_amp < 0.01:
                self.root.after(0, lambda: self.show_result(False, 0.0, "Audio too quiet"))
                return
            
            # Extract features
            try:
                mfccs = librosa.feature.mfcc(y=audio_data, sr=self.sample_rate, n_mfcc=13)
                features = np.mean(mfccs.T, axis=0)
            except Exception as e:
                print(f"❌ Feature extraction error: {e}")
                self.root.after(0, lambda: self.show_result(False, 0.0, "Feature extraction failed"))
                return
            
            # ML prediction
            try:
                confidence = self.predict_gunshot(features)
            except Exception as e:
                print(f"❌ Prediction error: {e}")
                confidence = 0.0
            
            # Determine result
            is_gunshot = confidence >= self.detection_threshold
            analysis = f"Confidence: {confidence:.3f}, Duration: {len(audio_data)/self.sample_rate:.1f}s"
            
            # Update UI in main thread
            self.root.after(0, lambda: self.show_result(is_gunshot, confidence, analysis))
            
        except Exception as e:
            print(f"❌ Analysis error: {e}")
            self.root.after(0, lambda: self.show_result(False, 0.0, f"Analysis failed: {e}"))
    
    def predict_gunshot(self, features):
        """Get ML prediction"""
        if self.model is None:
            return 0.0
        
        try:
            x = features.reshape(1, -1)
            
            if hasattr(self.model, "predict_proba"):
                if hasattr(self, 'scaler') and self.scaler is not None:
                    x = self.scaler.transform(x)
                probs = self.model.predict_proba(x)[0]
                return float(probs[1] if len(probs) > 1 else probs[0])
            else:
                return float(self.model.predict(x, verbose=0)[0][0])
                
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return 0.0
    
    def show_result(self, is_gunshot, confidence, analysis):
        """Show analysis result and update graph"""
        try:
            # Add to results
            session = len(self.detection_results) + 1
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            
            result = {
                "session": session,
                "timestamp": timestamp,
                "is_gunshot": is_gunshot,
                "confidence": confidence,
                "analysis": analysis
            }
            self.detection_results.append(result)
            
            # Update UI
            if is_gunshot:
                self.status_label.config(text="🚨 GUNSHOT DETECTED!")
                self.countdown_label.config(text="🚨 GUNSHOT DETECTED!", fg='#e74c3c')
                result_text = f"#{session} {timestamp}: 🚨 GUNSHOT ({confidence:.3f})"
                print(f"🚨 GUNSHOT DETECTED! Confidence: {confidence:.3f}")
            else:
                self.status_label.config(text="✅ No gunshot detected")
                self.countdown_label.config(text="✅ No gunshot", fg='#27ae60')
                result_text = f"#{session} {timestamp}: ✅ No gunshot ({confidence:.3f})"
                print(f"✅ No gunshot detected. Confidence: {confidence:.3f}")
            
            # Update results list
            self.results_listbox.insert(tk.END, result_text)
            self.results_listbox.see(tk.END)
            
            # Update summary
            detections = sum(1 for r in self.detection_results if r["is_gunshot"])
            self.summary_label.config(text=f"Sessions: {len(self.detection_results)} | Detections: {detections}")
            self.latest_label.config(text=f"Latest: {analysis}")
            
            # Update timeline graph
            self.update_timeline_graph()
            
        except Exception as e:
            print(f"❌ UI update error: {e}")
        finally:
            self.reset_ui()
    
    def reset_ui(self):
        """Reset UI to ready state"""
        self.record_button.config(text="🎤 Record 10 Seconds", bg='#27ae60', state='normal')
        self.progress['value'] = 0
        self.countdown_label.config(text="")
    
    def update_threshold(self, val):
        """Update detection threshold and graph"""
        self.detection_threshold = float(val)
        self.threshold_label.config(text=f"{self.detection_threshold:.2f}")
        # Update threshold line on graph
        if hasattr(self, 'ax'):
            self.update_timeline_graph()
    
    def upload_audio_file(self):
        """Upload and analyze audio file"""
        file_path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio Files", "*.wav *.mp3 *.flac *.m4a")]
        )
        if not file_path:
            return
        
        self.status_label.config(text="📁 Loading file...")
        threading.Thread(target=self.analyze_file, args=(file_path,), daemon=True).start()
    
    def analyze_file(self, file_path):
        """Analyze uploaded file"""
        try:
            audio, sr = librosa.load(file_path, sr=self.sample_rate, duration=10.0)
            
            # Simulate buffer
            self.audio_buffer = [audio]
            
            # Analyze
            self.analyze_audio()
            
        except Exception as e:
            print(f"❌ File analysis error: {e}")
            self.root.after(0, lambda: messagebox.showerror("File Error", f"Failed to analyze file: {e}"))
    
    def clear_results(self):
        """Clear all results and graph"""
        self.detection_results.clear()
        self.results_listbox.delete(0, tk.END)
        self.summary_label.config(text="Sessions: 0 | Detections: 0")
        self.latest_label.config(text="Ready to record")
        self.status_label.config(text="✅ Results cleared")
        self.countdown_label.config(text="")
        self.progress['value'] = 0
        
        # Clear and reset graph
        if hasattr(self, 'ax'):
            self.ax.clear()
            self.ax.set_facecolor('#2c3e50')
            self.ax.set_xlabel('Session Number', color='white', fontsize=10)
            self.ax.set_ylabel('Confidence Score', color='white', fontsize=10)
            self.ax.set_title('Gunshot Detection Timeline', color='white', fontsize=12, fontweight='bold')
            self.ax.tick_params(colors='white', labelsize=9)
            self.ax.grid(True, alpha=0.3, color='white')
            self.ax.set_ylim(0, 1)
            self.ax.set_xlim(0, 5)
            self.ax.axhline(self.detection_threshold, color='yellow', linestyle='--', 
                           alpha=0.8, label='Threshold')
            self.ax.legend(facecolor='#34495e', edgecolor='white', labelcolor='white', fontsize=9)
            self.canvas.draw()
    
    def on_closing(self):
        """Clean shutdown"""
        self.is_recording = False
        if hasattr(self, 'stream') and self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except:
                pass
        self.root.destroy()

def main():
    try:
        root = tk.Tk()
        app = GunshotDetectorGUI(root)
        root.protocol("WM_DELETE_WINDOW", app.on_closing)
        root.mainloop()
    except Exception as e:
        print(f"❌ Fatal error: {e}")

if __name__ == "__main__":
    main()
