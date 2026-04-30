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
        self.root.title("Shastra - Gunshot Detection System")
        self.root.geometry("1600x900")
        self.root.configure(bg='#000000')  # black background

        # State and model vars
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

        angles = np.linspace(0, 2*np.pi, NUM_MICS, endpoint=False)
        self.mic_positions = np.column_stack((np.cos(angles), np.sin(angles))) * MIC_DISTANCE
        self.weights = np.ones(NUM_MICS)

        self.setup_gui()
        self.load_model()
        self.get_audio_devices()

    def setup_gui(self):
        # Header
        tk.Label(self.root,
                 text="शस्त्र - SHASTRA",
                 font=("Helvetica", 24, "bold"),
                 bg='#000000', fg='white').pack(pady=20)

        # Control panel
        ctrl = tk.Frame(self.root, bg='#111111')
        ctrl.pack(fill='x', padx=20, pady=10)

        # Mic selector
        tk.Label(ctrl, text="Microphone:", font=("Arial",12),
                 bg='#111111', fg='white').pack(side='left', padx=(10,5))
        self.mic_var = tk.StringVar()
        self.mic_dropdown = ttk.Combobox(ctrl, textvariable=self.mic_var,
                                         width=40, state='readonly')
        self.mic_dropdown.pack(side='left', padx=(0,20))

        # Buttons
        btn_cfg = {"font":("Arial",11,"bold"), "bd":0, "width":14, "height":1}
        self.record_button = tk.Button(ctrl, text="START RECORDING",
                                       command=self.toggle_recording,
                                       bg='white', fg='black', **btn_cfg)
        self.record_button.pack(side='left', padx=5)
        self.radar_button = tk.Button(ctrl, text="ACTIVATE RADAR",
                                      command=self.toggle_radar,
                                      bg='white', fg='black', **btn_cfg)
        self.radar_button.pack(side='left', padx=5)
        self.upload_button = tk.Button(ctrl, text="UPLOAD FILE",
                                       command=self.upload_audio_file,
                                       bg='white', fg='black', **btn_cfg)
        self.upload_button.pack(side='left', padx=5)
        self.clear_button = tk.Button(ctrl, text="CLEAR RESULTS",
                                      command=self.clear_results,
                                      bg='red', fg='white', **btn_cfg)
        self.clear_button.pack(side='left', padx=5)

        # Threshold slider
        thr = tk.Frame(self.root, bg='#000000')
        thr.pack(fill='x', padx=20, pady=(0,10))
        tk.Label(thr, text="Threshold:", font=("Arial",12),
                 bg='#000000', fg='white').pack(side='left', padx=(10,5))
        self.threshold_var = tk.DoubleVar(value=0.8)
        self.threshold_scale = tk.Scale(thr, from_=0.1, to=0.9,
                                        resolution=0.05, orient='horizontal',
                                        variable=self.threshold_var,
                                        command=self.update_threshold,
                                        bg='#000000', fg='white', highlightthickness=0)
        self.threshold_scale.pack(side='left')
        self.threshold_label = tk.Label(thr, text="0.80",
                                        font=("Arial",12),
                                        bg='#000000', fg='white')
        self.threshold_label.pack(side='left', padx=(5,0))

        # Status bar
        stat = tk.Frame(self.root, bg='#111111')
        stat.pack(fill='x', padx=20, pady=(0,10))
        self.status_label = tk.Label(stat, text="SYSTEM READY",
                                     font=("Arial",11),
                                     bg='#111111', fg='white')
        self.status_label.pack(side='left', padx=10)
        self.progress = ttk.Progressbar(stat, mode='indeterminate', length=200)
        self.progress.pack(side='right', padx=10)

        # Main area
        main = tk.Frame(self.root, bg='#000000')
        main.pack(fill='both', expand=True, padx=20, pady=(0,20))

        # Tabs
        tabs = ttk.Notebook(main)
        tabs.pack(fill='both', expand=True, side='left')

        # Timeline tab
        t_tab = tk.Frame(tabs, bg='#000000')
        tabs.add(t_tab, text="Detection Timeline")
        self.setup_timeline_tab(t_tab)

        # Radar tab
        r_tab = tk.Frame(tabs, bg='#000000')
        tabs.add(r_tab, text="Radar View")
        self.setup_radar_tab(r_tab)

        # Results panel
        res = tk.Frame(main, bg='#111111', width=300)
        res.pack(side='right', fill='y')
        res.pack_propagate(False)
        tk.Label(res, text="Results", font=("Arial",14,"bold"),
                 bg='#111111', fg='white').pack(pady=10)
        box = tk.Frame(res, bg='#111111')
        box.pack(fill='both', expand=True, padx=10, pady=10)
        self.results_listbox = tk.Listbox(box, bg='white', fg='black', font=("Courier",10))
        self.results_listbox.pack(fill='both', expand=True, side='left')
        sb = tk.Scrollbar(box, command=self.results_listbox.yview)
        sb.pack(fill='y', side='right')
        self.results_listbox.config(yscrollcommand=sb.set)
        self.summary_label = tk.Label(res, text="Total: 0",
                                      font=("Arial",12,"bold"),
                                      bg='#111111', fg='white')
        self.summary_label.pack(pady=10)

    def setup_timeline_tab(self, frame):
        tk.Label(frame, text="Detection Timeline", font=("Arial",14,"bold"),
                 bg='#000000', fg='white').pack(pady=10)
        self.fig, self.ax = plt.subplots(figsize=(8,5), facecolor='#1a1a1a')
        self.ax.set_facecolor('#000000')
        self.ax.set_xlabel('Time (s)', color='white')
        self.ax.set_ylabel('Confidence', color='white')
        self.ax.tick_params(colors='white')
        self.ax.grid(True, color='gray', linestyle='--', alpha=0.5)
        self.canvas = FigureCanvasTkAgg(self.fig, frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=10)
        self.canvas.draw()

    def setup_radar_tab(self, frame):
        tk.Label(frame, text="Radar View", font=("Arial",14,"bold"),
                 bg='#000000', fg='white').pack(pady=10)
        rf = tk.Frame(frame, bg='#000000')
        rf.pack(fill='both', expand=True, padx=10, pady=10)

        self.radar_fig = Figure(figsize=(6,6), facecolor='#000000')
        self.radar_ax = self.radar_fig.add_subplot(111)
        self.radar_ax.set_facecolor('#000000')
        self.radar_ax.set_aspect('equal')
        self.radar_ax.axis('off')

        for r in np.linspace(0.2,1,5):
            self.radar_ax.add_patch(plt.Circle((0,0), r, fill=False, color='white', lw=1, alpha=0.6))
        lines = np.linspace(-1,1,9)
        for v in lines:
            self.radar_ax.axhline(v, color='white', lw=0.5, alpha=0.3)
            self.radar_ax.axvline(v, color='white', lw=0.5, alpha=0.3)

        self.sweep_line, = self.radar_ax.plot([],[], color='white', lw=3)
        self.pointer_dot, = self.radar_ax.plot([],[], 'ro', markersize=10)

        self.radar_canvas = FigureCanvasTkAgg(self.radar_fig, rf)
        self.radar_canvas.get_tk_widget().pack(fill='both', expand=True)
        self.radar_canvas.draw()

        self.current_sweep = 0
        self.pointer_angle = 0
        self.animate_sweep()

    def animate_sweep(self):
        # Sweep line
        rad = np.deg2rad(90 - self.current_sweep)
        self.sweep_line.set_data([0, np.cos(rad)], [0, np.sin(rad)])
        # Pointer (moves only when recording)
        if self.is_recording:
            self.pointer_angle = (self.pointer_angle + 2) % 360
        pr = np.deg2rad(90 - self.pointer_angle)
        self.pointer_dot.set_data([np.cos(pr)*0.9], [np.sin(pr)*0.9])

        self.radar_canvas.draw_idle()
        self.current_sweep = (self.current_sweep + 3) % 360
        self.root.after(30, self.animate_sweep)

    # All other methods (audio, processing, model, toggles) remain unchanged...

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
            self.status_label.config(text="Model loaded")
            return
        pmp = os.path.join(base,'saved_model.pkl')
        psp = os.path.join(base,'saved_scaler.pkl')
        if os.path.exists(pmp) and os.path.exists(psp):
            with open(pmp,'rb') as f: self.model = pickle.load(f)
            with open(psp,'rb') as f: self.scaler = pickle.load(f)
            self.status_label.config(text="Model loaded")
            return
        self.status_label.config(text="Demo mode")

    def update_threshold(self, val):
        self.detection_threshold = float(val)
        self.threshold_label.config(text=f"{self.detection_threshold:.2f}")

    def toggle_recording(self):
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self):
        self.is_recording = True
        self.record_button.config(text="STOP RECORDING", bg='red')
        self.status_label.config(text="Recording...")
        self.progress.start()

        dev = int(self.mic_dropdown.get().split(':')[0])
        chunk = int(self.sample_rate * self.chunk_duration)
        def cb(indata, frames, t, st):
            if st: print(st)
            self.audio_queue.put(indata.copy())
        self.stream = sd.InputStream(device=dev, channels=1, samplerate=self.sample_rate,
                                     blocksize=chunk, callback=cb)
        self.stream.start()
        threading.Thread(target=self.process_audio_queue, daemon=True).start()

    def stop_recording(self):
        self.is_recording = False
        if hasattr(self, 'stream'):
            self.stream.stop(); self.stream.close()
        self.record_button.config(text="START RECORDING", bg='white')
        self.status_label.config(text="Stopped")
        self.progress.stop()

    def toggle_radar(self):
        if not self.is_radar_active:
            self.is_radar_active = True
            self.radar_button.config(text="DEACTIVATE RADAR", bg='red')
            self.status_label.config(text="Radar Active")
        else:
            self.is_radar_active = False
            self.radar_button.config(text="ACTIVATE RADAR", bg='white')
            self.status_label.config(text="Radar Stopped")

    def upload_audio_file(self):
        path = filedialog.askopenfilename(title="Select Audio", filetypes=[("Audio","*.wav *.mp3")])
        if not path: return
        self.clear_results()
        self.status_label.config(text="Analyzing file...")
        self.progress.start()
        threading.Thread(target=lambda: self.analyze_file(path), daemon=True).start()

    def analyze_file(self, path):
        audio, sr = librosa.load(path, sr=None)
        chunk_len = int(sr*self.chunk_duration)
        for i in range(0,len(audio),chunk_len):
            chunk = audio[i:i+chunk_len]
            if len(chunk)<chunk_len: chunk=np.pad(chunk,(0,chunk_len-len(chunk)))
            self.process_audio_chunk(chunk, i/sr)
        self.root.after(0, lambda: [self.update_results_display(),
                                   self.status_label.config(text="File analysis done"),
                                   self.progress.stop()])

    def clear_results(self):
        self.detection_results.clear()
        self.results_listbox.delete(0,tk.END)
        self.summary_label.config(text="Total: 0")
        self.ax.clear()

    def on_closing(self):
        if self.is_recording: self.stop_recording()
        self.root.destroy()

    # [Include all your existing processing methods here unchanged]

def main():
    root = tk.Tk()
    app = GunshotDetectorGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()
