import os
try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, scrolledtext
except ImportError:  # allows pure validation helpers to be imported/tested without tkinter
    tk = None
    ttk = None
    filedialog = None
    messagebox = None
    scrolledtext = None
import subprocess
import sys
import threading
import queue
from typing import Optional
from pathlib import Path
from datetime import datetime
# Get the directory containing the current script (GUI directory)
current_dir = os.path.dirname(os.path.abspath(__file__))

# Get the parent directory of the current directory (Predict directory)
predict_dir = os.path.dirname(current_dir)

# Add the 'Predict' directory to sys.path at the beginning
if predict_dir not in sys.path:
    sys.path.insert(0, predict_dir)

# -----------------------
# Default paths (relative to the repository, never machine-specific)
# -----------------------
repo_root = os.path.dirname(predict_dir)
cwd = os.getcwd()
default_model_path = os.path.join(repo_root, "models", "base_MobileNetV2.keras")
default_recordings = os.path.join(cwd, "recordings")
default_saving_folder = os.path.join(cwd, "processed", f"processed_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

MODEL_FILETYPES = [
    ("Model files", "*.keras *.h5 *.pt *.pth"),
    ("Keras Model", "*.keras *.h5"),
    ("PyTorch Checkpoint", "*.pt *.pth"),
    ("All files", "*.*"),
]
SPECTROGRAM_DEFAULTS = {
    "paper": (2.0, 22.0),
    "legacy": (3.0, 20.0),
}
_FrameBase = ttk.Frame if ttk is not None else object


def parse_and_validate_inputs(
    *,
    model_path: str,
    recordings: str,
    saving_folder: str,
    start_time_str: str = "0",
    end_time_str: str = "",
    batch_size_str: str = "64",
    max_workers_str: str = "8",
    clf_str: str = "2",
    chf_str: str = "22",
    threshold_str: str = "0.5",
    spectrogram: str = "paper",
    save: bool = False,
    save_p: bool = True,
    extract: bool = False,
    max_gap_str: str = "6",
    min_duration_str: str = "2",
    max_duration_str: str = "20",
    image_norm: bool = False,
    use_specific_files: bool = False,
    specific_files_path: str = "",
) -> dict:
    """Validate GUI field strings and return normalized configuration parameters."""
    model_path = model_path.strip()
    recordings = recordings.strip()
    saving_folder = saving_folder.strip()
    specific_files_path = specific_files_path.strip() if use_specific_files else ""

    if not model_path or not os.path.isfile(model_path):
        raise ValueError("Model path does not exist or is not a file.")
    if not recordings or not os.path.isdir(recordings):
        raise ValueError("Recordings folder does not exist or is not a directory.")
    if not saving_folder:
        raise ValueError("Output folder must not be empty.")
    if use_specific_files and (not specific_files_path or not os.path.isfile(specific_files_path)):
        raise ValueError("Specific files list file does not exist.")
    if spectrogram not in SPECTROGRAM_DEFAULTS:
        raise ValueError(f"Unknown spectrogram preset {spectrogram!r}.")

    start_time = float(start_time_str.strip() or "0")
    end_clean = end_time_str.strip()
    end_time = float(end_clean) if end_clean else None
    if start_time < 0:
        raise ValueError("Start time must be non-negative.")
    if end_time is not None and end_time <= start_time:
        raise ValueError("End time must be greater than start time.")

    batch_size = int(batch_size_str.strip())
    max_workers = int(max_workers_str.strip())
    clf = float(clf_str.strip())
    chf = float(chf_str.strip())
    threshold = float(threshold_str.strip())
    max_gap = float(max_gap_str.strip() or "6")
    min_duration = float(min_duration_str.strip() or "2")
    max_duration = float(max_duration_str.strip() or "20")

    if batch_size <= 0:
        raise ValueError("Batch size must be a positive integer.")
    if max_workers <= 0:
        raise ValueError("Max workers must be a positive integer.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Detection threshold must be between 0.0 and 1.0.")
    if clf < 0:
        raise ValueError("Cut Low Frequency must be non-negative.")
    if chf <= 0:
        raise ValueError("Cut High Frequency must be positive.")
    if clf >= chf:
        raise ValueError("Cut Low Frequency must be less than Cut High Frequency.")
    if max_gap < 0:
        raise ValueError("Max gap must be non-negative.")
    if min_duration < 0:
        raise ValueError("Min duration must be non-negative.")
    if max_duration < min_duration:
        raise ValueError("Max duration must not be lower than min duration.")

    return {
        "model_path": model_path,
        "recordings": recordings,
        "saving_folder": saving_folder,
        "start_time": start_time,
        "end_time": end_time,
        "batch_size": batch_size,
        "save": bool(save),
        "save_p": bool(save_p),
        "extract": bool(extract),
        "max_gap": max_gap,
        "min_duration": min_duration,
        "max_duration": max_duration,
        "max_workers": max_workers,
        "specific_files_path": specific_files_path,
        "spectrogram": spectrogram,
        "CLF": clf,
        "CHF": chf,
        "image_norm": bool(image_norm),
        "threshold": threshold,
    }


class QueueWriter:
    """File-like writer that splits complete lines into a thread-safe queue."""

    def __init__(self, queue_obj):
        self.queue = queue_obj
        self.buffer = ""

    def write(self, msg):
        self.buffer += msg.replace("\r", "\n")
        if "\n" in self.buffer:
            lines = self.buffer.split("\n")
            for line in lines[:-1]:
                if line.strip():
                    self.queue.put(line.strip())
            self.buffer = lines[-1]

    def flush(self):
        if self.buffer.strip():
            self.queue.put(self.buffer.strip())
            self.buffer = ""


class ModernUI:
    """Helper class for modern UI components and styling"""

    # Color scheme
    PRIMARY_COLOR = "#1e88e5"
    SECONDARY_COLOR = "#26a69a"
    BG_COLOR = "#f5f5f7"
    DARK_BG = "#2c3e50"
    CARD_BG = "#ffffff"
    ERROR_COLOR = "#e53935"
    SUCCESS_COLOR = "#43a047"
    WARN_COLOR = "#ff9800"

    @staticmethod
    def setup_styles():
        """Setup ttk styles for modern look and feel"""
        style = ttk.Style()

        # Use clam as base theme if available
        if "clam" in style.theme_names():
            style.theme_use("clam")

        # Configure main styling elements
        style.configure("TFrame", background=ModernUI.BG_COLOR)
        style.configure("Card.TFrame", background=ModernUI.CARD_BG, relief="flat")

        style.configure("TLabel", background=ModernUI.BG_COLOR, font=("Segoe UI", 9))
        style.configure("Header.TLabel", font=("Segoe UI", 12, "bold"), foreground=ModernUI.PRIMARY_COLOR)
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"), foreground=ModernUI.PRIMARY_COLOR)
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10), foreground="#757575")

        # Button styles
        style.configure("TButton", font=("Segoe UI", 9), background=ModernUI.PRIMARY_COLOR)
        style.map("TButton",
                  background=[("active", ModernUI.PRIMARY_COLOR), ("pressed", "#1565c0")],
                  foreground=[("active", "white"), ("pressed", "white")])

        style.configure("Primary.TButton", background=ModernUI.PRIMARY_COLOR, foreground="white")
        style.map("Primary.TButton",
                  background=[("active", "#1976d2"), ("pressed", "#1565c0")],
                  foreground=[("active", "white"), ("pressed", "white")])

        style.configure("Secondary.TButton", background=ModernUI.SECONDARY_COLOR, foreground="white")
        style.map("Secondary.TButton",
                  background=[("active", "#00897b"), ("pressed", "#00796b")],
                  foreground=[("active", "white"), ("pressed", "white")])

        style.configure("Success.TButton", background=ModernUI.SUCCESS_COLOR, foreground="white")
        style.map("Success.TButton",
                  background=[("active", "#388e3c"), ("pressed", "#2e7d32")],
                  foreground=[("active", "white"), ("pressed", "white")])

        style.configure("Warning.TButton", background=ModernUI.WARN_COLOR, foreground="white")
        style.map("Warning.TButton",
                  background=[("active", "#f57c00"), ("pressed", "#ef6c00")],
                  foreground=[("active", "white"), ("pressed", "white")])

        style.configure("Error.TButton", background=ModernUI.ERROR_COLOR, foreground="white")
        style.map("Error.TButton",
                  background=[("active", "#d32f2f"), ("pressed", "#c62828")],
                  foreground=[("active", "white"), ("pressed", "white")])

        style.configure("Link.TButton", background=ModernUI.BG_COLOR, foreground=ModernUI.PRIMARY_COLOR, font=("Segoe UI", 9, "underline"))
        style.map("Link.TButton",
                  background=[("active", ModernUI.BG_COLOR), ("pressed", ModernUI.BG_COLOR)],
                  foreground=[("active", "#1976d2"), ("pressed", "#1565c0")])

        # Checkbutton styling
        style.configure("TCheckbutton", background=ModernUI.BG_COLOR)
        style.map("TCheckbutton", background=[("active", ModernUI.BG_COLOR)])

        # Entry styling
        style.configure("TEntry", foreground="black", fieldbackground="white")

        # Labelframe styling
        style.configure("TLabelframe", background=ModernUI.CARD_BG)
        style.configure("TLabelframe.Label", background=ModernUI.BG_COLOR, font=("Segoe UI", 9, "bold"))

        # Notebook styling
        style.configure("TNotebook", background=ModernUI.BG_COLOR, tabmargins=[2, 5, 2, 0])
        style.configure("TNotebook.Tab", background="#e0e0e0", font=("Segoe UI", 9),
                       padding=[10, 4], borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", ModernUI.CARD_BG), ("active", "#f0f0f0")],
                  foreground=[("selected", ModernUI.PRIMARY_COLOR), ("active", "#424242")])

        # Progressbar styling
        style.configure("TProgressbar", thickness=8, background=ModernUI.PRIMARY_COLOR)

        # Scrollbar styling
        style.configure("TScrollbar", gripcount=0, background=ModernUI.BG_COLOR, troughcolor="#f0f0f0",
                       borderwidth=0, arrowsize=14)
        style.map("TScrollbar",
                  background=[("pressed", "#c1c1c1"), ("active", "#d6d6d6")])

class AnimatedProgress(_FrameBase):
    """Custom progress widget with percentage display and animation"""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)

        self.columnconfigure(0, weight=1)

        self.progress_var = tk.DoubleVar(value=0)
        self.progress_label = ttk.Label(self, text="0%", background=ModernUI.CARD_BG,
                                      font=("Segoe UI", 8))
        self.progress_label.grid(row=0, column=0, sticky="e", padx=(0, 5))

        self.progressbar = ttk.Progressbar(self, variable=self.progress_var,
                                         mode="determinate", length=400)
        self.progressbar.grid(row=1, column=0, sticky="ew", pady=(2, 5))

        self.status_label = ttk.Label(self, text="Ready",
                                     font=("Segoe UI", 8), foreground="#757575",
                                     background=ModernUI.CARD_BG)
        self.status_label.grid(row=2, column=0, sticky="w")

    def start_indeterminate(self, status_text="Processing..."):
        """Start indeterminate mode with a custom status text"""
        self.progressbar.config(mode="indeterminate")
        self.progressbar.start(10)
        self.progress_label.config(text="")
        self.status_label.config(text=status_text)

    def set_progress(self, value, status_text=None):
        """Set a specific progress value and optional status text"""
        self.progressbar.config(mode="determinate")
        self.progress_var.set(value)
        self.progress_label.config(text=f"{int(value)}%")

        if status_text:
            self.status_label.config(text=status_text)

    def set_status(self, status_text):
        """Update status text without resetting progress percentage."""
        self.status_label.config(text=status_text)

    def stop(self, status_text="Complete", reset=True):
        """Stop the progress animation"""
        self.progressbar.stop()
        if reset:
            self.progress_var.set(0)
            self.progress_label.config(text="0%")
        self.status_label.config(text=status_text)

class TooltipManager:
    """Helper class to manage tooltips for widgets"""

    def __init__(self, delay=500, wrap_length=250):
        self.delay = delay
        self.wrap_length = wrap_length
        self.tip_window = None
        self.id = None
        self.widget = None

    def show_tip(self, widget, text):
        """Display the tooltip"""
        if self.tip_window or not text:
            return

        x, y = 0, widget.winfo_height()
        try:
            bx, by, _, _ = widget.bbox("insert")
            x, y = bx, by
        except (tk.TclError, AttributeError):
            pass
        x += widget.winfo_rootx() + 25
        y += widget.winfo_rooty() + 25

        self.tip_window = tw = tk.Toplevel(widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")

        label = tk.Label(tw, text=text, background="#ffffdd",
                       foreground="black", relief="solid", borderwidth=1,
                       wraplength=self.wrap_length, font=("Segoe UI", 8),
                       justify="left", padx=5, pady=3)
        label.pack()

    def hide_tip(self):
        """Hide the tooltip"""
        if self.tip_window:
            self.tip_window.destroy()
        self.tip_window = None

    def add_tooltip(self, widget, text):
        """Add a tooltip to a widget"""
        self.widget = widget

        def enter(event):
            self.id = widget.after(self.delay, lambda: self.show_tip(widget, text))

        def leave(event):
            if self.id:
                widget.after_cancel(self.id)
                self.id = None
            self.hide_tip()

        widget.bind('<Enter>', enter)
        widget.bind('<Leave>', leave)

class ProcessingGUI:
    def __init__(self, root):
        if tk is None:
            raise RuntimeError("tkinter is required to launch the inference GUI.")
        self.root = root
        self.root.title("Whistle Extractor")
        self.root.geometry("840x760")
        self.root.minsize(720, 600)

        # Apply modern styling
        ModernUI.setup_styles()

        # Set app icon if available
        try:
            icon_path = os.path.join(cwd, "assets", "whistle_icon.ico")
            if os.path.exists(icon_path):
                self.root.iconbitmap(icon_path)
        except:
            pass

        # Configure root appearance
        self.root.configure(bg=ModernUI.BG_COLOR)

        # Queue for thread-safe communication
        self.output_queue = queue.Queue()

        # Tooltip manager
        self.tooltip_manager = TooltipManager()

        # Advanced settings state
        self.show_advanced = tk.BooleanVar(value=False)

        # Initialize UI components
        self.setup_ui()

        # Start queue checker
        self.check_output_queue()

        # Setup keyboard shortcuts
        self.setup_keyboard_shortcuts()

        # Log starting time
        self.log_message(f"Application started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.log_message(f"Working directory: {cwd}")
        self.log_message("Ready to process audio files.")

    def setup_keyboard_shortcuts(self):
        """Setup keyboard shortcuts for common actions"""
        self.root.bind("<F5>", lambda e: self.run_process())
        self.root.bind("<Control-r>", lambda e: self.run_process())
        self.root.bind("<Control-i>", lambda e: self.install_dependencies())

    def setup_ui(self):
        # Create main container with padding
        self.main_container = ttk.Frame(self.root, style="TFrame")
        self.main_container.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Create header
        self.create_header()

        # Create notebook for tabbed interface
        self.notebook = ttk.Notebook(self.main_container)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=10)

        # Create main settings tab
        self.settings_frame = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(self.settings_frame, text="Settings")

        # Create tabs for other functionality
        self.log_frame = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(self.log_frame, text="Processing Log")

        self.help_frame = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(self.help_frame, text="Help")

        # Fill the tabs with content
        self.create_settings_tab()
        self.create_log_tab()
        self.create_help_tab()

        # Create footer with action buttons and progress bar
        self.create_footer()

    def create_header(self):
        """Create the app header with title and description"""
        header_frame = ttk.Frame(self.main_container, style="TFrame")
        header_frame.pack(fill=tk.X, pady=(0, 15))

        # App title
        title_label = ttk.Label(header_frame, text="Whistle Extractor", style="Title.TLabel")
        title_label.pack(anchor="w")

        # App description
        description = "Extract and analyze whistle sounds from audio recordings using machine learning"
        subtitle_label = ttk.Label(header_frame, text=description, style="Subtitle.TLabel")
        subtitle_label.pack(anchor="w", pady=(0, 5))

        # Horizontal separator
        separator = ttk.Separator(header_frame, orient="horizontal")
        separator.pack(fill=tk.X, pady=5)

    def create_settings_tab(self):
        """Create the main settings tab with all configuration options"""
        # Create scrollable canvas for settings
        canvas_frame = ttk.Frame(self.settings_frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(canvas_frame, bg=ModernUI.BG_COLOR,
                         highlightthickness=0)
        scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical",
                                command=canvas.yview)

        self.scrollable_frame = ttk.Frame(canvas, style="TFrame")
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Fill the scrollable frame with settings
        self.create_file_paths_section()
        self.create_time_settings_section()
        self.create_output_settings_section()
        self.create_advanced_settings_section()

    def create_file_paths_section(self):
        """Create the file paths section in the settings tab"""
        paths_frame = ttk.LabelFrame(self.scrollable_frame, text="File Paths",
                                   padding=10, style="TLabelframe")
        paths_frame.pack(fill=tk.X, padx=10, pady=10)

        # Model path
        self.model_entry = self.add_file_input(
            paths_frame,
            "Model Path:",
            default_model_path,
            lambda: self.browse_file(self.model_entry, "Select Model File", MODEL_FILETYPES),
            "Path to the trained model file (.keras, .h5, .pt, or .pth)"
        )

        # Recordings folder
        self.recordings_entry = self.add_file_input(
            paths_frame,
            "Recordings Folder:",
            default_recordings,
            lambda: self.browse_folder(self.recordings_entry, "Select Recordings Folder"),
            "Folder containing the audio recordings to process"
        )

        # Output folder
        self.saving_folder_entry = self.add_file_input(
            paths_frame,
            "Output Folder:",
            default_saving_folder,
            lambda: self.browse_folder(self.saving_folder_entry, "Select Output Folder"),
            "Folder where processed files will be saved"
        )

    def create_time_settings_section(self):
        """Create the time settings section"""
        time_frame = ttk.LabelFrame(self.scrollable_frame, text="Time Settings",
                                  padding=10, style="TLabelframe")
        time_frame.pack(fill=tk.X, padx=10, pady=10)

        # Configure grid
        time_frame.columnconfigure(1, weight=1)

        # Start time
        ttk.Label(time_frame, text="Start Time (seconds):").grid(
            row=0, column=0, sticky="w", pady=5, padx=5
        )

        self.start_time_entry = ttk.Entry(time_frame)
        self.start_time_entry.insert(0, "0")
        self.start_time_entry.grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        self.tooltip_manager.add_tooltip(
            self.start_time_entry,
            "Starting point in seconds for processing the audio file"
        )

        # End time
        ttk.Label(time_frame, text="End Time (seconds):").grid(
            row=1, column=0, sticky="w", pady=5, padx=5
        )

        self.end_time_entry = ttk.Entry(time_frame)
        self.end_time_entry.grid(row=1, column=1, sticky="ew", padx=5, pady=5)

        # Help text for end time
        help_label = ttk.Label(time_frame, text="Leave empty to process entire file",
                             foreground="#757575")
        help_label.grid(row=2, column=0, columnspan=2, sticky="w", padx=5)

    def create_output_settings_section(self):
        """Create the output settings section"""
        output_frame = ttk.LabelFrame(self.scrollable_frame, text="Output Settings",
                                    padding=10, style="TLabelframe")
        output_frame.pack(fill=tk.X, padx=10, pady=10)

        # Checkboxes for output options
        self.save_var = tk.BooleanVar(value=False)
        self.save_p_var = tk.BooleanVar(value=True)
        self.extract_var = tk.BooleanVar(value=False)

        self.save_all_checkbutton = ttk.Checkbutton(  # Store the widget as instance variable
            output_frame,
            text="Save all spectrograms images",
            variable=self.save_var
        )
        self.save_all_checkbutton.pack(anchor="w", pady=5)
        self.tooltip_manager.add_tooltip(
            self.save_all_checkbutton, # Use the widget here for tooltip as well
            "Save spectrograms for all processed segments, including negative results"
        )

        self.save_positives_checkbutton = ttk.Checkbutton( # Store the widget as instance variable
            output_frame,
            text="Save positive detections only",
            variable=self.save_p_var
        )
        self.save_positives_checkbutton.pack(anchor="w", pady=5)
        self.tooltip_manager.add_tooltip(
            self.save_positives_checkbutton, # Use the widget here for tooltip as well
            "Save spectrograms only for segments with positive whistle detections"
        )

        self.extract_checkbutton = ttk.Checkbutton(
            output_frame,
            text="Extract detected whistle sequences (.wav clips)",
            variable=self.extract_var
        )
        self.extract_checkbutton.pack(anchor="w", pady=5)
        self.tooltip_manager.add_tooltip(
            self.extract_checkbutton,
            "After detection, group positive windows into sequences and save audio clips"
        )

    def create_advanced_settings_section(self):
        """Create the advanced settings section with collapsible content"""
        # Advanced settings toggle button
        adv_button_frame = ttk.Frame(self.scrollable_frame, style="TFrame")
        adv_button_frame.pack(fill=tk.X, padx=10, pady=(15, 5))

        self.adv_button = ttk.Button(
            adv_button_frame,
            text="▼ Advanced Settings",
            command=self.toggle_advanced_settings,
            style="Link.TButton"
        )
        self.adv_button.pack(anchor="w")

        # Create advanced settings container
        self.advanced_container = ttk.Frame(self.scrollable_frame, style="TFrame")
        self.advanced_container.pack(fill=tk.X, padx=10, pady=5)

        # Initially hide advanced settings
        self.advanced_container.pack_forget()

        # Performance settings
        perf_frame = ttk.LabelFrame(self.advanced_container, text="Performance Settings",
                                  padding=10, style="TLabelframe")
        perf_frame.pack(fill=tk.X, pady=5)

        perf_frame.columnconfigure(1, weight=1)

        # Batch size
        ttk.Label(perf_frame, text="Batch Size:").grid(
            row=0, column=0, sticky="w", pady=5, padx=5
        )

        self.batch_size_entry = ttk.Entry(perf_frame)
        self.batch_size_entry.insert(0, "64")
        self.batch_size_entry.grid(row=0, column=1, sticky="ew", padx=5, pady=5)
        self.tooltip_manager.add_tooltip(
            self.batch_size_entry,
            "Number of samples processed together. Higher values use more memory but process faster"
        )

        # Max workers
        ttk.Label(perf_frame, text="Max Workers:").grid(
            row=1, column=0, sticky="w", pady=5, padx=5
        )

        self.max_workers_entry = ttk.Entry(perf_frame)
        self.max_workers_entry.insert(0, "8")
        self.max_workers_entry.grid(row=1, column=1, sticky="ew", padx=5, pady=5)
        self.tooltip_manager.add_tooltip(
            self.max_workers_entry,
            "Maximum number of parallel processing threads. Higher values use more CPU"
        )

        # Frequency & spectrogram settings
        freq_frame = ttk.LabelFrame(self.advanced_container, text="Spectrogram & Frequency Settings",
                                  padding=10, style="TLabelframe")
        freq_frame.pack(fill=tk.X, pady=5)

        freq_frame.columnconfigure(1, weight=1)

        # Spectrogram preset
        ttk.Label(freq_frame, text="Spectrogram Preset:").grid(
            row=0, column=0, sticky="w", pady=5, padx=5
        )

        self.spectrogram_var = tk.StringVar(value="paper")
        self.spectrogram_combo = ttk.Combobox(
            freq_frame,
            textvariable=self.spectrogram_var,
            values=("paper", "legacy"),
            state="readonly",
        )
        self.spectrogram_combo.grid(row=0, column=1, sticky="ew", padx=5, pady=5)
        self.spectrogram_combo.bind("<<ComboboxSelected>>", self.on_spectrogram_change)
        self.tooltip_manager.add_tooltip(
            self.spectrogram_combo,
            "paper: 0.4 s non-overlapping windows, 2-22 kHz. legacy: 0.8 s windows every 0.4 s, 3-20 kHz"
        )

        # Cut low frequency
        ttk.Label(freq_frame, text="Cut Low Frequency (kHz):").grid(
            row=1, column=0, sticky="w", pady=5, padx=5
        )

        self.clf_entry = ttk.Entry(freq_frame)
        self.clf_entry.insert(0, "2")  # 2-22 kHz: band of the OpenWhistle paper
        self.clf_entry.grid(row=1, column=1, sticky="ew", padx=5, pady=5)
        self.tooltip_manager.add_tooltip(
            self.clf_entry,
            "Lower frequency cutoff in kHz. Frequencies below this will be filtered out"
        )

        # Cut high frequency
        ttk.Label(freq_frame, text="Cut High Frequency (kHz):").grid(
            row=2, column=0, sticky="w", pady=5, padx=5
        )

        self.chf_entry = ttk.Entry(freq_frame)
        self.chf_entry.insert(0, "22")
        self.chf_entry.grid(row=2, column=1, sticky="ew", padx=5, pady=5)
        self.tooltip_manager.add_tooltip(
            self.chf_entry,
            "Upper frequency cutoff in kHz. Frequencies above this will be filtered out"
        )

        # Extraction sequence settings
        seq_frame = ttk.LabelFrame(self.advanced_container, text="Extraction Sequence Rules",
                                 padding=10, style="TLabelframe")
        seq_frame.pack(fill=tk.X, pady=5)
        seq_frame.columnconfigure(1, weight=1)

        ttk.Label(seq_frame, text="Max Gap (seconds):").grid(row=0, column=0, sticky="w", pady=5, padx=5)
        self.max_gap_entry = ttk.Entry(seq_frame)
        self.max_gap_entry.insert(0, "6")
        self.max_gap_entry.grid(row=0, column=1, sticky="ew", padx=5, pady=5)
        self.tooltip_manager.add_tooltip(
            self.max_gap_entry,
            "Detections separated by less than this gap are grouped into one clip"
        )

        ttk.Label(seq_frame, text="Min Duration (seconds):").grid(row=1, column=0, sticky="w", pady=5, padx=5)
        self.min_duration_entry = ttk.Entry(seq_frame)
        self.min_duration_entry.insert(0, "2")
        self.min_duration_entry.grid(row=1, column=1, sticky="ew", padx=5, pady=5)
        self.tooltip_manager.add_tooltip(
            self.min_duration_entry,
            "Sequences shorter than this duration are dropped when extracting clips"
        )

        ttk.Label(seq_frame, text="Max Duration (seconds):").grid(row=2, column=0, sticky="w", pady=5, padx=5)
        self.max_duration_entry = ttk.Entry(seq_frame)
        self.max_duration_entry.insert(0, "20")
        self.max_duration_entry.grid(row=2, column=1, sticky="ew", padx=5, pady=5)
        self.tooltip_manager.add_tooltip(
            self.max_duration_entry,
            "Longer detection runs are split into clips of at most this duration"
        )

        # Model settings
        model_frame = ttk.LabelFrame(self.advanced_container, text="Model Settings",
                                   padding=10, style="TLabelframe")
        model_frame.pack(fill=tk.X, pady=5)

        model_frame.columnconfigure(1, weight=1)

        # Detection threshold
        ttk.Label(model_frame, text="Detection Threshold:").grid(
            row=0, column=0, sticky="w", pady=5, padx=5
        )

        self.threshold_entry = ttk.Entry(model_frame)
        self.threshold_entry.insert(0, "0.5")
        self.threshold_entry.grid(row=0, column=1, sticky="ew", padx=5, pady=5)
        self.tooltip_manager.add_tooltip(
            self.threshold_entry,
            "Confidence threshold for whistle detection (0.0 to 1.0). Higher values are more selective"
        )

        # Image normalization
        norm_frame = ttk.Frame(model_frame, style="TFrame")
        norm_frame.grid(row=1, column=0, columnspan=2, sticky="w", pady=5)

        self.image_norm_var = tk.BooleanVar(value=False)
        self.image_norm_checkbutton = ttk.Checkbutton( # Store the widget as instance variable
            norm_frame,
            text="Image Normalization (/255)",
            variable=self.image_norm_var
        )
        self.image_norm_checkbutton.pack(side=tk.LEFT)
        ttk.Label(
            norm_frame,
            text="(Leave unchecked unless using a different model)",
            foreground="#757575"
        ).pack(side=tk.LEFT, padx=5)

        # Specific files section
        files_frame = ttk.LabelFrame(self.advanced_container, text="Specific Files",
                                   padding=10, style="TLabelframe")
        files_frame.pack(fill=tk.X, pady=5)

        self.specific_files_var = tk.BooleanVar(value=False)
        self.specific_files_checkbutton = ttk.Checkbutton( # Store the widget as instance variable
            files_frame,
            text="Process specific files only",
            variable=self.specific_files_var,
            command=self.toggle_specific_files
        )
        self.specific_files_checkbutton.pack(anchor="w", pady=5)
        self.tooltip_manager.add_tooltip(
            self.specific_files_checkbutton,
            "Enable to process only the files listed in the specified file list. If disabled, all audio files in the Recordings Folder will be processed."
        )

        # Container for specific files option
        self.specific_files_container = ttk.Frame(files_frame, style="TFrame")
        self.specific_files_container.pack(fill=tk.X, pady=5)

        # Hide container initially
        self.specific_files_container.pack_forget()

        # Add file list input
        self.specific_files_entry = self.add_file_input(
            self.specific_files_container,
            "File List:",
            "",
            lambda: self.browse_file(self.specific_files_entry, "Select File List",
                                   [("Text files", "*.txt"), ("All files", "*.*")]),
            "Path to a text file containing a list of audio filenames to process, one filename per line. Filenames should be relative to the Recordings Folder or absolute paths."
        )

    def create_log_tab(self):
        """Create the log tab with output console"""
        log_container = ttk.Frame(self.log_frame, style="Card.TFrame", padding=10)
        log_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Title and controls
        log_header = ttk.Frame(log_container, style="Card.TFrame")
        log_header.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(log_header, text="Processing Log", style="Header.TLabel",
                background=ModernUI.CARD_BG).pack(side=tk.LEFT)

        # Control buttons
        button_frame = ttk.Frame(log_header, style="Card.TFrame")
        button_frame.pack(side=tk.RIGHT)

        # Clear button
        self.clear_log_btn = ttk.Button(
            button_frame,
            text="Clear Log",
            command=self.clear_log,
            style="Secondary.TButton"
        )
        self.clear_log_btn.pack(side=tk.LEFT, padx=5)

        # Copy button
        self.copy_log_btn = ttk.Button(
            button_frame,
            text="Copy Log",
            command=self.copy_log_to_clipboard,
            style="Primary.TButton"
        )
        self.copy_log_btn.pack(side=tk.LEFT)

        # Log text area with custom styling
        self.log_text = scrolledtext.ScrolledText(
            log_container,
            height=20,
            wrap=tk.WORD,
            font=("Consolas", 9),
            background="#f8f8f8",
            foreground="#212121"
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

        # Make text read-only
        self.log_text.config(state=tk.DISABLED)

    def create_help_tab(self):
        """Create the help tab with instructions and about info"""
        # Container for help content
        help_container = ttk.Frame(self.help_frame, style="TFrame")
        help_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Create notebook for help subcategories
        help_notebook = ttk.Notebook(help_container)
        help_notebook.pack(fill=tk.BOTH, expand=True)

        # Instructions tab
        instructions_frame = ttk.Frame(help_notebook, style="TFrame", padding=10)
        help_notebook.add(instructions_frame, text="Instructions")

        instructions = """
        # How to Use the Whistle Extractor

        This application allows you to analyze audio recordings to detect and extract whistle sounds using a machine learning model.

        ## Basic Steps:

        1. **Setup**:
           - First, click the "Install Dependencies" button if this is your first time running the app.
           - Select a model file (.keras, .h5, .pt, or .pth) or use the default.
           - Choose the folder containing your audio recordings (.wav or .flac).
           - Select where you want to save the processed results.

        2. **Configure Options**:
           - Set the time range to process (leave End Time empty to process the entire file).
           - Choose whether to save spectrograms and/or extract detected whistle sequences as .wav clips.
           - Adjust advanced settings (spectrogram preset, frequency bounds, sequence rules) if needed.

        3. **Run**:
           - Click "Start Processing" to begin the analysis.
           - The progress will be shown in the status bar and log.
           - Results will be saved to the specified output folder.

        ## Keyboard Shortcuts:

        - **F5** or **Ctrl+R**: Start processing
        - **Ctrl+I**: Install dependencies

        ---
        **For detailed information about each setting, hover your mouse over the setting label or input field.**
        """
        instructions_label = ttk.Label(instructions_frame, text=instructions, justify=tk.LEFT)
        instructions_label.pack(fill=tk.BOTH, expand=True)

        # About tab
        about_frame = ttk.Frame(help_notebook, style="TFrame", padding=10)
        help_notebook.add(about_frame, text="About")

        about_text = """
        # About Whistle Extractor

        **Version**: 2.0

        **Description**: This application detects and extracts dolphin whistles from audio recordings using deep neural networks (Keras .keras/.h5 or PyTorch .pt/.pth).

        **Developed by**: Alexis Emanuelli

        **Repository**: https://github.com/AEmanuelli/DolphinWhistleExtractor

        **Disclaimer**: This software is provided as is, without warranty of any kind. Use it at your own risk.
        """
        about_label = ttk.Label(about_frame, text=about_text, justify=tk.LEFT)
        about_label.pack(fill=tk.BOTH, expand=True)


    def create_footer(self):
        """Create the footer with action buttons and progress bar"""
        footer_frame = ttk.Frame(self.main_container, style="TFrame")
        footer_frame.pack(fill=tk.X, pady=(10, 0))

        # Horizontal separator above footer
        separator = ttk.Separator(self.main_container, orient="horizontal")
        separator.pack(fill=tk.X, pady=(0, 10))

        # Button frame
        button_action_frame = ttk.Frame(footer_frame, style="TFrame")
        button_action_frame.pack(side=tk.LEFT, padx=10)

        # Install Dependencies Button
        self.install_btn = ttk.Button(
            button_action_frame,
            text="Install Dependencies",
            command=self.install_dependencies,
            style="Warning.TButton"
        )
        self.install_btn.pack(side=tk.LEFT, padx=5)
        self.tooltip_manager.add_tooltip(self.install_btn, "Install required Python libraries (run once)")

        # Start Processing Button
        self.run_btn = ttk.Button(
            button_action_frame,
            text="Start Processing",
            command=self.run_process,
            style="Primary.TButton"
        )
        self.run_btn.pack(side=tk.LEFT)
        self.tooltip_manager.add_tooltip(self.run_btn, "Start the whistle extraction process (F5 or Ctrl+R)")

        # Progress bar and status
        self.progress_frame = ttk.Frame(footer_frame, style="Card.TFrame", padding=5)
        self.progress_frame.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=10, pady=5)
        self.progress_bar = AnimatedProgress(self.progress_frame)
        self.progress_bar.pack(fill=tk.X, expand=True)

    def add_file_input(self, parent, label_text, default_path, browse_command, tooltip_text):
        """Reusable method to create a labeled entry with browse button for file/folder paths."""
        input_frame = ttk.Frame(parent, style="TFrame")
        input_frame.pack(fill=tk.X, pady=5)

        ttk.Label(input_frame, text=label_text).pack(side=tk.LEFT, padx=(0, 5))

        entry = ttk.Entry(input_frame)
        entry.insert(0, default_path)
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self.tooltip_manager.add_tooltip(entry, tooltip_text)

        browse_btn = ttk.Button(input_frame, text="Browse", command=browse_command)
        browse_btn.pack(side=tk.LEFT)

        return entry

    def browse_file(self, entry_widget, title, filetypes):
        """Open file dialog and set entry with selected file path."""
        filepath = filedialog.askopenfilename(title=title, filetypes=filetypes)
        if filepath:
            entry_widget.delete(0, tk.END)
            entry_widget.insert(0, filepath)

    def browse_folder(self, entry_widget, title):
        """Open folder dialog and set entry with selected folder path."""
        folder_path = filedialog.askdirectory(title=title)
        if folder_path:
            entry_widget.delete(0, tk.END)
            entry_widget.insert(0, folder_path)

    def toggle_advanced_settings(self):
        """Toggle visibility of advanced settings frame."""
        self.show_advanced.set(not self.show_advanced.get())
        if self.show_advanced.get():
            self.advanced_container.pack(fill=tk.X, padx=10, pady=5)
            self.adv_button.config(text="▲ Advanced Settings")
        else:
            self.advanced_container.pack_forget()
            self.adv_button.config(text="▼ Advanced Settings")

    def on_spectrogram_change(self, event=None):
        """Update default frequency cutoffs when the spectrogram preset changes."""
        preset = self.spectrogram_var.get()
        if preset in SPECTROGRAM_DEFAULTS:
            low, high = SPECTROGRAM_DEFAULTS[preset]
            self.clf_entry.delete(0, tk.END)
            self.clf_entry.insert(0, str(int(low) if low.is_integer() else low))
            self.chf_entry.delete(0, tk.END)
            self.chf_entry.insert(0, str(int(high) if high.is_integer() else high))

    def toggle_specific_files(self):
        """Toggle visibility of specific files container."""
        if self.specific_files_var.get():
            self.specific_files_container.pack(fill=tk.X, pady=5)
        else:
            self.specific_files_container.pack_forget()

    def toggle_controls(self, enabled):
        """Enable or disable interactive controls based on processing state (main thread only)."""
        state = tk.NORMAL if enabled else tk.DISABLED
        self.run_btn.config(state=state)
        self.install_btn.config(state=state)
        self.model_entry.config(state=state)
        self.recordings_entry.config(state=state)
        self.saving_folder_entry.config(state=state)
        self.start_time_entry.config(state=state)
        self.end_time_entry.config(state=state)
        self.save_all_checkbutton.config(state=state)
        self.save_positives_checkbutton.config(state=state)
        self.extract_checkbutton.config(state=state)
        self.image_norm_checkbutton.config(state=state)
        self.specific_files_checkbutton.config(state=state)
        self.batch_size_entry.config(state=state)
        self.max_workers_entry.config(state=state)
        self.spectrogram_combo.config(state="readonly" if enabled else tk.DISABLED)
        self.clf_entry.config(state=state)
        self.chf_entry.config(state=state)
        self.max_gap_entry.config(state=state)
        self.min_duration_entry.config(state=state)
        self.max_duration_entry.config(state=state)
        self.threshold_entry.config(state=state)
        self.clear_log_btn.config(state=state)
        self.copy_log_btn.config(state=state)
        self.adv_button.config(state=state)

    def validate_inputs(self) -> Optional[dict]:
        """Validate all inputs and return them as a dictionary if valid."""
        try:
            return parse_and_validate_inputs(
                model_path=self.model_entry.get(),
                recordings=self.recordings_entry.get(),
                saving_folder=self.saving_folder_entry.get(),
                start_time_str=self.start_time_entry.get(),
                end_time_str=self.end_time_entry.get(),
                batch_size_str=self.batch_size_entry.get(),
                max_workers_str=self.max_workers_entry.get(),
                clf_str=self.clf_entry.get(),
                chf_str=self.chf_entry.get(),
                threshold_str=self.threshold_entry.get(),
                spectrogram=self.spectrogram_var.get(),
                save=self.save_var.get(),
                save_p=self.save_p_var.get(),
                extract=self.extract_var.get(),
                max_gap_str=self.max_gap_entry.get(),
                min_duration_str=self.min_duration_entry.get(),
                max_duration_str=self.max_duration_entry.get(),
                image_norm=self.image_norm_var.get(),
                use_specific_files=self.specific_files_var.get(),
                specific_files_path=self.specific_files_entry.get(),
            )
        except ValueError as e:
            error_message = f"Invalid input values: {e}"
            self.log_message(f"ERROR: {error_message}")
            messagebox.showerror("Input Error", error_message)
            return None
        except Exception as e:
            error_message = f"Unexpected input error: {e}"
            self.log_message(f"ERROR: {error_message}")
            messagebox.showerror("Input Error", error_message)
            return None
    def run_process(self):
        """Run the main processing function with enhanced user feedback"""
        # Show that we're validating inputs
        self.progress_bar.start_indeterminate("Validating settings...")

        # Validate all inputs
        inputs = self.validate_inputs()
        if not inputs:
            self.progress_bar.stop("Ready")
            return

        # Create the output directory if it doesn't exist
        try:
            output_dir = Path(inputs['saving_folder'])
            if not output_dir.exists():
                output_dir.mkdir(parents=True)
                self.log_message(f"Created output directory: {output_dir}")
        except Exception as e:
            self.progress_bar.stop("Error")
            messagebox.showerror("Folder Error", f"Could not create output folder:\n{str(e)}")
            return

        # Switch to the Processing Log tab to show progress
        self.notebook.select(self.log_frame)

        # Handle specific files
        if inputs['specific_files_path']:
            try:
                with open(inputs['specific_files_path'], 'r') as f:
                    specific_files = [line.strip() for line in f if line.strip()]

                if not specific_files:
                    self.progress_bar.stop("Error")
                    messagebox.showerror("Empty File List", "The specific files list is empty.")
                    return

                inputs['specific_files'] = specific_files
                self.log_message(f"Processing {len(specific_files)} specific files from list")
            except Exception as e:
                self.progress_bar.stop("Error")
                messagebox.showerror("File List Error", f"Could not read file list:\n{str(e)}")
                return
        else:
            inputs['specific_files'] = None

        # Log the processing settings
        self.log_message("=== Starting Processing ===")
        self.log_message(f"Model: {inputs['model_path']}")
        self.log_message(f"Input folder: {inputs['recordings']}")
        self.log_message(f"Output folder: {inputs['saving_folder']}")
        self.log_message(f"Spectrogram: {inputs['spectrogram']} ({inputs['CLF']}-{inputs['CHF']} kHz)")
        self.log_message(f"Time range: {inputs['start_time']}s to {inputs['end_time'] or 'end'}")

        # Disable controls on the main thread before spawning worker thread
        self.toggle_controls(False)
        self.progress_bar.start_indeterminate("Initializing processing...")

        def process_thread():
            # Progress updater function that can be called from the processing module
            def update_progress(percent, status_text=None):
                self.output_queue.put(("progress", percent))
                if status_text:
                    self.output_queue.put(("status", status_text))
                    self.output_queue.put(status_text)

            # Redirect both stdout and stderr and temporarily route logging to the log queue
            qw = QueueWriter(self.output_queue)
            original_stdout = sys.stdout
            original_stderr = sys.stderr
            sys.stdout = qw
            sys.stderr = qw
            import logging
            root_logger = logging.getLogger()
            previous_handlers = list(root_logger.handlers)
            previous_level = root_logger.level
            log_handler = logging.StreamHandler(qw)
            log_handler.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
            root_logger.handlers = [log_handler]
            root_logger.setLevel(logging.INFO)

            try:
                # Import the processing module here to avoid any import errors
                # affecting the main GUI
                # (also lets the GUI start before the dependencies are installed)
                try:
                    from predict_and_extract_online import process_predict_extract
                    from process_predictions import process_prediction_files_in_folder
                except ImportError as e:
                    error_msg = (f"Could not import the processing module.\n"
                                f"Error: {str(e)}\n\n"
                                f"You may need to install dependencies first. "
                                f"Click the 'Install Dependencies' button and try again.")
                    self.output_queue.put(error_msg)
                    self.root.after(0, messagebox.showerror, "Import Error", error_msg)
                    return

                self.output_queue.put("Starting audio processing pipeline...")

                results = process_predict_extract(
                    recording_folder_path=inputs['recordings'],
                    saving_folder=inputs['saving_folder'],
                    cut_low_freq=inputs['CLF'],
                    cut_high_freq=inputs['CHF'],
                    image_normalize=inputs['image_norm'],
                    start_time=inputs['start_time'],
                    end_time=inputs['end_time'],
                    batch_size=inputs['batch_size'],
                    save=inputs['save'],
                    save_positives=inputs['save_p'],
                    model_path=inputs['model_path'],
                    binary_threshold=inputs['threshold'],
                    max_workers=inputs['max_workers'],
                    specific_files=inputs['specific_files'],
                    progress_callback=update_progress,
                    spectrogram=inputs['spectrogram'],
                )

                if inputs['extract']:
                    self.output_queue.put(("status", "Extracting audio clips..."))
                    self.output_queue.put("Extracting detected whistle sequences...")
                    process_prediction_files_in_folder(
                        inputs['saving_folder'],
                        inputs['recordings'],
                        max_workers=inputs['max_workers'] or 4,
                        audio_only=True,
                        max_gap=inputs['max_gap'],
                        min_duration=inputs['min_duration'],
                        max_duration=inputs['max_duration'],
                    )
                    self.output_queue.put("Audio extraction completed.")

                failed = sorted(name for name, count in results.items() if count is None)
                detections = sum(count or 0 for count in results.values())
                processed = len(results) - len(failed)

                if not results:
                    summary_msg = "No new audio files to process (already processed or none found)."
                    self.output_queue.put(summary_msg)
                    self.root.after(0, messagebox.showinfo, "Nothing to Process", summary_msg)
                elif failed:
                    warn_msg = (
                        f"Processed {processed} file(s) ({detections} detection(s)), "
                        f"but {len(failed)} file(s) failed:\n{', '.join(failed)}"
                    )
                    self.output_queue.put(f"WARNING: {warn_msg}")
                    self.root.after(0, messagebox.showwarning, "Completed with Errors", warn_msg)
                else:
                    self.output_queue.put(
                        f"\nProcessing completed successfully! ({processed} file(s), {detections} detection(s))"
                    )
                    success_msg = (
                        f"Processing completed successfully!\n\n"
                        f"Processed {processed} file(s): {detections} positive window(s).\n"
                        f"Results are saved in:\n{inputs['saving_folder']}"
                    )

                    def show_success_with_open_option():
                        result = messagebox.askquestion(
                            "Success",
                            f"{success_msg}\n\nWould you like to open the output folder?",
                            icon='info'
                        )
                        if result == 'yes':
                            try:
                                if sys.platform == 'win32':
                                    os.startfile(inputs['saving_folder'])
                                elif sys.platform == 'darwin':
                                    subprocess.call(['open', inputs['saving_folder']])
                                else:
                                    subprocess.call(['xdg-open', inputs['saving_folder']])
                            except Exception as e:
                                messagebox.showerror("Error", f"Could not open folder: {str(e)}")

                    self.root.after(0, show_success_with_open_option)

            except Exception as e:
                # Create detailed error message
                import traceback
                error_details = traceback.format_exc()
                error_output = (f"An error occurred during processing:\n\n"
                            f"{str(e)}\n\n"
                            f"See the Processing Log tab for more details.")

                # Keep the message: `e` no longer exists when the dialog is shown later
                error_message = str(e)

                # Log the full error
                self.output_queue.put(f"ERROR: {str(e)}")
                self.output_queue.put(error_details)

                # Show error dialog with options
                def show_error_dialog():
                    error_dialog = tk.Toplevel(self.root)
                    error_dialog.title("Processing Error")
                    error_dialog.geometry("600x400")
                    error_dialog.minsize(500, 300)

                    # Make dialog modal
                    error_dialog.transient(self.root)
                    error_dialog.grab_set()

                    # Dialog content
                    main_frame = ttk.Frame(error_dialog, padding=10)
                    main_frame.pack(fill=tk.BOTH, expand=True)

                    ttk.Label(main_frame, text="An error occurred during processing:",
                            font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 5))

                    ttk.Label(main_frame, text=error_message, foreground="red").pack(anchor="w", pady=(0, 10))

                    # Scrollable error details
                    ttk.Label(main_frame, text="Error details:").pack(anchor="w")

                    details_frame = ttk.Frame(main_frame)
                    details_frame.pack(fill=tk.BOTH, expand=True, pady=5)

                    details_text = scrolledtext.ScrolledText(details_frame, height=10,
                                                        wrap=tk.WORD, font=("Consolas", 9))
                    details_text.pack(fill=tk.BOTH, expand=True)
                    details_text.insert(tk.END, error_details)
                    details_text.config(state=tk.DISABLED)

                    # Button to copy error details
                    def copy_error():
                        self.root.clipboard_clear()
                        self.root.clipboard_append(error_details)
                        self.root.update()

                    buttons_frame = ttk.Frame(main_frame)
                    buttons_frame.pack(fill=tk.X, pady=10)

                    copy_btn = ttk.Button(buttons_frame, text="Copy Error Details",
                                        command=copy_error)
                    copy_btn.pack(side=tk.LEFT, padx=5)

                    close_btn = ttk.Button(buttons_frame, text="Close",
                                        command=error_dialog.destroy)
                    close_btn.pack(side=tk.RIGHT, padx=5)

                # Show the error dialog from the main thread
                self.root.after(0, show_error_dialog)

            finally:
                qw.flush()
                sys.stdout = original_stdout
                sys.stderr = original_stderr
                root_logger.handlers = previous_handlers
                root_logger.setLevel(previous_level)

                # Reset UI state
                self.root.after(0, self.progress_bar.stop, "Ready")
                self.root.after(0, lambda: self.toggle_controls(True))
                self.root.after(0, lambda: self.log_message("=== Processing finished ==="))

        # Start the processing in a separate thread
        processing_thread = threading.Thread(target=process_thread, daemon=True)
        processing_thread.start()

    def install_dependencies(self):
        """Install dependencies from requirements.txt using pip"""
        requirements_path = os.path.join(repo_root, "requirements.txt")
        if not os.path.exists(requirements_path):
            messagebox.showerror("Error", "requirements.txt not found!")
            return

        self.notebook.select(self.log_frame) # Switch to log tab
        self.log_message("=== Starting Dependency Installation ===")
        self.log_message("Installing dependencies from requirements.txt...")

        self.progress_bar.start_indeterminate("Installing...")
        self.toggle_controls(False)

        def install_thread():
            captured_lines = []
            try:
                process = subprocess.Popen(
                    [sys.executable, "-m", "pip", "install", "-r", requirements_path,
                    "--disable-pip-version-check", "--no-cache-dir"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    universal_newlines=True
                )

                for line in process.stdout:
                    captured_lines.append(line.rstrip())
                    self.output_queue.put(line) # Queue output for log

                process.wait()
                if process.returncode == 0:
                    self.output_queue.put("\nDependencies installed successfully!")
                    self.output_queue.put("=== Dependency Installation Complete ===")
                    self.root.after(0, messagebox.showinfo, "Success",
                                "Dependencies installed successfully!")
                else:
                    error_output = "\n".join(captured_lines)
                    error_output += f"\nInstallation failed with return code: {process.returncode}"
                    self.output_queue.put(f"Installation failed with return code: {process.returncode}")
                    self.output_queue.put("=== Dependency Installation Failed ===")

                    def show_install_error_dialog(error_details):
                        error_dialog = tk.Toplevel(self.root)
                        error_dialog.title("Installation Error")
                        error_dialog.geometry("600x400")
                        error_dialog.minsize(500, 300)
                        error_dialog.transient(self.root)
                        error_dialog.grab_set()

                        main_frame = ttk.Frame(error_dialog, padding=10)
                        main_frame.pack(fill=tk.BOTH, expand=True)

                        ttk.Label(main_frame, text="Error installing dependencies:",
                                font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 5))
                        ttk.Label(main_frame, text="Check the output below for details.",
                                font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 10))


                        details_frame = ttk.Frame(main_frame)
                        details_frame.pack(fill=tk.BOTH, expand=True, pady=5)

                        details_text = scrolledtext.ScrolledText(details_frame, height=10,
                                                            wrap=tk.WORD, font=("Consolas", 9))
                        details_text.pack(fill=tk.BOTH, expand=True)
                        details_text.insert(tk.END, error_details)
                        details_text.config(state=tk.DISABLED)

                        buttons_frame = ttk.Frame(main_frame)
                        buttons_frame.pack(fill=tk.X, pady=10)
                        close_btn = ttk.Button(buttons_frame, text="Close",
                                            command=error_dialog.destroy)
                        close_btn.pack(side=tk.RIGHT, padx=5)
                    self.root.after(0, show_install_error_dialog, error_output)


            except Exception as e:
                error_output = f"An unexpected error occurred during installation:\n{str(e)}"
                self.output_queue.put(error_output) # Log unexpected error
                self.output_queue.put("=== Dependency Installation Failed ===")
                self.root.after(0, messagebox.showerror, "Error", error_output) # Show basic error dialog

            finally:
                self.root.after(0, self.progress_bar.stop, "Ready")
                self.root.after(0, lambda: self.toggle_controls(True))
                self.root.after(0, lambda: self.log_message("=== Dependency Installation finished ==="))

        threading.Thread(target=install_thread, daemon=True).start()

    def check_output_queue(self):
        """Check for messages in the output queue and process them."""
        try:
            while True:
                message = self.output_queue.get_nowait()
                if isinstance(message, tuple) and message[0] == "progress":
                    self.progress_bar.set_progress(message[1])
                elif isinstance(message, tuple) and message[0] == "status":
                    self.progress_bar.set_status(message[1])
                else:
                    self.log_message(message)
        except queue.Empty:
            pass
        self.root.after(100, self.check_output_queue) # Check queue every 100ms

    def log_message(self, message):
        """Append a message to the log text area."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {message}\n"
        self.log_text.config(state=tk.NORMAL) # Enable editing to append
        self.log_text.insert(tk.END, formatted_message)
        self.log_text.see(tk.END) # Autoscroll to the bottom
        self.log_text.config(state=tk.DISABLED) # Disable editing

    def clear_log(self):
        """Clear the log text area."""
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete(1.0, tk.END)
        self.log_text.config(state=tk.DISABLED)

    def copy_log_to_clipboard(self):
        """Copy the content of the log text area to the clipboard."""
        log_content = self.log_text.get(1.0, tk.END)
        self.root.clipboard_clear()
        self.root.clipboard_append(log_content)
        self.root.update()
        self.log_message("Log copied to clipboard.")

if __name__ == "__main__":
    if tk is None:
        raise SystemExit("tkinter is required to run the GUI. Install python3-tk or use Predict_and_extract/main.py.")
    root = tk.Tk()
    app = ProcessingGUI(root)
    root.mainloop()