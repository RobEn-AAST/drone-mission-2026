import json
import threading
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk
from gpmf import gps
from Backend import UAVBackend


DETECTED_FLAGS_DIR = Path("detected_flags")
MIN_CONFIDENCE = 0.80
POLL_INTERVAL_MS = 1000
THUMB_SIZE = (110, 90)
DETAIL_SIZE = (720, 520)


@dataclass(frozen=True) # class to create object each flag real time also forzen means its read only cant be change after create
class FlagDetection:
    #basic info about the flag detection and also the path to the cropped image and gps data if available
    run_name: str
    frame_id: int
    detection_id: int
    class_name: str
    confidence: float
    box: list
    image_path: Path
    timestamp: float
    gps: dict

    @property
    def label(self) -> str:
        return f"Frame {self.frame_id} / Det {self.detection_id} / {self.confidence:.3f}"

    #genrate a unique key for each detection based on its attributes, used for caching and rendering logic in the GUI
    @property
    def key(self):
        return (self.run_name, self.frame_id, self.detection_id, str(self.image_path))



@dataclass # simple class to hold the state of each jsonl file being monitored, including the current read offset, any pending line that hasn't been processed yet, and the list of detections parsed from that file
class JsonlFileState:
    offset: int = 0
    pending_line: str = ""
    detections: list = field(default_factory=list)


def parse_event_detections(event, run_dir: Path, min_confidence: float = MIN_CONFIDENCE):
    detections = []
    for det_i, det in enumerate(event.get("detections", [])):
        confidence = float(det.get("conf", 0.0))
        if confidence <= min_confidence:
            continue

        image_path = run_dir / det.get("crop_path", "")
        if not image_path.exists():
            continue

        detections.append(
            FlagDetection(
                run_name=run_dir.name,
                frame_id=int(event.get("frame_id", 0)),
                detection_id=det_i,
                class_name=str(det.get("class_name", "unknown")),
                confidence=confidence,
                box=det.get("box", []),
                image_path=image_path,
                timestamp=float(event.get("timestamp", 0.0)),
                gps=event.get("gps", {}) or {},
            )
        )
    return detections


class DetectionStore:
    def __init__(self, base_dir: Path = DETECTED_FLAGS_DIR, min_confidence: float = MIN_CONFIDENCE):
        self.base_dir = base_dir
        self.min_confidence = min_confidence
        self.states = {}
        self.detections = []

    def refresh(self, force=False):
        if force:
            self.states = {}
            self.detections = []

        if not self.base_dir.exists():
            changed = bool(self.states or self.detections)
            self.states = {}
            self.detections = []
            return changed

        changed = False
        jsonl_paths = set(self.base_dir.glob("*/detections.jsonl"))

        for stale_path in set(self.states) - jsonl_paths:
            del self.states[stale_path]
            changed = True

        for jsonl_path in sorted(jsonl_paths):
            state = self.states.setdefault(jsonl_path, JsonlFileState())
            if self._read_new_lines(jsonl_path, state):
                changed = True

        if changed:
            self.detections = sorted(
                (
                    detection
                    for jsonl_path in sorted(self.states)
                    for detection in self.states[jsonl_path].detections
                ),
                key=lambda item: (item.run_name, item.frame_id, item.detection_id),
            )

        return changed

    def _read_new_lines(self, jsonl_path: Path, state: JsonlFileState):
        try:
            size = jsonl_path.stat().st_size
        except OSError:
            return False

        reset_changed = False
        if size < state.offset:
            reset_changed = bool(state.detections)
            state.offset = 0
            state.pending_line = ""
            state.detections = []

        if size == state.offset:
            return reset_changed

        try:
            with jsonl_path.open("r", encoding="utf-8") as handle:
                handle.seek(state.offset)
                chunk = handle.read()
                state.offset = handle.tell()
        except OSError:
            return False

        if not chunk:
            return reset_changed

        text = state.pending_line + chunk
        if text.endswith("\n"):
            lines = text.splitlines()
            state.pending_line = ""
        else:
            lines = text.splitlines()
            state.pending_line = lines.pop() if lines else text

        new_detections = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            new_detections.extend(parse_event_detections(event, jsonl_path.parent, self.min_confidence))

        if not new_detections:
            return reset_changed

        state.detections.extend(new_detections)
        return True


def load_detections(base_dir: Path = DETECTED_FLAGS_DIR, min_confidence: float = MIN_CONFIDENCE):
    store = DetectionStore(base_dir, min_confidence)
    store.refresh(force=True)
    return store.detections


def resize_for_box(image: Image.Image, box_size):
    return image.resize(box_size, Image.Resampling.LANCZOS)


class FlagGalleryApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Captured Flag Gallery")
        self.geometry("1120x760")
        self.minsize(900, 600)

        self.all_detections = []
        self.filtered_detections = []
        self.thumbnail_refs = []
        self.thumbnail_cache = {}
        self.rendered_keys = ()
        self.store = DetectionStore()
        self.run_filter = tk.StringVar(value="All runs")
        self.auto_refresh = tk.BooleanVar(value=True)
        self.status_text = tk.StringVar(value="")
        self.refresh_job = None

        #MAVLink connection string for connecting to the UAV, using UDP on localhost and port 14551.
        self.backend = UAVBackend("udp:127.0.0.1:14551") 
        self.backend.connect()
        self.backend.download_original_mission()
        self.backend.gui_callback = self.on_interrupt_finished

        self._build_layout()
        self.reload(force=True)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.schedule_auto_reload()

    def _build_layout(self):
        toolbar = ttk.Frame(self, padding=(12, 10))
        toolbar.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(toolbar, text=f"Confidence > {MIN_CONFIDENCE:.2f}").pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Reload", command=lambda: self.reload(force=True)).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Checkbutton(toolbar, text="Live", variable=self.auto_refresh, command=self.update_status).pack(
            side=tk.LEFT, padx=(10, 0)
        )

        ttk.Label(toolbar, text="Run:").pack(side=tk.LEFT, padx=(20, 6))
        self.run_combo = ttk.Combobox(toolbar, textvariable=self.run_filter, state="readonly", width=36)
        self.run_combo.pack(side=tk.LEFT)
        self.run_combo.bind("<<ComboboxSelected>>", lambda _event: self.apply_filter())

        ttk.Label(toolbar, textvariable=self.status_text).pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(self, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.grid_frame = ttk.Frame(self.canvas, padding=12)

        self.grid_frame.bind(
            "<Configure>",
            lambda _event: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )

        self.canvas_window = self.canvas.create_window((0, 0), window=self.grid_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.bind("<Configure>", self._resize_canvas_window)

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def _resize_canvas_window(self, event):
        self.canvas.itemconfigure(self.canvas_window, width=event.width)

    def schedule_auto_reload(self):
        self.refresh_job = self.after(POLL_INTERVAL_MS, self.auto_reload)

    def auto_reload(self):
        if self.auto_refresh.get():
            self.reload()
        self.schedule_auto_reload()

    def reload(self, force=False):
        changed = self.store.refresh(force=force)
        if not force and not changed:
            self.update_status()
            return

        self.all_detections = self.store.detections
        run_names = ["All runs"] + sorted({item.run_name for item in self.all_detections})
        self.run_combo.configure(values=run_names)
        if self.run_filter.get() not in run_names:
            self.run_filter.set("All runs")
        self.apply_filter()

    def apply_filter(self):
        selected_run = self.run_filter.get()
        if selected_run == "All runs":
            self.filtered_detections = self.all_detections
        else:
            self.filtered_detections = [item for item in self.all_detections if item.run_name == selected_run]

        self.update_status()
        self.render_grid()

    def update_status(self):
        live_state = "live on" if self.auto_refresh.get() else "live paused"
        self.status_text.set(f"{len(self.filtered_detections)} flags shown / {live_state}")

    def render_grid(self):
        new_keys = tuple(item.key for item in self.filtered_detections)
        if self.rendered_keys and new_keys[: len(self.rendered_keys)] == self.rendered_keys:
            columns = 5
            for index in range(len(self.rendered_keys), len(self.filtered_detections)):
                self.create_detection_card(self.filtered_detections[index], index, columns)
            self.rendered_keys = new_keys
            return

        scroll_position = self.canvas.yview()[0] if self.canvas.winfo_exists() else 0.0
        for child in self.grid_frame.winfo_children():
            child.destroy()
        self.thumbnail_refs = []
        self.rendered_keys = new_keys

        if not self.filtered_detections:
            ttk.Label(
                self.grid_frame,
                text="No saved flag crops found at confidence > 0.80.",
                padding=24,
            ).grid(row=0, column=0, sticky="w")
            return

        columns = 5
        for index, detection in enumerate(self.filtered_detections):
            self.create_detection_card(detection, index, columns)

        for column in range(columns):
            self.grid_frame.columnconfigure(column, weight=1)

        self.after_idle(lambda: self.canvas.yview_moveto(scroll_position))

    def create_detection_card(self, detection: FlagDetection, index: int, columns: int):
        row = index // columns
        column = index % columns
        card = ttk.Frame(self.grid_frame, padding=8, relief=tk.RIDGE)
        card.grid(row=row, column=column, padx=8, pady=8, sticky="nsew")

        thumb = self.get_thumbnail(detection)
        button = ttk.Button(card, image=thumb, command=lambda item=detection: self.open_detail(item))
        button.pack()

        ttk.Label(card, text=f"ID: {detection.frame_id}-{detection.detection_id}").pack(pady=(8, 0))
        ttk.Label(card, text=f"Conf: {detection.confidence:.3f}").pack()

    def get_thumbnail(self, detection: FlagDetection):
        image_path = detection.image_path
        cache_key = str(image_path)
        try:
            mtime_ns = image_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0

        cached = self.thumbnail_cache.get(cache_key)
        if cached and cached[0] == mtime_ns:
            thumb = cached[1]
        else:
            with Image.open(image_path) as image:
                thumb = ImageTk.PhotoImage(resize_for_box(image, THUMB_SIZE))
            self.thumbnail_cache[cache_key] = (mtime_ns, thumb)

        self.thumbnail_refs.append(thumb)
        return thumb

    def open_detail(self, detection: FlagDetection):
        dialog = tk.Toplevel(self)
        dialog.title(f"Flag {detection.frame_id}-{detection.detection_id}")
        dialog.geometry("880x720")
        dialog.minsize(760, 560)

        with Image.open(detection.image_path) as image:
            preview = ImageTk.PhotoImage(resize_for_box(image, DETAIL_SIZE))
        dialog.preview_ref = preview

        ttk.Label(dialog, image=preview, padding=12).pack()

        gps = detection.gps
        gps_text = "invalid"
        if gps.get("valid"):
            gps_text = f"lat {gps.get('lat')}, lon {gps.get('lon')}, alt {gps.get('alt')}"

        info = (
            f"Run: {detection.run_name}\n"
            f"ID: {detection.frame_id}-{detection.detection_id}\n"
            f"Class: {detection.class_name}\n"
            f"Confidence: {detection.confidence:.6f}\n"
            f"Box: {detection.box}\n"
            f"GPS: {gps_text}\n"
            f"Image: {detection.image_path}"
        )
        ttk.Label(dialog, text=info, justify=tk.LEFT, padding=(14, 0, 14, 10)).pack(anchor="w")

        buttons = ttk.Frame(dialog, padding=(14, 0, 14, 14))
        buttons.pack(fill=tk.X)
        ttk.Button(buttons, text="Run Interrupt", command=lambda: self.run_interrupt_stub(detection)).pack(
            side=tk.LEFT
        )
        ttk.Button(buttons, text="Close", command=dialog.destroy).pack(side=tk.RIGHT)

    def run_interrupt_stub(self, detection: FlagDetection):

        gps = detection.gps

        if not gps.get("valid"):
            messagebox.showwarning(
                "Interrupt not ready",
                "This detection has no valid GPS yet. Future pymavlink code should stop here.",
            )
            return

        lat = gps["lat"]
        lon = gps["lon"]
        alt = gps.get("alt", 70) #Default altitude of 70 meters if not provided in the GPS data

        import threading

        threading.Thread(
            target=self.backend.start_interrupt,
            args=(lat, lon, alt),
            daemon=True
        ).start()
    
    def on_interrupt_finished(self):

        def _restore():
            messagebox.showinfo("Mission", "Restoring original mission...")
            self.backend.restore_and_resume()

        self.after(0, _restore)

    def on_close(self):
        if self.refresh_job is not None:
            self.after_cancel(self.refresh_job)
        self.destroy()


if __name__ == "__main__":
    app = FlagGalleryApp()
    app.mainloop()
