import cv2
import json
import re
import subprocess
import time
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

try:
    import gpmf
except Exception:
    gpmf = None

CONF_THRES = 0.15
MIN_SAVED_CONF = 0.80
VIDEO_SOURCE = "GL014208.LRV"  # can be mp4 file or a stream URL later
MODEL_PATH = "checkpoints\\zeyadcode.pt"
OUT_FILENAME = "detections.jsonl"

def choose_video_source():
    """
    Ask whether to use a video file or a stream.
    Returns the selected source string, or None if the user cancels.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog
    except Exception as e:
        print(f"Source picker unavailable. Using default source. Reason: {e}")
        return VIDEO_SOURCE

    root = tk.Tk()
    root.withdraw()
    root.update()

    use_video = messagebox.askyesnocancel(
        "Select input source",
        "Choose input source:\n\nYes = video file\nNo = stream\nCancel = exit",
        parent=root,
    )

    if use_video is None:
        root.destroy()
        return None

    if use_video:
        filename = filedialog.askopenfilename(
            title="Choose video file",
            filetypes=[
                ("Video files", "*.mp4 *.mov *.lrv *.LRV *.avi *.mkv"),
                ("All files", "*.*"),
            ],
            parent=root,
        )
        root.destroy()
        return filename or None

    stream_input = simpledialog.askstring(
        "Stream input",
        "Enter stream URL or IP.\nExamples:\nudp://127.0.0.1:8554\nrtsp://192.168.1.10:8554/live\n192.168.1.10",
        initialvalue="udp://127.0.0.1:8554",
        parent=root,
    )
    root.destroy()

    if not stream_input:
        return None

    stream_input = stream_input.strip()
    if stream_input.startswith(("udp://", "rtsp://", "http://", "https://")):
        return stream_input

    if ":" in stream_input:
        return f"udp://{stream_input}"

    return f"udp://{stream_input}:8554"

#clamping function to ensure box coordinates are valid integers within frame dimensions
def clamp_int(x, lo, hi):
    x = int(x)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def is_valid_lat_lon(lat, lon):
    return not (lat == 0.0 and lon == 0.0) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def load_exiftool_gopro_gps_points(video_path):
    """
    Extract moving GoPro GPS telemetry from ExifTool's embedded metadata.
    HERO13 exposes moving GPS samples as GoPro_GPS9 inside Track4.
    Some older GoPros may expose moving GPS samples as GoPro_GPS5.
    """
    cmd = [
        "exiftool",
        "-ee",
        "-G1",
        "-a",
        "-s",
        "-n",
        # Some ExifTool versions expose HERO13 GoPro_GPS9 only as an unknown tag.
        "-u",
        "-GoPro_GPS9",
        "-GoPro_GPS5",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    points = []

    for line in result.stdout.splitlines():
        is_gps9 = "GoPro_GPS9" in line
        is_gps5 = "GoPro_GPS5" in line
        if not is_gps9 and not is_gps5:
            continue

        _, separator, sample_text = line.partition(":")
        if not separator:
            continue

        for sample in sample_text.split(","):
            try:
                values = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", sample)
                expected_count = 9 if is_gps9 else 5
                if len(values) < expected_count:
                    continue

                lat = float(values[0])
                lon = float(values[1])
                alt = float(values[2])
                speed_2d = float(values[3])
                speed_3d = float(values[4])
                gps_days = float(values[5]) if is_gps9 else None
                gps_seconds = float(values[6]) if is_gps9 else None
                dop = float(values[7]) if is_gps9 else None
                fix = int(float(values[8])) if is_gps9 else None
            except ValueError:
                continue

            if fix is not None and fix < 2:
                continue
            if not is_valid_lat_lon(lat, lon):
                continue

            point = {
                "lat": lat,
                "lon": lon,
                "alt": alt,
                "speed_2d": speed_2d,
                "speed_3d": speed_3d,
                "valid": True,
                "source": "exiftool_gopro_gps9" if is_gps9 else "exiftool_gopro_gps5"
            }
            if gps_days is not None:
                point["gps_days"] = gps_days
            if gps_seconds is not None:
                point["gps_seconds"] = gps_seconds
            if dop is not None:
                point["dop"] = dop
            if fix is not None:
                point["fix"] = fix

            points.append(point)

    return points


def load_gpmf_gps_points(video_path):
    # Older GoPro files can still work with the Python gpmf parser.
    if gpmf is None:
        raise RuntimeError("gpmf package not available (pip install gpmf ffmpeg-python)")

    stream = gpmf.io.extract_gpmf_stream(video_path)
    gps_blocks = gpmf.gps.extract_gps_blocks(stream)
    gps_data = list(map(gpmf.gps.parse_gps_block, gps_blocks))

    points = []
    for item in gps_data:
        try:
            lats = item[4]
            lons = item[5]
            alts = item[6]
            n = min(len(lats), len(lons), len(alts))
        except (IndexError, TypeError):
            continue

        for i in range(n):
            try:
                lat = float(lats[i])
                lon = float(lons[i])
                alt = float(alts[i])
            except (TypeError, ValueError):
                continue

            if not is_valid_lat_lon(lat, lon):
                continue

            points.append({
                "lat": lat,
                "lon": lon,
                "alt": alt,
                "valid": True,
                "source": "python_gpmf"
            })

    return points


def load_gopro_gps_points_from_video(video_path):
    gps_points = load_exiftool_gopro_gps_points(video_path)
    if gps_points:
        return gps_points

    return load_gpmf_gps_points(video_path)


def load_container_location_gps(video_path):
    """
    Read the static GPS location stored in the video container metadata.
    This is the same kind of location ExifTool shows as GPSCoordinates.
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format_tags=location,location-eng",
        "-of", "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    tags = data.get("format", {}).get("tags", {})
    location = tags.get("location") or tags.get("location-eng")

    if not location:
        raise RuntimeError("no container location metadata found")

    match = re.match(r"^([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)(?:/([+-]?\d+(?:\.\d+)?))?/?$", location)
    if not match:
        raise RuntimeError(f"could not parse container location metadata: {location}")

    lat = float(match.group(1))
    lon = float(match.group(2))
    alt = float(match.group(3)) if match.group(3) is not None else 0.0

    return {"lat": lat, "lon": lon, "alt": alt, "valid": True, "source": "container_location"}

def make_dummy_gps():
    return {"lat": 0.0, "lon": 0.0, "alt": 0.0, "valid": False}

#helper function to map frame_id to the best GPS point based on video timing and GPS point density
def gps_for_frame(frame_id, fps, duration_sec, gps_points, last_gps):

    if not gps_points or duration_sec <= 0 or fps <= 0:
        return last_gps

    video_time_sec = frame_id / fps

    # Proportional mapping:
    # gps_rate = len(gps_points) / duration_sec
    gps_rate = len(gps_points) / duration_sec
    idx = int(video_time_sec * gps_rate)

    if idx < 0:
        idx = 0
    if idx >= len(gps_points):
        idx = len(gps_points) - 1

    return gps_points[idx]

#simple cropping and saving function with error handling for empty crops and save failures
def crop_and_save(frame, x1, y1, x2, y2, save_path: Path):
    """
    Crop [y1:y2, x1:x2] and save to disk.
    Returns True if saved, False otherwise.
    """
    try:
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False
        # cv2.imwrite returns True/False
        return cv2.imwrite(str(save_path), crop)
    except Exception as e:
        print(f"Error saving crop to {save_path}: {e}")
        return False



def main():
    video_source = choose_video_source()
    if not video_source:
        print("No input source selected. Exiting.")
        return

    # load Zeyad's AI model for flah detection which sucks btw hehehe
    model = YOLO(MODEL_PATH, task="detect")

    # Try to load GoPro GPS points if VIDEO_SOURCE is an MP4 with telemetry
    source_path = Path(video_source)
    isFile = source_path.is_file()
    isStream = video_source.startswith(("udp://", "rtsp://", "http://", "https://"))

    cap = None
    if isFile:
        print(f"Input source detected as file: {video_source}")
        cap = cv2.VideoCapture(video_source)
    elif isStream:
        print(f"Input source detected as stream: {video_source}")
        cap = cv2.VideoCapture(video_source, cv2.CAP_FFMPEG)
        # For UDP streams, minimize buffer to prevent memory accumulation
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Keep only latest frame
    else:
        print(f"Error: Video source is not an existing file or supported stream: {video_source}")
        return
    
    if not cap.isOpened():
        print(f"Error: Could not open video source {video_source}")
        return

    # Video timing info (used to map GPS points to frames)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0  # fallback

    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not total_frames or total_frames <= 0:
        total_frames = 0

    duration_sec = (total_frames / fps) if total_frames else 0

    # Window settings
    WIN_NAME = "detect_flag.py (press q to quit)"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 700, 700)

    #file path for cropped images 
    run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path("detected_flags") / f"{run_stamp}_test"
    run_dir.mkdir(parents=True, exist_ok=True)  # safe folder creation
    print(f"Saving crops to: {run_dir}")
    
    # Output file in same directory as cropped images
    out_path = run_dir / OUT_FILENAME
    out = open(out_path, "w", encoding="utf-8")

    gps_points = []
    last_gps = make_dummy_gps()

    if isFile:
        try:
            gps_points = load_gopro_gps_points_from_video(video_source)
            if len(gps_points) > 0:
                print(f"Loaded {len(gps_points)} GoPro_GPS9 moving GPS points from Track4 telemetry.")
                print("Using moving GPS telemetry with proportional frame-to-GPS mapping.")
                last_gps = gps_points[0]
            else:
                print("No GoPro_GPS9 moving GPS points extracted. Trying container GPS fallback.")
                last_gps = load_container_location_gps(video_source)
                print(f"Using container GPS fallback: {last_gps['lat']}, {last_gps['lon']}")
        except Exception as e:
            print(f"GoPro_GPS9 telemetry extraction failed. Trying container GPS fallback. Reason: {e}")
            try:
                last_gps = load_container_location_gps(video_source)
                print(f"Using container GPS fallback: {last_gps['lat']}, {last_gps['lon']}")
            except Exception as fallback_error:
                print(f"Container GPS not available. Using dummy GPS. Reason: {fallback_error}")
    elif isStream:
        print("Stream source detected. GPS extraction from stream not supported. Using dummy GPS.")
    else:
        print("Unknown source type. GPS extraction not attempted. Using dummy GPS.")

    frame_id = 0
    consecutive_failures = 0
    max_failures = 30  # Break after 30 consecutive failed reads (~1.5 seconds at 20fps)

    while True:
        success, frame = cap.read()
        if not success:
            consecutive_failures += 1
            if consecutive_failures > max_failures:
                print(f"Stream ended: {consecutive_failures} consecutive read failures")
                break
            time.sleep(0.05)
            continue
        
        # Reset failure counter on successful read
        consecutive_failures = 0

        frame_id += 1
        ts = time.time()

        # Pick the best GPS for this frame (or keep last dummy/real)
        gps = gps_for_frame(frame_id, fps, duration_sec, gps_points, last_gps)
        last_gps = gps

        # Run detection
        results = model(frame, verbose=False, conf=CONF_THRES)
        r = results[0]

        # Show annotated frame
        annotated = r.plot()
        cv2.imshow(WIN_NAME, annotated)

        detections = []

        if r.boxes is not None and len(r.boxes) > 0:
            # Ultralytics boxes have xyxy, conf, cls
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy()

            h, w = frame.shape[:2]

            for det_i, ((x1, y1, x2, y2), c, class_id) in enumerate(zip(xyxy, confs, clss)):
                class_id = int(class_id)
                class_name = model.names.get(class_id, str(class_id))

                # Only crop and log high-confidence flags.
                if float(c) < MIN_SAVED_CONF:
                    continue

                # clamp coords
                x1 = clamp_int(x1, 0, w - 1)
                y1 = clamp_int(y1, 0, h - 1)
                x2 = clamp_int(x2, 0, w - 1)
                y2 = clamp_int(y2, 0, h - 1)

                # ensure ordering
                if x2 < x1:
                    x1, x2 = x2, x1
                if y2 < y1:
                    y1, y2 = y2, y1

                # IMPORTANT: slice end index should be +1 to include edge pixels
                # but keeping as-is is fine, we just ensure y2 > y1 and x2 > x1
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue

                # Save crop only when detected
                crop_filename = f"frame_{frame_id:06d}_det_{det_i:02d}_{class_name}_conf_{float(c):.2f}.jpg"
                crop_path = run_dir / crop_filename

                saved = crop_and_save(frame, x1, y1, x2, y2, crop_path)
                if not saved:
                    continue

                detections.append({
                    "class_name": class_name,
                    "conf": float(c),
                    "box": [x1, y1, x2, y2],
                    "crop_path": crop_filename  # Store relative filename for portability
                })

        # Log only if we actually saved at least one crop (means real detection)
        if len(detections) > 0:
            event = {
                "frame_id": frame_id,
                "timestamp": ts,   # you asked to keep normal time.time()
                "gps": gps,
                "detections": detections
            }

            out.write(json.dumps(event) + "\n")
            out.flush()  # real-time readable JSONL

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        
        # Explicit frame cleanup to prevent memory leaks
        frame = None

    out.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved detections to {out_path}")
    print(f"Crops saved under: {run_dir}")


if __name__ == "__main__":
    main()
