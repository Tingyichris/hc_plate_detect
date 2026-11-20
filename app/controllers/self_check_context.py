"""Controller for the standalone 10 cm distance stability self-check.

This utility deliberately does not change the production detector, recorder,
MQTT publisher, or config/plate.toml.  Edit the SELF-CHECK SETTINGS below and
run:

    python main.py --camera 1

The existing camera/model/AOI settings are reused.  The selected AOI near edge
is treated as 0 cm and its far edge as TRACK_LENGTH_CM.  This is sufficient for
an operational self-check when those two AOI edges physically match the stated
locations.  It is not a ground-truth precision/recall test: without an
independent label or sensor, missed plates cannot be distinguished from empty
track.  The report therefore contains confidence and tracking stability proxy
metrics, not claimed model accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from app.models.handoff import HandoffMQTT
from plate_detector import constants as const
from plate_detector import detector as det
from plate_detector import supervision as sv
from plate_detector.camera_registry import (
    auto_bind_devices,
    binding_for,
    binding_for_index,
    enumerate_devices,
    resolve_camera_index,
)
from plate_detector.inference_sdk import InferenceConfiguration, InferenceHTTPClient
from plate_detector.topology import fetch_camera_neighbors

# The detector and self-check now live in one project and share this package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# SELF-CHECK SETTINGS -- keep these settings here; no TOML entry is required.
# ---------------------------------------------------------------------------

REQUIRED_DETECTION_LENGTH_CM = 60.0
ENTRY_BUFFER_CM = 5.0
EXIT_BUFFER_CM = 10.0
TRACK_LENGTH_CM = (
    ENTRY_BUFFER_CM + REQUIRED_DETECTION_LENGTH_CM + EXIT_BUFFER_CM
)
DETECTION_START_CM = ENTRY_BUFFER_CM
DETECTION_END_CM = ENTRY_BUFFER_CM + REQUIRED_DETECTION_LENGTH_CM
BIN_SIZE_CM = 10.0
NEAR_DISTANCE_CM = 0.0

# Change this default or launch with --camera N. Use --list-cameras to discover
# Windows camera indices.
DEFAULT_CAMERA_INDEX = 1

CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.50

# A bin is provisionally stable when it has enough observations and its lower
# confidence tail remains above this limit.  These are proxy thresholds, not
# precision/recall thresholds.
MIN_OBSERVATIONS_PER_BIN = 20
MIN_CONFIDENCE_P10 = 0.50
MAX_TRACK_GAP_RATE = 0.15
MIN_COLOR_ACCURACY = 0.95
PLANNED_PASSES = 20
TRACK_SPEED_CM_PER_SECOND = 10.0
PASS_RECONNECT_MAX_SECONDS = 3.5
REMOVAL_SUSPECT_SECONDS = 0.35
REMOVAL_CONFIRM_MIN_SECONDS = 0.65
REMOVAL_CONFIRM_MAX_SECONDS = 1.50
PASS_RECONNECT_DISTANCE_TOLERANCE_CM = 15.0
# The belt is one-way.  Keep a small allowance for projection jitter, but do
# not let a following plate jump backwards into an older pass.
PASS_RECONNECT_BACKWARD_TOLERANCE_CM = 3.0
# Keep the production recorder's bbox-based identity check as a second signal.
# This prevents a new tracker from being attached to a nearby plate merely
# because both plates have a plausible conveyor distance.
PASS_RECONNECT_BOX_SCORE_MAX = 1.5
PASS_RECONNECT_BOX_GATE_SECONDS = 2.0
PASS_RECONNECT_COLOR_MIN_VOTES = 2
PASS_RECONNECT_COLOR_MIN_RATIO = 0.75
PASS_RECONNECT_COLOR_MIN_CONFIDENCE = 0.85
BASELINE_MIN_OBSERVATIONS = 2
# Two consecutive equal observations retain a consensus gate while avoiding the
# extra inference cycle that made the live map appear roughly two seconds late.
CONTINUOUS_MIN_PUBLISH_OBSERVATIONS = 2
CONTINUOUS_MAX_FIRST_DISTANCE_CM = DETECTION_START_CM + BIN_SIZE_CM

# Automatic anomaly evidence.
ANOMALY_LOW_CONFIDENCE = 0.65
ANOMALY_CAPTURE_COOLDOWN_SECONDS = 0.75
ANOMALY_MAX_EXPECTED_INSTANCES = 3

# Physical plate order used by this installation.
EXPECTED_COLOR_SEQUENCE = ("orange", "light_green", "yellow")
DISPLAY_COLOR_NAMES = {
    "orange": "O",
    "light_green": "G",
    "yellow": "Y",
    "unknown": "?",
}


def normalize_operational_colors(instance: dict) -> None:
    """Map installation-specific raw gray evidence to the green plate class."""
    raw_current = str(instance.get("current_color", "unknown") or "unknown")
    raw_stable = str(instance.get("stable_color", "unknown") or "unknown")
    instance["raw_current_color"] = raw_current
    instance["raw_stable_color"] = raw_stable
    if raw_current == "gray":
        instance["current_color"] = "light_green"
    if raw_stable == "gray":
        instance["stable_color"] = "light_green"

WINDOW_TITLE = (
    f"Plate distance self-check "
    f"(L{REQUIRED_DETECTION_LENGTH_CM:g}, R{TRACK_LENGTH_CM:g}, "
    f"E{ENTRY_BUFFER_CM:g}, X{EXIT_BUFFER_CM:g})"
)
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
SELF_CHECK_AOI_FILE = PROJECT_ROOT / "self_check_aoi.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help=(
            "OpenCV camera index; when omitted, --camera-id is resolved from "
            "detector_config/device_config.json"
        ),
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="probe camera indices and exit",
    )
    parser.add_argument(
        "--select-roi",
        action="store_true",
        help="draw and save this self-check project's four-point ROI",
    )
    parser.add_argument(
        "--handoff-role", choices=("off", "upstream", "downstream", "both"),
        default=None, help="legacy override; neighbor IDs are preferred",
    )
    parser.add_argument(
        "--no-handoff", action="store_true",
        help="disable saved/backend handoff topology for this run",
    )
    parser.add_argument("--camera-id", default="", help="logical camera ID, e.g. cam-3")
    parser.add_argument(
        "--mqtt-camera-id",
        default="",
        help="MQTT camera ID; defaults to the saved binding or --camera-id",
    )
    parser.add_argument("--peer-camera-id", default="", help="other handoff camera ID")
    parser.add_argument(
        "--upstream-camera-id", default="",
        help="immediate upstream MQTT camera ID",
    )
    parser.add_argument(
        "--downstream-camera-id", default="",
        help="immediate downstream MQTT camera ID",
    )
    parser.add_argument(
        "--matching-mode", choices=("fifo",), default="fifo",
        help="cross-camera matching engine (production uses original FIFO)",
    )
    parser.add_argument(
        "--backend-url", default=str(const.TOPOLOGY_BACKEND_URL),
        help="backend base URL; active map supplies immediate neighbours",
    )
    parser.add_argument(
        "--backend-service-token", default=str(const.TOPOLOGY_SERVICE_TOKEN),
        help="optional service token for the active-map request",
    )
    parser.add_argument(
        "--continuous-handoff", action="store_true",
        help="always-on unknown-count/color handoff mode; does not require B",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="production mode: no window or keyboard controls; continuous recording",
    )
    parser.add_argument(
        "--autosave-seconds", type=float, default=5.0,
        help="live snapshot interval in seconds (default: 5)",
    )
    return parser.parse_args()


def save_self_check_aoi(polygon: np.ndarray, frame_shape) -> None:
    height, width = frame_shape[:2]
    normalized = [
        [float(point[0]) / width, float(point[1]) / height]
        for point in np.asarray(polygon)
    ]
    with SELF_CHECK_AOI_FILE.open("w", encoding="utf-8") as handle:
        json.dump(normalized, handle, indent=2)


def load_self_check_aoi(frame_shape):
    if not SELF_CHECK_AOI_FILE.exists():
        return None
    with SELF_CHECK_AOI_FILE.open("r", encoding="utf-8") as handle:
        normalized = json.load(handle)
    if not isinstance(normalized, list) or len(normalized) != 4:
        return None
    height, width = frame_shape[:2]
    polygon = np.asarray(
        [[point[0] * width, point[1] * height] for point in normalized],
        dtype=np.int32,
    )
    polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
    return polygon


def select_self_check_aoi(frame: np.ndarray) -> np.ndarray:
    points = []
    window_name = "Draw Self-Check ROI (exactly 4 points)"

    def mouse_callback(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)
    while True:
        preview = frame.copy()
        for index, point in enumerate(points, start=1):
            cv2.circle(preview, point, 6, (0, 255, 255), -1)
            cv2.putText(
                preview, str(index), (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2,
                cv2.LINE_AA,
            )
        if len(points) >= 2:
            cv2.polylines(
                preview, [np.asarray(points, dtype=np.int32)], len(points) == 4,
                (0, 255, 255), 2, cv2.LINE_AA,
            )
        cv2.putText(
            preview,
            "Left:add  Right:undo  Enter:save  Esc:cancel",
            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (255, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.imshow(window_name, preview)
        key = cv2.waitKey(20) & 0xFF
        if key in (10, 13) and len(points) == 4:
            polygon = np.asarray(points, dtype=np.int32)
            save_self_check_aoi(polygon, frame.shape)
            cv2.destroyWindow(window_name)
            print("Self-check ROI saved:", SELF_CHECK_AOI_FILE)
            return polygon
        if key == 27:
            cv2.destroyWindow(window_name)
            raise RuntimeError("Self-check ROI selection was cancelled.")


def camera_info_by_index():
    return {
        camera.index: camera
        for camera in enumerate_devices()
    }


def _read_warmed_frame(capture, attempts=30):
    last_frame = None
    for _ in range(attempts):
        ok, frame = capture.read()
        if ok and frame is not None:
            last_frame = frame
            # Reject UVC startup frames that are technically readable but
            # completely black.  OBS performs a similar warm-up implicitly.
            if float(frame.mean()) > 2.0 and int(frame.max()) > 10:
                return frame
        time.sleep(0.04)
    return last_frame


def _create_capture(camera_index: int, force_mjpeg: bool):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    capture = cv2.VideoCapture(camera_index, backend)
    if capture.isOpened() and force_mjpeg:
        # Both OpenCam units expose 1280x720 reliably to OBS as MJPEG.  Asking
        # OpenCV only for width/height/FPS may negotiate a black YUY2 stream.
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, det.CAMERA_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, det.CAMERA_HEIGHT)
        capture.set(cv2.CAP_PROP_FPS, det.CAMERA_FPS)
    return capture


def open_camera(camera_index: int):
    info = camera_info_by_index().get(camera_index)
    device_label = info.name if info is not None else "unknown device"
    for force_mjpeg in (True, False):
        capture = _create_capture(camera_index, force_mjpeg)
        if not capture.isOpened():
            capture.release()
            continue
        frame = _read_warmed_frame(capture)
        if frame is not None and float(frame.mean()) > 2.0 and int(frame.max()) > 10:
            mode = "MJPEG 1280x720" if force_mjpeg else "device default"
            print(
                f"Camera {camera_index} ({device_label}) opened with {mode}; "
                f"frame={frame.shape[1]}x{frame.shape[0]} mean={frame.mean():.1f}"
            )
            return capture, frame
        capture.release()

    info_hint = f" ({info.path})" if info is not None and info.path else ""
    raise RuntimeError(
        f"Camera index {camera_index} ({device_label}) opened no usable non-black "
        f"stream{info_hint}. Run 'python main.py --list-cameras'. "
        f"Close Camera/Teams/OBS/other detector processes if they own the device."
    )


def list_cameras() -> None:
    found = []
    cameras = enumerate_devices()
    bindings = auto_bind_devices(devices=cameras)
    print(f"Enumerated {len(cameras)} camera devices:")
    for info in cameras:
        print(f"  camera {info.index}: {info.name}")
        if info.path:
            print(f"    path: {info.path}")
        try:
            capture, frame = open_camera(info.index)
            height, width = frame.shape[:2]
            found.append(info.index)
            print(f"    stream: usable ({width}x{height}, mean={frame.mean():.1f})")
            capture.release()
        except RuntimeError as error:
            print(f"    stream: unusable ({error})")
    if not found:
        print("No readable camera found. Close apps using the cameras and retry.")
    else:
        if bindings:
            print("Automatic USB-port bindings:")
            for binding in bindings:
                print(f"  {binding['camera_id']}: {binding['device_path']}")
        print("Launch example:")
        print("  python main.py --camera-id cam-1")


def build_world_transform(aoi_polygon: np.ndarray):
    """Return image<->world homographies for the four-point conveyor AOI."""
    ordered = det.order_quad_points(aoi_polygon)
    # order_quad_points returns TL, TR, BR, BL.  The narrower/top edge is the
    # far end in the current installation; Y=TRACK_LENGTH_CM at that edge.
    world = np.asarray(
        [
            [0.0, TRACK_LENGTH_CM],
            [1.0, TRACK_LENGTH_CM],
            [1.0, NEAR_DISTANCE_CM],
            [0.0, NEAR_DISTANCE_CM],
        ],
        dtype=np.float32,
    )
    image_to_world = cv2.getPerspectiveTransform(ordered, world)
    world_to_image = cv2.getPerspectiveTransform(world, ordered)
    return image_to_world, world_to_image


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, matrix).reshape(-1, 2)


def distance_bin_start(distance_cm: float) -> float:
    """Return a 10 cm bin aligned to the formal decision interval."""
    bounded = float(np.clip(distance_cm, DETECTION_START_CM, DETECTION_END_CM))
    if math.isclose(bounded, DETECTION_END_CM):
        bounded = max(DETECTION_START_CM, bounded - 1e-6)
    offset = bounded - DETECTION_START_CM
    return DETECTION_START_CM + math.floor(offset / BIN_SIZE_CM) * BIN_SIZE_CM


def distance_bin_end(bin_start_cm: float) -> float:
    """Cap the final distance bin at the decision line."""
    return min(DETECTION_END_CM, bin_start_cm + BIN_SIZE_CM)


def draw_distance_grid(frame: np.ndarray, world_to_image: np.ndarray) -> None:
    distances = [NEAR_DISTANCE_CM, TRACK_LENGTH_CM]
    distances.extend(
        np.arange(
            DETECTION_START_CM,
            DETECTION_END_CM + 1e-6,
            BIN_SIZE_CM,
            dtype=float,
        )
    )
    distances.extend([DETECTION_START_CM, DETECTION_END_CM])
    distances = sorted(set(distances))
    for distance in distances:
        world_line = np.asarray([[0.0, distance], [1.0, distance]], np.float32)
        image_line = np.rint(transform_points(world_line, world_to_image)).astype(int)
        p1 = tuple(image_line[0])
        p2 = tuple(image_line[1])
        is_roi_end = math.isclose(distance, NEAR_DISTANCE_CM) or math.isclose(
            distance, TRACK_LENGTH_CM
        )
        is_detection_edge = math.isclose(
            distance, DETECTION_START_CM
        ) or math.isclose(distance, DETECTION_END_CM)
        if is_roi_end:
            color = (0, 210, 255)
        elif is_detection_edge:
            color = (0, 255, 0)
        else:
            color = (160, 160, 70)
        cv2.line(
            frame,
            p1,
            p2,
            color,
            2 if is_roi_end or is_detection_edge else 1,
            cv2.LINE_AA,
        )
        label_x = int((p1[0] + p2[0]) / 2)
        label_y = int((p1[1] + p2[1]) / 2)
        cv2.putText(
            frame,
            (
                f"{distance:.0f} cm "
                + (
                    "ENTRY"
                    if math.isclose(distance, DETECTION_START_CM)
                    else "DECISION END"
                    if math.isclose(distance, DETECTION_END_CM)
                    else ""
                )
            ).rstrip(),
            (label_x + 5, label_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )


