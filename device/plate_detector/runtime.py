"""Device detection loop: camera -> AOI -> inference -> tracking -> identity -> MQTT.

Validation tools attach to this loop through ``observers`` and may replace the
identity tracker with a recording subclass; the device never imports them.
"""

from __future__ import annotations

import threading
import time
import json
from collections import Counter
from dataclasses import dataclass, field

import cv2

from . import constants as const
from .aoi import full_frame_polygon, load_aoi_polygon, load_or_select_aoi_polygon, select_aoi_polygon
from .camera import open_source
from .dish import DishRecognizer
from .drawing import draw_aoi_overlay, draw_summary_panel, draw_tracked_instances, draw_tracking_guides
from .geometry import prepare_aoi_view
from .inference import (
    create_inference_client,
    describe_predictions,
    food_polygons,
    preprocess_aoi_for_inference,
    run_inference,
)
from .instances import create_color_history, create_tracker, process_predictions
from .plate_identity import PlateIdentityTracker
from .settings import (
    CAMERA_FPS,
    DEFAULT_WARP_ENABLED,
    PREPROCESS_MODE,
    PROCESS_EVERY_N_FRAMES,
    TARGET_CLASS,
    USE_AOI_DEFAULT,
)
from .snapshot import upload_camera_snapshot

WINDOW_TITLE = "Plate Segmentation + BBox + ByteTrack + HLS"


def _fps(duration_ms: float) -> float:
    return 1000.0 / duration_ms if duration_ms > 0.0 else 0.0


@dataclass
class FrameResult:
    """Everything one inference produced; handed to observers."""

    frame_index: int
    frame: object
    original_aoi: object
    masked_aoi: object
    model_input: object = None
    predictions: list = field(default_factory=list)
    classes: dict = field(default_factory=dict)
    best_confidence: float = 0.0
    instances: list = field(default_factory=list)
    inference_ms: float = 0.0
    capture_ms: float = 0.0
    aoi_ms: float = 0.0
    preprocess_ms: float = 0.0
    image_encode_ms: float = 0.0
    api_http_wait_ms: float = 0.0
    response_parse_ms: float = 0.0
    api_total_ms: float = 0.0
    queue_wait_ms: float = 0.0
    api_inference_ms: float = 0.0
    api_server_total_ms: float = 0.0
    prediction_parse_ms: float = 0.0
    tracking_ms: float = 0.0
    dish_ms: float = 0.0
    postprocess_ms: float = 0.0
    render_ms: float = 0.0
    device_total_ms: float = 0.0
    capture_fps: float = 0.0
    preprocess_fps: float = 0.0
    api_fps: float = 0.0
    render_fps: float = 0.0
    device_fps: float = 0.0
    plate_events: list = field(default_factory=list)
    preprocess_mode: str = PREPROCESS_MODE
    warp_active: bool = False
    use_aoi: bool = False


class DetectionObserver:
    """No-op base for validation hooks."""

    def on_inference(self, result: FrameResult) -> None:
        pass

    def display_lines(self) -> list[str]:
        return []

    def on_output(self, output, result: FrameResult | None) -> None:
        pass

    def on_key(self, key: int, result: FrameResult | None, output) -> None:
        pass

    def close(self) -> None:
        pass


class DetectorRuntime:
    def __init__(self, source, aoi_file, mqtt_camera_id="", identity=None, observers=(), show_window=True):
        self.source = source
        self.aoi_file = aoi_file
        self.identity = identity if identity is not None else PlateIdentityTracker()
        self.observers = list(observers)
        self.show_window = show_window
        self.client = create_inference_client()
        self.tracker = create_tracker(CAMERA_FPS / PROCESS_EVERY_N_FRAMES)
        self.color_history = create_color_history()
        self.dish_recognizer = DishRecognizer.from_settings(const)
        self.mqtt = None
        self.latest_frame = None
        if const.MQTT_ENABLED:
            from .mqtt import PlateMqttPublisher

            self.mqtt = PlateMqttPublisher(
                camera_id=mqtt_camera_id or None,
                aoi_file=aoi_file,
                on_snapshot_request=self._request_snapshot,
            )
        self.warp_enabled = DEFAULT_WARP_ENABLED
        self.latest: FrameResult | None = None
        self.last_error = ""
        self.last_debug_print = 0.0

    def _request_snapshot(self):
        frame = self.latest_frame
        if frame is None or self.mqtt is None:
            return
        camera_id = self.mqtt.status_topic.rsplit("/", 1)[-1]
        threading.Thread(
            target=upload_camera_snapshot,
            args=(frame.copy(), camera_id),
            daemon=True,
        ).start()

    def _initial_aoi(self, frame):
        self.use_aoi = USE_AOI_DEFAULT
        if self.use_aoi and const.BACKEND_URL:
            # A new camera must start and upload previews before an AOI is drawn in the web UI;
            # use the full frame until retained MQTT configuration arrives.
            self.aoi_polygon = load_aoi_polygon(self.aoi_file, frame.shape)
            if self.aoi_polygon is None:
                self.use_aoi = False
                self.aoi_polygon = full_frame_polygon(frame)
        elif self.use_aoi:
            self.aoi_polygon = load_or_select_aoi_polygon(frame, self.aoi_file)
        else:
            self.aoi_polygon = full_frame_polygon(frame)

    def _reset_tracking(self):
        self.tracker.reset()
        self.color_history.clear()
        if self.dish_recognizer is not None:
            self.dish_recognizer.reset()
        self.latest = None

    def _refresh_aoi_from_mqtt(self, frame):
        if self.mqtt is not None and self.mqtt.consume_aoi_updated():
            updated = load_aoi_polygon(self.aoi_file, frame.shape)
            if updated is not None:
                self.aoi_polygon = updated
                self.use_aoi = True

    def _aoi_view(self, frame):
        if self.use_aoi:
            return prepare_aoi_view(frame, self.aoi_polygon, self.warp_enabled)
        self.aoi_polygon = full_frame_polygon(frame)
        return frame, frame, 0, 0, None, False

    def _infer(self, result: FrameResult):
        started = time.perf_counter()
        api_started = time.perf_counter()
        prediction = run_inference(self.client, result.model_input)
        result.api_total_ms = (time.perf_counter() - api_started) * 1000.0
        api_timing = prediction.get("timing", {})
        client_timing = prediction.get("_client_timing_ms", {})
        if isinstance(client_timing, dict):
            result.image_encode_ms = float(client_timing.get("image_encode_ms", 0.0) or 0.0)
            result.api_http_wait_ms = float(client_timing.get("http_wait_ms", 0.0) or 0.0)
            result.response_parse_ms = float(client_timing.get("response_parse_ms", 0.0) or 0.0)
        if isinstance(api_timing, dict):
            result.queue_wait_ms = float(api_timing.get("queue_wait_ms", 0.0) or 0.0)
            result.api_inference_ms = float(api_timing.get("inference_ms", 0.0) or 0.0)
            result.api_server_total_ms = float(api_timing.get("server_total_ms", 0.0) or 0.0)
        parse_started = time.perf_counter()
        result.predictions, result.classes, result.best_confidence = describe_predictions(prediction)
        result.prediction_parse_ms = (time.perf_counter() - parse_started) * 1000.0
        # Classification/reflection filtering uses the same calibrated image as inference.
        tracking_started = time.perf_counter()
        result.instances = process_predictions(
            result=prediction,
            original_aoi=result.model_input,
            tracker=self.tracker,
            color_history=self.color_history,
        )
        if self.dish_recognizer is not None:
            dish_started = time.perf_counter()
            height, width = result.model_input.shape[:2]
            self.dish_recognizer.annotate(
                result.instances, food_polygons(prediction, width, height), result.model_input
            )
            result.dish_ms = (time.perf_counter() - dish_started) * 1000.0
        result.inference_ms = (time.perf_counter() - started) * 1000.0
        shape = result.original_aoi.shape
        self.identity.update(result.instances, shape, result.frame_index, result.inference_ms)
        result.tracking_ms = (time.perf_counter() - tracking_started) * 1000.0
        postprocess_started = time.perf_counter()
        if self.mqtt is not None:
            result.plate_events = self.mqtt.observe(result.instances, shape)
            for event, plate_id, _plate_class in result.plate_events:
                if event in {"exit", "catch", "track_lost"}:
                    self.identity.finalize_disappearance(plate_id, event)
        for observer in self.observers:
            observer.on_inference(result)
        result.postprocess_ms = (time.perf_counter() - postprocess_started) * 1000.0
        self._debug_print(result)

    def _timing_print(self, result: FrameResult):
        payload = {
            "frame_index": result.frame_index,
            "capture_ms": round(result.capture_ms, 2),
            "aoi_ms": round(result.aoi_ms, 2),
            "preprocess_ms": round(result.preprocess_ms, 2),
            "image_encode_ms": round(result.image_encode_ms, 2),
            "api_http_wait_ms": round(result.api_http_wait_ms, 2),
            "response_parse_ms": round(result.response_parse_ms, 2),
            "api_total_ms": round(result.api_total_ms, 2),
            "queue_wait_ms": round(result.queue_wait_ms, 2),
            "api_inference_ms": round(result.api_inference_ms, 2),
            "api_server_total_ms": round(result.api_server_total_ms, 2),
            "prediction_parse_ms": round(result.prediction_parse_ms, 2),
            "tracking_ms": round(result.tracking_ms, 2),
            "dish_ms": round(result.dish_ms, 2),
            "postprocess_ms": round(result.postprocess_ms, 2),
            "render_ms": round(result.render_ms, 2),
            "device_total_ms": round(result.device_total_ms, 2),
            "capture_fps": round(result.capture_fps, 2),
            "preprocess_fps": round(result.preprocess_fps, 2),
            "api_fps": round(result.api_fps, 2),
            "render_fps": round(result.render_fps, 2),
            "device_fps": round(result.device_fps, 2),
        }
        print("Timing:", json.dumps(payload, separators=(",", ":")), flush=True)

    def _debug_print(self, result: FrameResult):
        now = time.time()
        if now - self.last_debug_print < 1.0:
            return
        print(
            "Inference:",
            f"predictions={len(result.predictions)}",
            f"classes={dict(result.classes)}",
            f"best={result.best_confidence:.2f}",
            f"tracked={len(result.instances)}",
            f"target={TARGET_CLASS or 'ALL'}",
            f"dishes={dict(Counter(item['dish_name'] for item in result.instances if 'dish_name' in item))}",
            f"mode={result.preprocess_mode}",
            f"warp={'on' if result.warp_active else 'off'}",
            f"aoi={'on' if result.use_aoi else 'full'}",
        )
        self.last_debug_print = now

    def _process_frame(self, frame_index, frame, capture_ms=0.0):
        device_started = time.perf_counter()
        aoi_started = time.perf_counter()
        original_aoi, masked_aoi, aoi_x, aoi_y, inverse, warp_active = self._aoi_view(frame)
        aoi_ms = (time.perf_counter() - aoi_started) * 1000.0
        if original_aoi is None or original_aoi.size == 0:
            print("AOI is empty.")
            return None, None
        preprocess_started = time.perf_counter()
        model_input = preprocess_aoi_for_inference(masked_aoi)
        preprocess_ms = (time.perf_counter() - preprocess_started) * 1000.0
        result = FrameResult(
            frame_index=frame_index, frame=frame, original_aoi=original_aoi, masked_aoi=masked_aoi,
            model_input=model_input, warp_active=warp_active, use_aoi=self.use_aoi,
            capture_ms=capture_ms, aoi_ms=aoi_ms, preprocess_ms=preprocess_ms,
        )
        if frame_index == 1 or frame_index % PROCESS_EVERY_N_FRAMES == 0:
            try:
                self._infer(result)
                self.latest = result
                self.last_error = ""
            except Exception as error:  # keep the device loop alive on transient inference failures
                self.latest = None
                self.last_error = str(error)
                print("Inference error:", repr(error))
        render_started = time.perf_counter()
        output = self._render(frame, result, aoi_x, aoi_y, inverse)
        result.render_ms = (time.perf_counter() - render_started) * 1000.0
        result.device_total_ms = capture_ms + (time.perf_counter() - device_started) * 1000.0
        result.capture_fps = _fps(result.capture_ms)
        result.preprocess_fps = _fps(result.preprocess_ms)
        result.api_fps = _fps(result.api_total_ms)
        result.render_fps = _fps(result.render_ms)
        result.device_fps = _fps(result.device_total_ms)
        if result.api_total_ms > 0.0:
            self._timing_print(result)
        return output, result

    def _render(self, frame, result, aoi_x, aoi_y, inverse):
        latest = self.latest
        instances = latest.instances if latest is not None else []
        output = frame.copy()
        draw_aoi_overlay(output, self.aoi_polygon)
        draw_tracked_instances(
            frame=output, tracked_instances=instances, aoi_x=aoi_x, aoi_y=aoi_y,
            aoi_polygon=self.aoi_polygon, inverse_matrix=inverse,
        )
        draw_tracking_guides(output, self.aoi_polygon)
        extra_lines = [line for observer in self.observers for line in observer.display_lines()]
        draw_summary_panel(
            frame=output, tracked_instances=instances,
            inference_ms=latest.inference_ms if latest is not None else 0.0,
            preprocess_mode=result.preprocess_mode, warp_active=result.warp_active,
            use_aoi=self.use_aoi, recorder_lines=extra_lines or None,
        )
        if self.last_error:
            cv2.putText(
                output, "Inference error - see terminal", (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA,
            )
        return output

    def _handle_key(self, key, frame) -> bool:
        """Return False when the loop should stop."""
        if key == ord("q"):
            return False
        if key == ord("a"):
            self.use_aoi = not self.use_aoi
            self.aoi_polygon = (
                load_or_select_aoi_polygon(frame, self.aoi_file) if self.use_aoi else full_frame_polygon(frame)
            )
            self._reset_tracking()
        elif key == ord("r"):
            self.use_aoi = True
            self.aoi_polygon = select_aoi_polygon(frame, self.aoi_file)
            self._reset_tracking()
        elif key == ord("w"):
            self.warp_enabled = not self.warp_enabled
            self._reset_tracking()
        return True

    def run(self):
        capture, frame = open_source(self.source)
        self._initial_aoi(frame)
        frame_index = 0
        try:
            while True:
                capture_started = time.perf_counter()
                success, frame = capture.read()
                capture_ms = (time.perf_counter() - capture_started) * 1000.0
                if not success:
                    print("Camera frame could not be read.")
                    break
                frame_index += 1
                self.latest_frame = frame
                self._refresh_aoi_from_mqtt(frame)
                output, result = self._process_frame(frame_index, frame, capture_ms=capture_ms)
                if output is None:
                    break
                for observer in self.observers:
                    observer.on_output(output, self.latest)
                if not self.show_window:
                    continue
                cv2.imshow(WINDOW_TITLE, output)
                key = cv2.waitKey(1) & 0xFF
                for observer in self.observers:
                    observer.on_key(key, self.latest or result, output)
                if not self._handle_key(key, frame):
                    break
        finally:
            capture.release()
            for observer in self.observers:
                observer.close()
            if self.mqtt is not None:
                self.mqtt.close()
            if self.show_window:
                cv2.destroyAllWindows()
