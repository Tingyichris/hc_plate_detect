"""Launch the production detector with optional USB camera binding resolution."""

from __future__ import annotations

import argparse

from . import constants as const
from .camera_registry import load_device_config, resolve_camera_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--camera", type=int, help="explicit current camera index")
    selection.add_argument("--camera-id", default="", help="saved logical camera ID")
    parser.add_argument(
        "--mqtt-camera-id",
        default="",
        help="override the binding/default MQTT camera ID",
    )
    args = parser.parse_args()

    device_config = load_device_config()
    pi_id = str(device_config.get("pi_id", "")).strip()
    if const.MQTT_ENABLED and not pi_id:
        raise RuntimeError(
            "pi_id is empty; edit detector_config/device_config.json before starting detection"
        )
    mqtt = device_config["mqtt"]
    const.PI_ID = pi_id
    const.REPORT_MQTT_BROKER_HOST = str(mqtt["host"])
    const.REPORT_MQTT_BROKER_PORT = int(mqtt["port"])
    const.REPORT_MQTT_USERNAME = str(mqtt.get("username", ""))
    const.REPORT_MQTT_PASSWORD = str(mqtt.get("password", ""))
    const.REPORT_MQTT_QOS = int(mqtt.get("qos", 1))
    const.MQTT_KEEPALIVE = int(mqtt.get("keepalive", 30))
    backend = device_config["backend"]
    const.BACKEND_URL = str(backend.get("url", "")).rstrip("/")
    const.BACKEND_SERVICE_TOKEN = str(backend.get("service_token", ""))
    const.SNAPSHOT_INTERVAL_SECONDS = float(backend.get("snapshot_interval_seconds", 5))

    camera_index = args.camera
    mqtt_camera_id = args.mqtt_camera_id.strip()
    if args.camera_id:
        camera_index, binding = resolve_camera_index(args.camera_id)
        if not mqtt_camera_id:
            mqtt_camera_id = str(binding.get("mqtt_camera_id", "")).strip()
        print(
            f"Resolved {args.camera_id} to current camera index {camera_index} "
            "via saved USB path."
        )
        const.AOI_FILE = str(
            binding.get("aoi_file")
            or f"detector_config/aoi/{args.camera_id}.json"
        )
    from . import detector

    if camera_index is not None:
        detector.CAMERA_ID = int(camera_index)
        detector.VIDEO_SOURCE = None
    if mqtt_camera_id:
        const.MQTT_CAMERA_ID = mqtt_camera_id
    detector.main()


if __name__ == "__main__":
    main()
