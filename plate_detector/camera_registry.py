"""Persistent logical-camera bindings resolved from stable USB device paths."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Iterable

import cv2
from cv2_enumerate_cameras import enumerate_cameras


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "detector_config" / "device_config.json"
LEGACY_BINDINGS_FILE = PROJECT_ROOT / "detector_config" / "camera_bindings.json"
# Compatibility name for callers that imported the old constant.
DEFAULT_BINDINGS_FILE = DEFAULT_CONFIG_FILE


def _default_config() -> dict:
    return {
        "schema_version": 2,
        "pi_id": "",
        "mqtt": {
            "host": "127.0.0.1",
            "port": 1883,
            "username": "",
            "password": "",
            "qos": 1,
            "keepalive": 30,
        },
        "backend": {
            "url": "http://127.0.0.1:8000",
            "service_token": "dev-service-token",
            "snapshot_interval_seconds": 5,
        },
        "cameras": [],
    }


def enumerate_devices() -> list:
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    return list(enumerate_cameras(backend))


def _normalized_path(value: str) -> str:
    return str(value or "").strip().casefold()


def load_device_config(path: Path = DEFAULT_CONFIG_FILE) -> dict:
    if not path.is_file():
        if path == DEFAULT_CONFIG_FILE and LEGACY_BINDINGS_FILE.is_file():
            return load_device_config(LEGACY_BINDINGS_FILE)
        return _default_config()
    data = json.loads(path.read_text(encoding="utf-8"))
    # Read the former camera_bindings.json shape so existing installations can
    # migrate simply by running camera-bind once with the new code.
    if data.get("schema_version") == 1 and isinstance(data.get("bindings"), list):
        migrated = _default_config()
        migrated["cameras"] = data["bindings"]
        return migrated
    if data.get("schema_version") != 2:
        raise ValueError(f"Unsupported device config schema: {path}")
    if not isinstance(data.get("pi_id"), str):
        raise ValueError(f"device config pi_id must be text: {path}")
    if not isinstance(data.get("mqtt"), dict) or not isinstance(data.get("cameras"), list):
        raise ValueError(f"Invalid device config: {path}")
    merged = _default_config()
    merged["pi_id"] = data["pi_id"].strip()
    merged["mqtt"].update(data["mqtt"])
    merged["backend"].update(data.get("backend", {}))
    merged["cameras"] = data["cameras"]
    return merged


def save_device_config(data: dict, path: Path = DEFAULT_CONFIG_FILE) -> None:
    output = _default_config()
    output["pi_id"] = str(data.get("pi_id", "")).strip()
    output["mqtt"].update(data.get("mqtt", {}))
    output["backend"].update(data.get("backend", {}))
    output["cameras"] = list(data.get("cameras", []))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(output, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_bindings(path: Path = DEFAULT_CONFIG_FILE) -> dict:
    """Compatibility wrapper; new code should use load_device_config()."""
    return load_device_config(path)


def save_binding(
    camera_index: int,
    camera_id: str,
    mqtt_camera_id: str = "",
    handoff_role: str = "off",
    peer_camera_id: str = "",
    upstream_camera_id: str = "",
    downstream_camera_id: str = "",
    path: Path = DEFAULT_CONFIG_FILE,
    devices: Iterable | None = None,
) -> dict:
    available = list(devices) if devices is not None else enumerate_devices()
    device = next(
        (item for item in available if int(item.index) == int(camera_index)),
        None,
    )
    if device is None:
        raise LookupError(f"Camera index {camera_index} was not enumerated")
    device_path = str(getattr(device, "path", "") or "").strip()
    if not device_path:
        raise ValueError(
            f"Camera index {camera_index} has no stable USB path and cannot be bound"
        )
    logical_id = str(camera_id).strip()
    if not logical_id:
        raise ValueError("camera_id cannot be empty")
    if handoff_role not in {"off", "upstream", "downstream", "both"}:
        raise ValueError(f"Invalid handoff role: {handoff_role}")
    upstream_id = str(upstream_camera_id).strip()
    downstream_id = str(downstream_camera_id).strip()
    legacy_peer = str(peer_camera_id).strip()
    if not upstream_id and handoff_role == "downstream":
        upstream_id = legacy_peer
    if not downstream_id and handoff_role == "upstream":
        downstream_id = legacy_peer
    if upstream_id or downstream_id:
        handoff_role = "both" if upstream_id and downstream_id else (
            "downstream" if upstream_id else "upstream"
        )
    binding = {
        "camera_id": logical_id,
        "mqtt_camera_id": str(mqtt_camera_id).strip() or logical_id,
        "device_path": device_path,
        "device_name": str(getattr(device, "name", "") or ""),
        "vid": getattr(device, "vid", None),
        "pid": getattr(device, "pid", None),
        "handoff_role": handoff_role,
        "peer_camera_id": legacy_peer,
        "upstream_camera_id": upstream_id,
        "downstream_camera_id": downstream_id,
    }
    data = load_device_config(path)
    normalized = _normalized_path(device_path)
    data["cameras"] = [
        item
        for item in data["cameras"]
        if str(item.get("camera_id", "")) != logical_id
        and _normalized_path(item.get("device_path", "")) != normalized
    ]
    data["cameras"].append(binding)
    data["cameras"].sort(key=lambda item: str(item.get("camera_id", "")))
    save_device_config(data, path)
    return binding


def binding_for(camera_id: str, path: Path = DEFAULT_CONFIG_FILE) -> dict | None:
    logical_id = str(camera_id).strip()
    return next(
        (
            dict(item)
            for item in load_device_config(path)["cameras"]
            if str(item.get("camera_id", "")) == logical_id
        ),
        None,
    )


def resolve_camera_index(
    camera_id: str,
    path: Path = DEFAULT_CONFIG_FILE,
    devices: Iterable | None = None,
) -> tuple[int, dict]:
    binding = binding_for(camera_id, path)
    if binding is None:
        raise LookupError(
            f"No USB binding exists for {camera_id!r}. Run camera-bind first."
        )
    expected_path = _normalized_path(binding.get("device_path", ""))
    available = list(devices) if devices is not None else enumerate_devices()
    device = next(
        (
            item
            for item in available
            if _normalized_path(getattr(item, "path", "")) == expected_path
        ),
        None,
    )
    if device is None:
        visible = [
            f"{getattr(item, 'index', '?')}:{getattr(item, 'name', '?')}"
            for item in available
        ]
        raise LookupError(
            f"Bound USB camera {camera_id!r} is not connected at its saved path. "
            f"Visible cameras: {', '.join(visible) or 'none'}"
        )
    return int(device.index), binding
