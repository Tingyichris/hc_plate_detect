"""Run one headless detector process for every configured camera."""

from __future__ import annotations

import signal
import subprocess
import sys
import time
from pathlib import Path

from plate_detector.camera_registry import (
    DEFAULT_CONFIG_FILE,
    auto_bind_devices,
    binding_for,
    enumerate_devices,
    load_device_config,
    resolve_camera_index,
)


ROOT = Path(__file__).resolve().parent
children: dict[str, subprocess.Popen] = {}
stopping = False
START_DELAY_SECONDS = 5


def camera_ids() -> set[str]:
    try:
        data = load_device_config(DEFAULT_CONFIG_FILE)
    except Exception as exc:
        print(f"Unable to load camera config: {exc}", flush=True)
        return set()
    return {
        str(item.get("camera_id", "")).strip()
        for item in data.get("cameras", [])
        if str(item.get("camera_id", "")).strip()
    }


def stop_all(*_args) -> None:
    global stopping
    stopping = True
    for child in children.values():
        child.terminate()


def reconcile() -> None:
    # Re-scan USB cameras for availability only.  Runtime discovery must not
    # rewrite the persistent logical-camera bindings.
    try:
        available = enumerate_devices()
    except Exception as exc:
        print(f"Unable to refresh camera bindings: {exc}", flush=True)
        available = []
    wanted = camera_ids()
    # Do not let disconnected cameras starve cameras that are currently
    # plugged in.  Resolve each binding against this scan before supervising
    # a detector process, so a lone cam-4 can start even when cam-1/cam-2 are
    # absent.
    present: set[str] = set()
    for camera_id in wanted:
        if binding_for(camera_id, DEFAULT_CONFIG_FILE) is None:
            continue
        try:
            resolve_camera_index(camera_id, devices=available)
        except (LookupError, ValueError):
            continue
        present.add(camera_id)
    wanted = present
    missing = sorted(wanted - children.keys())
    # Start only one camera per supervision cycle.  USB/OpenCV initialization
    # can briefly contend when several cameras are opened at the same time.
    if missing:
        camera_id = missing[0]
        print(f"Starting detector for {camera_id}", flush=True)
        children[camera_id] = subprocess.Popen(
            [sys.executable, str(ROOT / "main.py"), "detect", "--camera-id", camera_id, "--headless"],
            cwd=ROOT,
        )
    for camera_id in sorted(set(children) - wanted):
        print(f"Stopping detector for removed {camera_id}", flush=True)
        children.pop(camera_id).terminate()


def main() -> None:
    # Bind once at startup.  From this point on, hot-plug scans may start or
    # stop existing logical cameras, but must never create new cam-N IDs.
    try:
        auto_bind_devices()
    except Exception as exc:
        print(f"Unable to initialize camera bindings: {exc}", flush=True)
    signal.signal(signal.SIGTERM, stop_all)
    signal.signal(signal.SIGINT, stop_all)
    while not stopping:
        reconcile()
        for camera_id, child in list(children.items()):
            if child.poll() is not None:
                print(f"Detector {camera_id} exited ({child.returncode}); restarting", flush=True)
                children.pop(camera_id)
        time.sleep(START_DELAY_SECONDS)
    for child in children.values():
        child.wait(timeout=10)


if __name__ == "__main__":
    main()
