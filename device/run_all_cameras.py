"""Run one headless detector process for every configured camera."""

from __future__ import annotations

import signal
import subprocess
import sys
import time
from pathlib import Path

from plate_detector.camera_registry import DEFAULT_CONFIG_FILE, load_device_config


ROOT = Path(__file__).resolve().parent
children: dict[str, subprocess.Popen] = {}
stopping = False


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
    wanted = camera_ids()
    for camera_id in sorted(wanted - children.keys()):
        print(f"Starting detector for {camera_id}", flush=True)
        children[camera_id] = subprocess.Popen(
            [sys.executable, str(ROOT / "main.py"), "detect", "--camera-id", camera_id, "--headless"],
            cwd=ROOT,
        )
    for camera_id in sorted(set(children) - wanted):
        print(f"Stopping detector for removed {camera_id}", flush=True)
        children.pop(camera_id).terminate()


def main() -> None:
    signal.signal(signal.SIGTERM, stop_all)
    signal.signal(signal.SIGINT, stop_all)
    while not stopping:
        reconcile()
        for camera_id, child in list(children.items()):
            if child.poll() is not None:
                print(f"Detector {camera_id} exited ({child.returncode}); restarting", flush=True)
                children.pop(camera_id)
        time.sleep(5)
    for child in children.values():
        child.wait(timeout=10)


if __name__ == "__main__":
    main()
