"""Upload camera previews to the backend."""

from __future__ import annotations

import ssl
import urllib.parse
import urllib.request

import cv2

from . import constants as const


def backend_ssl_context() -> ssl.SSLContext:
    """Trust the deployment CA without disabling TLS verification."""
    ca_cert = str(const.BACKEND_CA_CERT).strip()
    if not ca_cert:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=str(const.project_path(ca_cert)))


def upload_camera_snapshot(frame, camera_id: str = ""):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return
    source_id = f"{const.PI_ID}/{camera_id or const.MQTT_CAMERA_ID}"
    url = (f"{const.BACKEND_URL}/api/ingest/camera-snapshot?source_id="
           f"{urllib.parse.quote(source_id, safe='')}")
    request = urllib.request.Request(
        url, data=encoded.tobytes(), method="POST",
        headers={"Content-Type": "image/jpeg",
                 "Authorization": f"Bearer {const.BACKEND_SERVICE_TOKEN}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=5, context=backend_ssl_context()):
            pass
    except OSError as exc:
        print(f"Snapshot upload failed: {exc}")
