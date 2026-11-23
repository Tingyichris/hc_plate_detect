"""Headless detector startup must never initialize OpenCV HighGUI."""

from __future__ import annotations

import argparse
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from plate_detector import launcher
from plate_detector.runtime import DetectorRuntime
from plate_detector.snapshot import upload_camera_snapshot


class HeadlessLauncherTest(unittest.TestCase):
    def test_headless_argument_disables_runtime_window(self):
        args = argparse.Namespace(
            camera=4,
            camera_id="",
            mqtt_camera_id="",
            headless=True,
        )
        selection = SimpleNamespace(
            camera_index=4,
            camera_id="cam-1",
            mqtt_camera_id="cam-1",
            binding={},
        )
        runtime = Mock()

        with (
            patch.object(launcher, "auto_bind_devices"),
            patch.object(launcher, "load_device_config"),
            patch.object(launcher, "resolve_camera_selection", return_value=selection),
            patch.object(launcher, "resolve_aoi_file", return_value="aoi.json"),
            patch("plate_detector.runtime.DetectorRuntime", return_value=runtime) as runtime_class,
        ):
            self.assertIs(launcher.build_runtime(args), runtime)

        self.assertFalse(runtime_class.call_args.kwargs["show_window"])

    def test_headless_run_skips_all_highgui_calls(self):
        detector = DetectorRuntime.__new__(DetectorRuntime)
        detector.source = 4
        detector.show_window = False
        detector.observers = []
        detector.mqtt = None

        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        capture = Mock()
        capture.read.side_effect = [(True, frame), (False, None)]

        with (
            patch("plate_detector.runtime.open_source", return_value=(capture, frame)),
            patch.object(detector, "_initial_aoi"),
            patch.object(detector, "_refresh_aoi_from_mqtt"),
            patch.object(detector, "_process_frame", return_value=(frame, None)),
            patch("plate_detector.runtime.cv2.imshow") as imshow,
            patch("plate_detector.runtime.cv2.waitKey") as wait_key,
            patch("plate_detector.runtime.cv2.destroyAllWindows") as destroy_windows,
        ):
            detector.run()

        imshow.assert_not_called()
        wait_key.assert_not_called()
        destroy_windows.assert_not_called()
        capture.release.assert_called_once_with()

    def test_snapshot_upload_uses_configured_ca_certificate(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        tls_context = Mock()

        with (
            patch("plate_detector.snapshot.const.BACKEND_URL", "https://192.168.100.69"),
            patch("plate_detector.snapshot.const.BACKEND_CA_CERT", "certs/hcdmap.crt"),
            patch("plate_detector.snapshot.const.PI_ID", "pi-01"),
            patch("plate_detector.snapshot.const.MQTT_CAMERA_ID", "cam-1"),
            patch("plate_detector.snapshot.const.project_path", return_value=Path("/opt/plate-detect/certs/hcdmap.crt")),
            patch("plate_detector.snapshot.ssl.create_default_context", return_value=tls_context) as create_context,
            patch("plate_detector.snapshot.urllib.request.urlopen", return_value=response) as urlopen,
        ):
            upload_camera_snapshot(frame)

        create_context.assert_called_once_with(cafile=str(Path("/opt/plate-detect/certs/hcdmap.crt")))
        self.assertIs(urlopen.call_args.kwargs["context"], tls_context)


if __name__ == "__main__":
    unittest.main()
