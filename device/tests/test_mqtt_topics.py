import unittest
import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from plate_detector.mqtt import (
    PLATE_COLOR_CODES, PlateMqttPublisher, camera_topics, mqtt_client_id,
)
from plate_detector.settings import COLOR_NAMES


class MqttTopicTest(unittest.TestCase):
    def test_each_process_gets_a_unique_mqtt_client_id(self):
        first = mqtt_client_id("pi-01", "cam-1")
        second = mqtt_client_id("pi-01", "cam-1")

        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("pi-01-cam-1-"))

    def test_pi_id_namespaces_duplicate_local_camera_ids(self):
        self.assertEqual(
            camera_topics("pi-02", "cam-1"),
            ("sushi/pi-02/events/cam-1", "sushi/pi-02/status/cam-1"),
        )

    def test_every_classified_color_has_a_map_color(self):
        self.assertEqual(set(COLOR_NAMES) - set(PLATE_COLOR_CODES), set())

    def test_topic_wildcards_are_rejected(self):
        with self.assertRaises(ValueError):
            camera_topics("pi/+", "cam-1")

    def test_aoi_message_is_saved_for_the_current_camera(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            publisher = PlateMqttPublisher.__new__(PlateMqttPublisher)
            publisher.aoi_topic = "sushi/pi-01/config/cam-1/aoi"
            publisher.aoi_file = Path(temporary_directory) / "aoi" / "cam-1.json"
            publisher._aoi_updated = False
            points = [[0.1, 0.1], [0.1, 0.9], [0.9, 0.9], [0.9, 0.1]]
            publisher._handle_message(None, None, SimpleNamespace(
                topic=publisher.aoi_topic,
                payload=json.dumps({"points": points}).encode(),
            ))
            self.assertEqual(json.loads(publisher.aoi_file.read_text()), points)
            self.assertTrue(publisher.consume_aoi_updated())

    def test_observe_does_not_publish_periodic_status(self):
        publisher = PlateMqttPublisher.__new__(PlateMqttPublisher)
        publisher._connected = True
        publisher.plates = {}
        publisher._publish_status = Mock()

        self.assertEqual(publisher.observe([], (720, 1280, 3)), [])

        publisher._publish_status.assert_not_called()

    def test_lwt_payload_marks_unexpected_disconnect(self):
        publisher = PlateMqttPublisher.__new__(PlateMqttPublisher)

        self.assertEqual(
            json.loads(publisher._status_payload("offline", reason="lwt")),
            {"state": "offline", "reason": "lwt"},
        )

    def test_graceful_close_publishes_offline_before_disconnect(self):
        publisher = PlateMqttPublisher.__new__(PlateMqttPublisher)
        publisher._closed = False
        publisher._connected = True
        publisher._stop_event = threading.Event()
        publisher._connect_retry_thread = None
        publisher.client = Mock()
        publish_info = Mock(rc=0)
        publisher._publish_status = Mock(return_value=publish_info)

        publisher.close()

        publisher._publish_status.assert_called_once_with("offline")
        publish_info.wait_for_publish.assert_called_once_with(timeout=2.0)
        publisher.client.disconnect.assert_called_once_with()
        publisher.client.loop_stop.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
