from unittest.mock import Mock

from plate_detector import mqtt, mqtt_lifecycle


def test_unexplained_loss_expires_once_from_last_observation(monkeypatch):
    replay_disappearance(monkeypatch, 60, "track_lost")


def test_exit_candidate_keeps_exit_event(monkeypatch):
    replay_disappearance(monkeypatch, 30, "exit")


def replay_disappearance(monkeypatch, center, expected):
    clock = [10.0]
    monkeypatch.setattr(mqtt_lifecycle.time, "monotonic", lambda: clock[0])
    publisher = mqtt.PlateMqttPublisher.__new__(mqtt.PlateMqttPublisher)
    publisher.plates = {}
    publisher.topic = "sushi/pi-test/events/cam-1"
    publisher._publish = Mock()
    plate = {
        "persistent_plate_id": 4,
        "tracking_stage": "exit_candidate" if expected == "exit" else "counted",
        "stable_color": "red", "xyxy": [0, center - 5, 10, center + 5],
    }
    shape = (101, 100, 3)
    publisher.observe([plate], shape)
    clock[0] = 11.0
    assert publisher.observe([], shape) == []
    clock[0] = 12.4
    assert publisher.observe([dict(plate, ignore_after_exit=True)], shape) == [(expected, 4, "red")]
    assert publisher.observe([], shape) == []
    payload = publisher._publish.call_args.args[1]
    assert payload["event"] == expected
    if expected == "track_lost":
        assert payload["reason"] == "reconnect_timeout"
        assert payload["missing_seconds"] == 2.4
