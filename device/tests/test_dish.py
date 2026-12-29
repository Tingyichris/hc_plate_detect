import unittest
from unittest.mock import patch

import numpy as np

from plate_detector import inference, runtime
from plate_detector import instances as instances_module
from plate_detector.dish import (
    UNKNOWN_DISH, DishRecognizer, assign_food, food_crop,
)
from plate_detector.mqtt import PlateMqttPublisher


def square(x, y, size):
    return np.array(
        [[x, y], [x + size, y], [x + size, y + size], [x, y + size]], np.int32
    )


def prediction(name, x, y, size, confidence=0.9):
    return {
        "class": name, "confidence": confidence,
        "x": x + size / 2, "y": y + size / 2, "width": size, "height": size,
        "points": [{"x": int(a), "y": int(b)} for a, b in square(x, y, size)],
    }


def recognizer(answers, **options):
    """Recognizer with scripted classifier answers instead of a real model."""
    item = DishRecognizer.__new__(DishRecognizer)
    item.class_ids, item.names = ["d001", "d002"], {"d001": "鮭魚"}
    item.confidence, item.min_sharpness = 0.9, 0.0
    item.min_votes, item.history = 2, 7
    item.every_n = options.get("every_n", 1)
    item.max_per_frame = options.get("max_per_frame", 2)
    item.last_error = ""
    item.reset()
    replies = iter(answers)
    item.classify = lambda _crop: next(replies)
    return item


class DishTest(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(0).integers(
            1, 255, (200, 300, 3), dtype=np.uint8
        )
        self.plates = [
            {"tracker_id": 1, "polygon": square(10, 10, 100)},
            {"tracker_id": 2, "polygon": square(150, 10, 100)},
        ]

    def test_food_is_never_a_plate_and_reaches_the_recognizer(self):
        result = {"predictions": [
            prediction("plate", 10, 10, 100), prediction("food", 40, 40, 40),
        ]}
        with patch.object(inference, "TARGET_CLASS", ""):
            detections, _polygons = inference.predictions_to_detections(result, 300, 200)
        self.assertEqual(len(detections), 1)
        self.assertEqual(len(inference.food_polygons(result, 300, 200)), 1)

    def test_live_loop_adds_the_dish_before_publishing(self):
        """Real runtime inference step; only the camera, server and classifier are faked."""
        result = {"predictions": [
            prediction("plate", 10, 80, 100), prediction("food", 40, 110, 40),
        ]}
        sent = []
        with (
            patch.object(runtime, "create_inference_client"),
            patch.object(runtime.const, "MQTT_ENABLED", False),
            patch.object(runtime.DishRecognizer, "from_settings",
                         return_value=recognizer([("d001", 0.99)] * 9)),
            patch.object(runtime, "run_inference", return_value=result),
            patch.object(instances_module, "EXCLUDED_PLATE_COLORS", set()),
        ):
            loop = runtime.DetectorRuntime(source=0, aoi_file="", show_window=False)
            publisher = PlateMqttPublisher.__new__(PlateMqttPublisher)
            publisher.plates, publisher.topic = {}, "t"
            publisher._publish = lambda _topic, payload: sent.append(payload)
            loop.mqtt = publisher
            for index in range(1, 4):
                frame = runtime.FrameResult(index, self.image, self.image, self.image, self.image)
                loop._infer(frame)
        self.assertEqual([item["dish_name"] for item in frame.instances], ["鮭魚"])
        self.assertEqual([(p["event"], p["dish"]) for p in sent],
                         [("entry", "unknown"), ("update", "d001")])

    def test_food_goes_to_the_plate_it_overlaps(self):
        foods = assign_food(self.plates, [square(170, 30, 40)], self.image.shape)
        self.assertEqual(int(foods[0].sum()), 0)
        self.assertGreater(int(foods[1].sum()), 1500)

    def test_plate_only_model_uses_the_hole_in_the_plate(self):
        notched = np.array(
            [[0, 0], [100, 0], [100, 100], [70, 100], [70, 40], [30, 40],
             [30, 100], [0, 100]], np.int32,
        )
        food = assign_food([{"polygon": notched}], [], self.image.shape)[0]
        self.assertGreater(int(food.sum()), 1500)

    def test_crop_hides_everything_but_food(self):
        mask = np.zeros((200, 300), np.uint8)
        mask[50:70, 50:90] = 1
        crop, _sharpness = food_crop(self.image, mask)
        self.assertEqual(crop.shape, (224, 224, 3))
        self.assertTrue((crop[0] == 128).all())
        self.assertIsNone(food_crop(self.image, np.zeros_like(mask)))

    def run_votes(self, answers):
        dishes = recognizer(answers)
        for _ in answers:
            items = [dict(self.plates[0])]
            dishes.annotate(items, [square(40, 40, 40)], self.image)
        return items[0]["stable_dish"]

    def test_weak_single_or_conflicting_evidence_stays_unknown(self):
        self.assertEqual(self.run_votes([("d001", 0.99)]), UNKNOWN_DISH)
        self.assertEqual(self.run_votes([("d001", 0.6)] * 5), UNKNOWN_DISH)
        self.assertEqual(
            self.run_votes([("d001", 0.99), ("d002", 0.99)] * 2), UNKNOWN_DISH
        )
        self.assertEqual(self.run_votes([("d001", 0.99)] * 2), "d001")

    def test_frame_limit_does_not_starve_plates(self):
        dishes = recognizer([("d001", 0.99)] * 9, max_per_frame=1)
        foods = [square(40, 40, 40), square(180, 40, 40)]
        for _ in range(4):
            items = [dict(plate) for plate in self.plates]
            dishes.annotate(items, foods, self.image)
        self.assertEqual([i["stable_dish"] for i in items], ["d001", "d001"])

    def test_classifier_failure_keeps_the_plate(self):
        dishes = recognizer([])
        items = [dict(self.plates[0])]
        dishes.annotate(items, [square(40, 40, 40)], self.image)
        self.assertEqual(items[0]["stable_dish"], UNKNOWN_DISH)

    def test_mqtt_has_dish_only_when_recognition_is_on(self):
        publisher = PlateMqttPublisher.__new__(PlateMqttPublisher)
        publisher._connected, publisher.plates = False, {}
        publisher.topic = "t"
        sent = []
        publisher._publish = lambda _topic, payload: sent.append(payload)
        plate = {
            "persistent_plate_id": 1, "tracking_stage": "entered",
            "stable_color": "red", "xyxy": [0, 90, 10, 100],
        }
        publisher.observe([plate], (200, 300))
        plate.update(
            persistent_plate_id=2, stable_dish="d001", dish_name="鮭魚"
        )
        publisher.observe([plate], (200, 300))
        # A restarted track must not erase what was already recognized.
        plate.update(stable_dish="unknown", dish_name="unknown")
        publisher.observe([plate], (200, 300))
        self.assertNotIn("dish", sent[0])
        self.assertEqual((sent[1]["dish"], sent[1]["dish_name"]), ("d001", "鮭魚"))
        self.assertEqual(publisher.plates[2].dish, "d001")

    def test_mqtt_sends_one_update_when_the_dish_becomes_known(self):
        publisher = PlateMqttPublisher.__new__(PlateMqttPublisher)
        publisher._connected, publisher.plates = False, {}
        publisher.topic = "t"
        sent = []
        publisher._publish = lambda _topic, payload: sent.append(payload)
        plate = {
            "persistent_plate_id": 1, "tracking_stage": "entered",
            "stable_color": "red", "xyxy": [0, 90, 10, 100],
        }
        for color, dish in (
            ("red", "unknown"), ("white", "d001"), ("white", "d001"),
            ("white", "unknown"), ("white", "d001"), ("white", "d002"),
        ):
            plate.update(stable_color=color, stable_dish=dish, dish_name=dish)
            publisher.observe([plate], (200, 300))
        self.assertEqual(
            [(p["event"], p["class"], p["dish"]) for p in sent],
            [("entry", "red", "unknown"), ("update", "red", "d001"),
             ("update", "red", "d002")],
        )


if __name__ == "__main__":
    unittest.main()
