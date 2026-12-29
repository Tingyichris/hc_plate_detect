"""Recognize which dish is on each tracked plate.

The model and menu are trained in the AI_train project and installed by its
``promote.py``. The crop must stay identical to ``food_crop`` in
``AI_train/pipeline/dish.py``: the classifier only ever saw food on flat gray.
Inference uses OpenCV DNN, so the Raspberry Pi needs no extra packages.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

UNKNOWN_DISH = "unknown"
CROP_SIZE = 224
MIN_FOOD_PIXELS = 300
MIN_FOOD_OVERLAP = 0.30


def _fill(shape, polygons):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 1)
    return mask


def _hull_mask(shape, polygon):
    return _fill(shape, [cv2.convexHull(np.asarray(polygon, dtype=np.int32))])


def assign_food(instances, food_polygons, shape):
    """Return one food mask per plate, giving each food to its best plate."""
    hulls = [_hull_mask(shape, item["polygon"]) for item in instances]
    foods = [np.zeros(shape[:2], dtype=np.uint8) for _ in instances]
    for polygon in food_polygons:
        food = _fill(shape, [polygon])
        area = int(food.sum())
        overlaps = [int((food & hull).sum()) for hull in hulls]
        if not area or not overlaps:
            continue
        best = int(np.argmax(overlaps))
        if overlaps[best] / area >= MIN_FOOD_OVERLAP:
            foods[best] |= food
    for index, item in enumerate(instances):
        if not foods[index].any():
            # Plate-only models leave a hole where the food covers the plate.
            hole = hulls[index] & (1 - _fill(shape, [item["polygon"]]))
            foods[index] = cv2.morphologyEx(
                hole, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8)
            )
    return foods


def food_crop(image, food_mask):
    """Return (224x224 crop, sharpness), or None when the food is too small."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(food_mask)
    if count < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.nonzero(areas >= 0.15 * areas.max())[0]
    mask = np.isin(labels, keep).astype(np.uint8)
    if mask.sum() < MIN_FOOD_PIXELS:
        return None
    x, y, width, height = cv2.boundingRect(mask)
    if width < 16 or height < 16:
        return None
    crop = image[y:y + height, x:x + width].copy()
    inside = mask[y:y + height, x:x + width] > 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F)[inside].var())
    crop[~inside] = 128
    side = max(width, height)
    square = np.full((side, side, 3), 128, dtype=np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top:top + height, left:left + width] = crop
    square = cv2.resize(
        square, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA
    )
    return square, sharpness


class DishRecognizer:
    """Classify a few plates per frame and vote per tracker."""

    def __init__(self, model_file, menu_file, confidence=0.90, min_sharpness=30.0,
                 min_votes=2, history=7, every_n=3, max_per_frame=2):
        # Read through Python because cv2 cannot open non-ASCII Windows paths.
        model = Path(model_file).read_bytes()
        menu = json.loads(Path(menu_file).read_text(encoding="utf-8"))
        self.class_ids = [str(value) for value in menu["classes"]]
        self.names = {str(k): str(v) for k, v in menu.get("dishes", {}).items()}
        self.model_version = hashlib.sha256(model).hexdigest()[:12]
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(model, dtype=np.uint8))
        self.confidence = float(confidence)
        self.min_sharpness = float(min_sharpness)
        self.min_votes = int(min_votes)
        self.history = int(history)
        self.every_n = int(every_n)
        self.max_per_frame = int(max_per_frame)
        self.last_error = ""
        self.reset()

    @classmethod
    def from_settings(cls, const):
        """Return a recognizer, or None (with a message) when unavailable."""
        if not const.DISH_ENABLED:
            return None
        model = const.project_path(const.DISH_MODEL_FILE)
        menu = const.project_path(const.DISH_MENU_FILE)
        if not model.exists() or not menu.exists():
            print(f"Dish recognition off: model not installed ({model})")
            return None
        try:
            recognizer = cls(
                model, menu, const.DISH_CONFIDENCE, const.DISH_MIN_SHARPNESS
            )
        except Exception as error:  # Plate detection must still start.
            print("Dish recognition off:", repr(error))
            return None
        print(f"Dish recognition on: {len(recognizer.class_ids)} dishes, "
              f"model={recognizer.model_version}")
        return recognizer

    def reset(self):
        self.frame = 0
        self.tracks = {}

    def name(self, dish):
        return self.names.get(dish, dish)

    def metadata(self):
        return {
            "model_version": self.model_version,
            "confidence_threshold": self.confidence,
            "min_sharpness": self.min_sharpness,
            "min_votes": self.min_votes,
            "dishes": self.names,
        }

    def classify(self, crop):
        self.net.setInput(cv2.dnn.blobFromImage(
            crop, 1.0 / 255.0, (CROP_SIZE, CROP_SIZE), swapRB=True
        ))
        scores = self.net.forward().ravel()
        if len(scores) != len(self.class_ids):
            raise ValueError("Dish model and menu have different class counts")
        best = int(np.argmax(scores))
        return self.class_ids[best], float(scores[best])

    def _stable(self, votes):
        """A dish needs min_votes and a strict majority of recent evidence."""
        known = Counter(dish for dish, score in votes if score >= self.confidence)
        if not known:
            return UNKNOWN_DISH
        dish, count = known.most_common(1)[0]
        if count < self.min_votes or count * 2 <= len(votes):
            return UNKNOWN_DISH
        return dish

    def annotate(self, instances, food_polygons, image):
        """Add raw and voted dish fields to every instance in place."""
        self.frame += 1
        for item in instances:
            track = self.tracks.setdefault(
                item["tracker_id"],
                {"votes": deque(maxlen=self.history), "tried": -self.every_n},
            )
            track["seen"] = self.frame
            item.update(current_dish="", current_dish_confidence=None)
        self.tracks = {
            key: value for key, value in self.tracks.items()
            if self.frame - value["seen"] <= 300
        }
        try:
            self._observe(instances, food_polygons, image)
            self.last_error = ""
        except Exception as error:  # Never lose plates because of dishes.
            if repr(error) != self.last_error:
                print("Dish recognition error:", repr(error))
            self.last_error = repr(error)
        for item in instances:
            dish = self._stable(self.tracks[item["tracker_id"]]["votes"])
            item["stable_dish"] = dish
            item["dish_name"] = self.name(dish)

    def _observe(self, instances, food_polygons, image):
        due = [
            index for index, item in enumerate(instances)
            if self.frame - self.tracks[item["tracker_id"]]["tried"] >= self.every_n
        ]
        if not due:
            return
        # Oldest attempt first, so a busy belt cannot starve any plate.
        due.sort(key=lambda i: self.tracks[instances[i]["tracker_id"]]["tried"])
        foods = assign_food(instances, food_polygons, image.shape)
        for index in due[:self.max_per_frame]:
            item = instances[index]
            track = self.tracks[item["tracker_id"]]
            track["tried"] = self.frame
            result = food_crop(image, foods[index])
            if result is None or result[1] < self.min_sharpness:
                continue
            dish, score = self.classify(result[0])
            track["votes"].append((dish, score))
            item["current_dish"] = dish
            item["current_dish_confidence"] = round(score, 5)
