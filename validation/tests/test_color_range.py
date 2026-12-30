"""Color-range tool: boxing a plate must return the hue range of its rim."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

import validation  # noqa: F401  (puts the device package on sys.path)
from plate_detector import settings as detector
from validation.tools import color_range as tool

BOX = (30, 60, 140, 80)


def frame(hue, lightness=140, saturation=200, food=None):
    hls = np.full((200, 200, 3), (0, 60, 0), np.uint8)
    cv2.fillPoly(hls, [tool.ellipse(BOX)], (hue, lightness, saturation))
    if food is not None:
        cv2.fillPoly(hls, [tool.ellipse(BOX, 0.7)], (food, 140, 200))
    return cv2.cvtColor(hls, cv2.COLOR_HLS2BGR)


class ColorRangeTest(unittest.TestCase):
    def test_red_range_wraps_around_zero(self):
        self.assertEqual(tool.hue_range([176, 178, 0, 2, 4] * 20), (0, [(0, 4), (176, 179)]))
        for hue in range(1, 179):
            self.assertEqual(tool.hue_range([hue] * 20), (hue, [(hue, hue)]))

    def test_box_around_an_unknown_plate_gives_its_range_despite_food(self):
        before = dict(detector.HLS_HUE_RANGES)
        for hue, name in ((110, "blue"), (60, "green"), (150, "purple"), (165, "red")):
            result = tool.measure(frame(hue, food=20), BOX)
            # The detector raises contrast before classifying, which shifts hue slightly.
            seen = tool.preprocess_aoi_for_inference(frame(hue))[100, 100]
            expected = int(cv2.cvtColor(seen[None, None], cv2.COLOR_BGR2HLS)[0, 0, 0])
            self.assertLessEqual(abs(result["hue"] - expected), 1)
            self.assertEqual((result["name"], result["overlaps"]), (name, []))
            self.assertTrue(result["recognized"])
        self.assertEqual(detector.HLS_HUE_RANGES, before)

    def test_red_rounded_up_to_180_is_accepted(self):
        for blue in range(0, 6):
            image = np.full((200, 200, 3), (blue, 0, 250), np.uint8)
            self.assertIsNotNone(tool.measure(image, BOX))

    def test_known_white_and_dark_plates(self):
        self.assertEqual(tool.measure(frame(20), BOX)["overlaps"], ["yellow"])
        self.assertFalse(tool.measure(frame(0, 220, 0), BOX)["colored"])
        self.assertIsNone(tool.measure(np.zeros((200, 200, 3), np.uint8), BOX))

    def test_dragging_freezes_measures_and_space_resumes(self):
        picker = tool.Picker()
        picker.on_mouse(cv2.EVENT_LBUTTONDOWN, 5, 5)
        picker.frame = frame(110)
        picker.on_mouse(cv2.EVENT_LBUTTONDOWN, 170, 140)  # any drag direction
        self.assertTrue(picker.frozen)
        picker.on_mouse(cv2.EVENT_LBUTTONUP, 30, 60)
        self.assertEqual((picker.box, picker.result["name"]), (BOX, "blue"))
        self.assertEqual(picker.view().shape, picker.frame.shape)
        picker.resume()
        self.assertFalse(picker.frozen or picker.measured)
        picker.on_mouse(cv2.EVENT_LBUTTONDOWN, 5, 5)
        picker.on_mouse(cv2.EVENT_LBUTTONUP, 6, 6)  # a click is not a box
        self.assertFalse(picker.measured)


if __name__ == "__main__":
    unittest.main()
