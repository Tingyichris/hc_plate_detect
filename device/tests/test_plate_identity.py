"""Persistent plate identity and stage tracking used by the MQTT publisher."""

from __future__ import annotations

import unittest

from plate_detector.plate_identity import PlateIdentityTracker

SHAPE = (480, 640, 3)


def instance(tracker_id, center_y, color="orange"):
    return {"tracker_id": tracker_id, "xyxy": [100, center_y - 20, 140, center_y + 20], "stable_color": color}


class PlateIdentityTest(unittest.TestCase):
    def setUp(self):
        self.clock = [0.0]
        self.tracker = PlateIdentityTracker()
        self.tracker._now = lambda: self.clock[0]

    def step(self, *instances):
        self.clock[0] += 0.1
        items = list(instances)
        self.tracker.update(items, SHAPE)
        return items

    def test_stages_follow_entry_count_and_exit_lines(self):
        stages = [self.step(instance(1, y))[0]["tracking_stage"] for y in (460, 380, 200, 50)]
        self.assertEqual(stages, ["approaching", "entered", "counted", "exit_candidate"])

    def test_new_tracker_id_near_lost_plate_reuses_persistent_id(self):
        first = self.step(instance(1, 400))[0]
        second = self.step(instance(7, 395))[0]
        self.assertEqual(first["persistent_plate_id"], second["persistent_plate_id"])
        self.assertEqual(self.tracker.states[first["persistent_plate_id"]].reappearances, 1)

    def test_reconnects_a_plate_that_moved_forward_while_its_tracker_id_changed(self):
        # Live cameras run at ~3 fps and a plate advances ~0.04 of the frame per inference,
        # so after a missed frame it is ~0.08 closer to EXIT (smaller y) than last seen.
        first = self.step(instance(1, 400))[0]
        self.step()
        second = self.step(instance(7, 362))[0]
        self.assertEqual(first["persistent_plate_id"], second["persistent_plate_id"])

    def test_does_not_reconnect_a_detection_behind_the_lost_plate(self):
        first = self.step(instance(1, 300))[0]
        self.step()
        second = self.step(instance(7, 330))[0]
        self.assertNotEqual(first["persistent_plate_id"], second["persistent_plate_id"])

    def test_new_detection_cannot_claim_plate_still_visible_under_its_tracker(self):
        first = self.step(instance(1, 400))[0]
        new, known = self.step(instance(7, 388), instance(1, 395))
        self.assertEqual(known["persistent_plate_id"], first["persistent_plate_id"])
        self.assertNotEqual(new["persistent_plate_id"], known["persistent_plate_id"])

    def test_plate_crossing_exit_with_a_new_tracker_id_stays_the_same_plate(self):
        # EXIT is at 0.35 of the frame height (y ~168 of 480).
        first = self.step(instance(1, 300))[0]
        self.step(instance(1, 200))
        crossed = self.step(instance(9, 160))[0]
        self.assertEqual(crossed.get("persistent_plate_id"), first["persistent_plate_id"])
        self.assertEqual(crossed["tracking_stage"], "exit_candidate")

    def test_new_detection_past_exit_does_not_start_a_plate(self):
        late = self.step(instance(1, 100))[0]
        self.assertTrue(late.get("ignore_after_exit"))
        self.assertEqual(self.tracker.states, {})

    def test_finished_plate_is_never_revived(self):
        item = self.step(instance(1, 400))[0]
        self.tracker.finalize_disappearance(item["persistent_plate_id"], "exit")
        later = self.step(instance(1, 390))[0]
        self.assertTrue(later.get("ignore_after_exit"))
        self.assertNotIn("persistent_plate_id", later)


if __name__ == "__main__":
    unittest.main()
