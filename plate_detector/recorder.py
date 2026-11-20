"""Structured accuracy logging for the live bbox plate detector.

The recorder deliberately keeps raw observations as CSV as well as producing a
session summary.  Ground-truth add/remove events are entered by the operator;
latency cannot be measured reliably from model output alone.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .recorder_output import RecorderOutputMixin
from .recorder_schema import CSV_FIELDS, EXPECTED_SEQUENCE
ENTRY_LINE_RATIO = 0.85
COUNTING_LINE_RATIO = 0.55
EXIT_LINE_RATIO = 0.15


@dataclass
class PlateState:
    plate_id: int
    tracker_ids: set[int] = field(default_factory=set)
    first_seen: float = 0.0
    last_seen: float = 0.0
    last_box: tuple[float, float, float, float] | None = None
    last_color: str = "unknown"
    observations: int = 0
    disappearances: int = 0
    reappearances: int = 0
    color_switches: int = 0
    duplicate_frames: int = 0
    last_progress: float | None = None
    batch_id: int | None = None
    sequence: int | None = None
    expected_color: str = ""
    stage: str = "approaching"
    entry_time: float | None = None
    entry_color: str = ""
    count_time: float | None = None
    count_color: str = ""
    exit_time: float | None = None
    exit_color: str = ""
    exit_candidate: bool = False
    caught_time: float | None = None


class BBoxAccuracyRecorder(RecorderOutputMixin):
    """Record detections and derive identity, timing, duplicate and heat metrics."""

    def __init__(self, root="outputs/bbox_accuracy", reconnect_seconds=2.0):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.directory = Path(root) / stamp
        self.directory.mkdir(parents=True, exist_ok=True)
        self.started = time.perf_counter()
        self.reconnect_seconds = reconnect_seconds
        self.inference_index = 0
        self.next_plate_id = 1
        self.states: dict[int, PlateState] = {}
        self.tracker_to_plate: dict[int, int] = {}
        self.visible_last: set[int] = set()
        self.rows: list[dict] = []
        self.frame_rows: list[dict] = []
        self.events: list[dict] = []
        self.crossing_events: list[dict] = []
        self.batches: dict[int, dict] = {}
        self.active_batch_id = 0
        self.manual_open: list[dict] = []
        self.frame_shape = None
        self.error_points: list[tuple[int, int, float]] = []
        self.finalized = False
        self.start_batch()

    def _now(self):
        return time.perf_counter() - self.started

    @staticmethod
    def _center(box):
        return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

    @staticmethod
    def _match_score(first, second):
        ax, ay = BBoxAccuracyRecorder._center(first)
        bx, by = BBoxAccuracyRecorder._center(second)
        scale = max(20.0, math.hypot(second[2] - second[0], second[3] - second[1]))
        return math.hypot(ax - bx, ay - by) / scale

    def _plate_for(self, tracker_id, box, now):
        if tracker_id in self.tracker_to_plate:
            return self.tracker_to_plate[tracker_id], False
        candidates = []
        for plate_id, state in self.states.items():
            # EXIT is the terminal boundary.  A detection above it must never
            # revive a plate whose result has already been finalized.
            if state.exit_time is not None or state.caught_time is not None:
                continue
            gap = now - state.last_seen
            if state.last_box is None or gap <= 0 or gap > self.reconnect_seconds:
                continue
            score = self._match_score(box, state.last_box)
            if score <= 1.5:
                candidates.append((score, plate_id))
        if candidates:
            plate_id = min(candidates)[1]
            self.states[plate_id].reappearances += 1
            reappeared = True
        else:
            plate_id = self.next_plate_id
            self.next_plate_id += 1
            self.states[plate_id] = PlateState(plate_id=plate_id, first_seen=now)
            reappeared = False
        self.tracker_to_plate[tracker_id] = plate_id
        return plate_id, reappeared

    @staticmethod
    def _duplicate_counts(instances):
        counts = [0] * len(instances)
        for i, left in enumerate(instances):
            a = left["xyxy"]
            for j in range(i + 1, len(instances)):
                b = instances[j]["xyxy"]
                ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
                intersection = ix * iy
                smaller = min(max(1.0, (a[2]-a[0])*(a[3]-a[1])),
                              max(1.0, (b[2]-b[0])*(b[3]-b[1])))
                if intersection / smaller >= 0.45:
                    counts[i] += 1
                    counts[j] += 1
        return counts

    def start_batch(self):
        now = self._now()
        if self.active_batch_id in self.batches:
            self.batches[self.active_batch_id]["closed_s"] = round(now, 4)
        self.active_batch_id += 1
        self.batches[self.active_batch_id] = {
            "batch_id": self.active_batch_id,
            "started_s": round(now, 4),
            "closed_s": "",
            "entry_ids": [],
            "exit_ids": [],
        }
        print(
            f"Started batch {self.active_batch_id}: "
            "expected red -> light_green -> orange"
        )

    @staticmethod
    def _crossed(previous, current, threshold):
        if previous is None:
            return current <= threshold
        return previous > threshold >= current

    def _record_crossing(self, state, line, color, now, progress):
        event = {
            "type": "line_crossing",
            "line": line,
            "time_s": round(now, 4),
            "plate_id": state.plate_id,
            "batch_id": state.batch_id or "",
            "sequence": state.sequence or "",
            "expected_color": state.expected_color,
            "predicted_color": color,
            "correct": (
                int(color == state.expected_color)
                if state.expected_color
                else ""
            ),
            "progress": round(progress, 4),
        }
        self.crossing_events.append(event)

    def _update_line_crossings(self, state, color, now, progress):
        previous = state.last_progress

        if state.entry_time is None and self._crossed(
            previous,
            progress,
            ENTRY_LINE_RATIO,
        ):
            batch = self.batches[self.active_batch_id]
            sequence = len(batch["entry_ids"]) + 1
            state.batch_id = self.active_batch_id
            state.sequence = sequence
            state.expected_color = (
                EXPECTED_SEQUENCE[sequence - 1]
                if sequence <= len(EXPECTED_SEQUENCE)
                else ""
            )
            state.entry_time = now
            state.entry_color = color
            state.stage = "entered"
            batch["entry_ids"].append(state.plate_id)
            self._record_crossing(state, "entry", color, now, progress)

        if state.entry_time is not None and state.count_time is None and self._crossed(
            previous,
            progress,
            COUNTING_LINE_RATIO,
        ):
            state.count_time = now
            state.count_color = color
            state.stage = "counted"
            self._record_crossing(state, "count", color, now, progress)

        if state.entry_time is not None and state.exit_time is None and self._crossed(
            previous,
            progress,
            EXIT_LINE_RATIO,
        ):
            state.exit_candidate = True
            state.stage = "exit_candidate"

        state.last_progress = progress

    def finalize_disappearance(self, plate_id, event):
        state = self.states.get(int(plate_id))
        if state is None or event not in {"exit", "catch"}:
            return
        now = self._now()
        state.stage = "exited" if event == "exit" else "caught"
        if event == "catch":
            state.caught_time = now
        if event == "exit" and state.exit_time is None:
            state.exit_time = now
            state.exit_color = state.last_color
            batch = self.batches.get(state.batch_id)
            if batch is not None and state.plate_id not in batch["exit_ids"]:
                batch["exit_ids"].append(state.plate_id)
            self._record_crossing(
                state, "exit", state.last_color, now, state.last_progress or 0.0
            )

    def display_lines(self):
        batch = self.batches[self.active_batch_id]
        entry_ids = batch["entry_ids"]
        exit_ids = batch["exit_ids"]
        return [
            (
                f"batch={self.active_batch_id} "
                f"entry={len(entry_ids)}/3 exit={len(exit_ids)}/3"
            ),
            "expected=R > LG > O | B=next batch",
        ]

    def record(self, frame_index, inference_ms, instances, frame_shape):
        now = self._now()
        self.inference_index += 1
        self.frame_shape = tuple(frame_shape[:2])
        active_instances = []
        for item in instances:
            tracker_id = int(item["tracker_id"])
            box = tuple(float(value) for value in item["xyxy"])
            _cx, cy = self._center(box)
            progress = cy / max(1.0, float(frame_shape[0] - 1))
            mapped_plate_id = self.tracker_to_plate.get(tracker_id)
            mapped_state = self.states.get(mapped_plate_id)

            # Do not evaluate anything after EXIT.  Keep the first crossing
            # observation so it can finalize the plate, but discard later
            # observations and detections that first appear above EXIT.
            if mapped_state is not None and (
                mapped_state.exit_time is not None
                or mapped_state.caught_time is not None
            ):
                item["ignore_after_exit"] = True
                continue
            if mapped_plate_id is None and progress <= EXIT_LINE_RATIO:
                item["ignore_after_exit"] = True
                continue
            active_instances.append(item)

        duplicate_counts = self._duplicate_counts(active_instances)
        frame_colors = Counter(
            item.get("stable_color", "unknown") for item in active_instances
        )
        self.frame_rows.append({
            "session_s": round(now, 4), "frame_index": frame_index,
            "inference_index": self.inference_index, "inference_ms": round(inference_ms, 3),
            "plate_count": len(active_instances), "red_count": frame_colors["red"],
            "light_green_count": frame_colors["light_green"],
            "orange_count": frame_colors["orange"],
            "unknown_count": frame_colors["unknown"], "duplicate_pair_count": sum(duplicate_counts) // 2,
        })
        visible = set()
        for index, item in enumerate(active_instances):
            tracker_id = int(item["tracker_id"])
            box = tuple(float(value) for value in item["xyxy"])
            color = item.get("stable_color", "unknown")
            plate_id, reappeared = self._plate_for(tracker_id, box, now)
            state = self.states[plate_id]
            switched = state.observations > 0 and color != "unknown" and state.last_color != "unknown" and color != state.last_color
            state.tracker_ids.add(tracker_id)
            state.last_seen = now
            state.last_box = box
            state.observations += 1
            state.color_switches += int(switched)
            state.duplicate_frames += int(duplicate_counts[index] > 0)
            if color != "unknown":
                state.last_color = color
            visible.add(plate_id)
            cx, cy = self._center(box)
            progress = cy / max(1.0, float(frame_shape[0] - 1))
            self._update_line_crossings(
                state,
                color,
                now,
                progress,
            )
            if state.exit_time is not None:
                item["ignore_after_exit"] = True
            row = dict.fromkeys(CSV_FIELDS, "")
            row.update({
                "session_s": round(now, 4), "frame_index": frame_index,
                "inference_index": self.inference_index, "inference_ms": round(inference_ms, 3),
                "tracker_id": tracker_id, "plate_id": plate_id,
                "confidence": round(float(item.get("confidence", 0)), 5),
                "current_color": item.get("current_color", "unknown"), "stable_color": color,
                "x1": round(box[0], 2), "y1": round(box[1], 2), "x2": round(box[2], 2), "y2": round(box[3], 2),
                "center_x": round(cx, 2), "center_y": round(cy, 2),
                "width": round(box[2]-box[0], 2), "height": round(box[3]-box[1], 2),
                "duplicate_count": duplicate_counts[index], "is_reappearance": int(reappeared),
                "color_switched": int(switched),
                "progress": round(progress, 4),
                "batch_id": state.batch_id or "",
                "sequence": state.sequence or "",
                "expected_color": state.expected_color,
                "stage": state.stage,
            })
            self.rows.append(row)
            item["persistent_plate_id"] = plate_id
            item["batch_id"] = state.batch_id
            item["sequence"] = state.sequence
            item["expected_color"] = state.expected_color
            item["tracking_stage"] = state.stage
            if duplicate_counts[index] or switched or reappeared:
                self.error_points.append((int(cx), int(cy), 1.0 + duplicate_counts[index]))
        for plate_id in self.visible_last - visible:
            self.states[plate_id].disappearances += 1
        self.visible_last = visible
        self._pair_manual_events(now, visible)

    def mark_add(self, color):
        event = {"type": "ground_truth_add", "color": color, "time_s": round(self._now(), 4), "matched_plate_id": "", "latency_ms": ""}
        self.events.append(event)
        self.manual_open.append(event)
        print(f"Marked ADD {color}")

    def mark_remove(self):
        now = self._now()
        open_items = [item for item in self.manual_open if not item.get("removed")]
        target = open_items[0] if open_items else None
        event = {"type": "ground_truth_remove", "color": target["color"] if target else "unknown", "time_s": round(now, 4), "matched_plate_id": target.get("matched_plate_id", "") if target else "", "latency_ms": ""}
        self.events.append(event)
        if target:
            target["removed"] = now
            target["remove_event"] = event
        print("Marked REMOVE")

    def _pair_manual_events(self, now, visible):
        for event in self.manual_open:
            if not event["matched_plate_id"]:
                candidates = [pid for pid in visible if self.states[pid].last_color == event["color"] and self.states[pid].first_seen >= event["time_s"] - 0.25]
                if candidates:
                    pid = min(candidates, key=lambda value: self.states[value].first_seen)
                    event["matched_plate_id"] = pid
                    event["latency_ms"] = round(max(0, self.states[pid].first_seen - event["time_s"]) * 1000, 2)
            remove_event = event.get("remove_event")
            pid = event.get("matched_plate_id")
            if remove_event and pid and not remove_event["latency_ms"] and pid not in visible:
                remove_event["latency_ms"] = round(max(0, now - remove_event["time_s"]) * 1000, 2)

