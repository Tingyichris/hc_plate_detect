"""Plate observation and terminal-event publishing."""

import json
import time
from dataclasses import dataclass

from . import constants as const
from .dish import UNKNOWN_DISH

PLATE_COLOR_CODES = {
    "red": "#e0564c", "orange": "#f28c28", "yellow": "#f2cf3a", "green": "#4cae7a",
    "light_green": "#88d66c", "white": "#f2f2f2", "gray": "#808080",
    "blue": "#3b74d1", "light_blue": "#7cc4e8", "purple": "#8e5bb5", "pink": "#ee9ab5",
    "brown": "#8a5a3b", "black": "#2f333d", "unknown": "#8892a6",
}

@dataclass
class PlateLifecycle:
    plate_class: str
    plate_color: str
    last_seen: float
    last_progress: float
    moving_toward_exit: bool = False
    exit_candidate: bool = False
    first_seen: float = 0.0
    first_progress: float = 0.0
    entry_class: str = ""
    entry_color: str = ""
    dish: str | None = None  # None = dish recognition is off
    dish_name: str = ""

    def learn_dish(self, dish, dish_name) -> bool:
        """Keep the last recognized dish; return True when it became known or changed."""
        if dish is None or (dish == UNKNOWN_DISH and self.dish is not None):
            return False
        changed = dish not in (UNKNOWN_DISH, self.dish)
        self.dish, self.dish_name = str(dish), str(dish_name)
        return changed

    def dish_details(self) -> dict:
        """Payload fields; omitted entirely while dish recognition is off."""
        return {} if self.dish is None else {"dish": self.dish, "dish_name": self.dish_name}


class PlateLifecyclePublishing:
    @staticmethod
    def _progress(instance, frame_shape):
        _x1, y1, _x2, y2 = (float(value) for value in instance["xyxy"])
        return ((y1 + y2) / 2.0) / max(1.0, float(frame_shape[0] - 1))

    def _publish_event(self, event, plate_id, plate_class, plate_color, **details):
        payload = {
            "event": event,
            "plate_id": int(plate_id),
            "class": str(plate_class),
            "color": str(plate_color),
            **details,
        }
        self._publish(self.topic, payload)

    def observe(self, instances, frame_shape):
        now = time.monotonic()
        emitted = []

        visible = set()
        for instance in instances:
            plate_id = instance.get("persistent_plate_id")
            stage = instance.get("tracking_stage", "approaching")
            if plate_id is None or stage == "approaching" or instance.get("ignore_after_exit"):
                continue
            plate_id = int(plate_id)
            visible.add(plate_id)
            plate_class = str(instance.get("stable_color", "unknown"))
            plate_color = PLATE_COLOR_CODES.get(
                plate_class.lower(), PLATE_COLOR_CODES["unknown"]
            )
            dish = instance.get("stable_dish")
            dish_name = instance.get("dish_name", "")
            progress = self._progress(instance, frame_shape)
            state = self.plates.get(plate_id)

            if state is None:
                state = PlateLifecycle(
                    plate_class, plate_color, now, progress,
                    first_seen=now, first_progress=progress,
                    entry_class=plate_class, entry_color=plate_color,
                )
                state.learn_dish(dish, dish_name)
                self.plates[plate_id] = state
                self._publish_event(
                    "entry", plate_id, plate_class, plate_color, **state.dish_details()
                )
                emitted.append(("entry", plate_id, plate_class))
            else:
                state.moving_toward_exit = progress <= state.last_progress + 0.01
                state.plate_class = plate_class
                state.plate_color = plate_color
                state.last_seen = now
                state.last_progress = progress
                if state.learn_dish(dish, dish_name):
                    # Repeat the entry color: a dish update must never change the color
                    # that fusion matches and bills by.
                    self._publish_event(
                        "update", plate_id, state.entry_class, state.entry_color,
                        **state.dish_details(),
                    )
                    emitted.append(("update", plate_id, state.entry_class))

            if stage == "exit_candidate" or (
                progress <= float(const.MQTT_EXIT_APPROACH_RATIO)
                and state.moving_toward_exit
            ):
                state.exit_candidate = True

        confirm_seconds = float(const.MQTT_DISAPPEAR_CONFIRM_SECONDS)
        for plate_id, state in list(self.plates.items()):
            if plate_id in visible:
                continue
            missing_seconds = now - state.last_seen
            if missing_seconds < confirm_seconds:
                continue
            event = "exit" if state.exit_candidate else "track_lost"
            details = {} if state.exit_candidate else {
                "reason": "reconnect_timeout",
                "missing_seconds": round(missing_seconds, 3),
                "last_progress": round(state.last_progress, 3),
                "last_seen_at": time.time() - missing_seconds,
            }
            # Diagnostic: where each plate was first and last seen (0 = EXIT edge, 1 = ENTRY).
            print("Lifecycle end:", json.dumps({
                "topic": self.topic, "event": event, "plate_id": plate_id,
                "class": state.plate_class,
                "first_progress": round(state.first_progress, 3),
                "last_progress": round(state.last_progress, 3),
                "visible_s": round(state.last_seen - state.first_seen, 2),
                **details,
            }, separators=(",", ":")), flush=True)
            self._publish_event(
                event, plate_id, state.plate_class, state.plate_color,
                **details, **state.dish_details(),
            )
            emitted.append((event, plate_id, state.plate_class))
            del self.plates[plate_id]
        return emitted
