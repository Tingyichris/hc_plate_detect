"""Per-store plate colors, made by AI_train (算盤子顏色) and installed with ``import_colors.py``.

``{"colors": {"blue": {"hue_ranges": [[106, 118]], "lab_center": [120, 90]}}}``
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path

LOGGER = logging.getLogger(__name__)
RESERVED = {"white", "gray", "black", "unknown"}  # decided by lightness, not by hue


def parse_store_colors(data) -> dict:
    """Return ``{name: (ranges, center)}``; raise ValueError when anything is malformed."""
    colors = {}
    for name, item in data["colors"].items():
        ranges = [(int(start), int(end)) for start, end in item["hue_ranges"]]
        center = tuple(float(value) for value in item["lab_center"])
        if not name or name in RESERVED or not ranges or len(center) != 2:
            raise ValueError(f"invalid color {name!r}")
        if any(not 0 <= start <= end <= 179 for start, end in ranges):
            raise ValueError(f"invalid hue range for {name!r}")
        colors[name] = (ranges, center)
    if not colors:
        raise ValueError("no colors")
    return colors


def load_store_colors(path) -> dict:
    """Store colors, or ``{}`` for the built-in ones when the file is absent or broken."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return parse_store_colors(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        LOGGER.error("Ignoring %s, using built-in plate colors: %s", path, error)
        return {}


def _replace(target: Path, text: str) -> None:
    temporary = target.with_suffix(".tmp")  # the detector never sees a half-written file
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, target)


def _backups(target: Path) -> list[Path]:
    return sorted((target.parent / "plate_colors_backup").glob("*.json"))


def install_store_colors(source, target) -> dict:
    """Validate ``source``, back up the current file, and use the new one."""
    target = Path(target)
    text = Path(source).read_text(encoding="utf-8-sig")
    data = json.loads(text)
    parse_store_colors(data)
    backup = target.parent / "plate_colors_backup" / f"{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    backup.parent.mkdir(parents=True, exist_ok=True)
    # An empty object means "the built-in colors were in use".
    backup.write_text(target.read_text(encoding="utf-8") if target.exists() else "{}", encoding="utf-8")
    _replace(target, text)
    return data


def restore_store_colors(target) -> bool:
    """Undo the last import; return False when there is nothing to undo."""
    target = Path(target)
    backups = _backups(target)
    if not backups:
        return False
    text = backups[-1].read_text(encoding="utf-8")
    if text.strip() == "{}":
        target.unlink(missing_ok=True)
    else:
        _replace(target, text)
    backups[-1].unlink()
    return True
