"""Drag a box around a plate and read its color range.

    python color.py               # pick the camera automatically
    python color.py FILE.mp4      # a recorded video or a photo instead

No model is involved: the operator says where the plate is, so colors the
detector has never seen work too. Nothing is sent anywhere and no settings change.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from plate_detector import color as plate_color
from plate_detector import settings as detector
from plate_detector.inference import preprocess_aoi_for_inference

HUE_CYCLE = 180
RIM_OUTER, RIM_INNER = 0.94, 0.62  # band of the boxed ellipse: inside the edge, outside the food
DARK_LIGHTNESS = 45  # belt and shadow pixels say nothing about the plate color
MAIN_HUE_SPREAD = 15
MIN_BOX_SIDE = 15
WINDOW = "Plate color"
FONTS = ("C:/Windows/Fonts/msjh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def hue_range(hues, low=5, high=95):
    """Return (median, inclusive ranges); red wraps past 179, so it can need two."""
    hues = np.asarray(hues, dtype=float)
    center = np.angle(np.exp(2j * np.pi * hues / HUE_CYCLE).mean()) * HUE_CYCLE / (2 * np.pi)
    center %= HUE_CYCLE  # np.angle is negative for the upper half of the hue circle
    offsets = (hues - center + HUE_CYCLE / 2) % HUE_CYCLE - HUE_CYCLE / 2
    start = int(np.floor(round(center + np.percentile(offsets, low), 6)))
    end = int(np.ceil(round(center + np.percentile(offsets, high), 6)))
    median = round((center + float(np.median(offsets))) % HUE_CYCLE) % HUE_CYCLE
    if start < 0:
        return median, [(0, end), (start + HUE_CYCLE, HUE_CYCLE - 1)]
    if end >= HUE_CYCLE:
        return median, [(0, end - HUE_CYCLE), (start, HUE_CYCLE - 1)]
    return median, [(start, end)]


def main_hue(hues):
    """Keep only pixels near the most common hue, dropping food and reflections."""
    counts = np.bincount(hues, minlength=HUE_CYCLE).astype(float)
    window = np.arange(-4, 5)
    peak = int(np.argmax([counts[(hue + window) % HUE_CYCLE].sum() for hue in range(HUE_CYCLE)]))
    gap = np.abs(hues.astype(int) - peak)
    return np.minimum(gap, HUE_CYCLE - gap) <= MAIN_HUE_SPREAD


def ellipse(box, scale=1.0):
    x, y, width, height = box
    center = (int(x + width / 2), int(y + height / 2))
    axes = (max(1, int(width / 2 * scale)), max(1, int(height / 2 * scale)))
    return cv2.ellipse2Poly(center, axes, 0, 0, 360, 5)


def guess_name(hue, ranges):
    for name, configured in detector.HLS_HUE_RANGES.items():
        if any(start <= hue <= end for start, end in configured):
            return name
    if hue > 160 or len(ranges) > 1:
        return "red"
    for limit, name in ((14, "orange"), (27, "yellow"), (85, "green"), (130, "blue")):
        if hue <= limit:
            return name
    return "purple"


def overlaps(ranges):
    """Configured colors whose hue range the measured one touches."""
    return [
        name for name, configured in detector.HLS_HUE_RANGES.items()
        if any(a <= d and c <= b for a, b in ranges for c, d in configured)
    ]


def measure(frame, box):
    """Color range of the plate inside ``box`` = (x, y, width, height), or None."""
    image = preprocess_aoi_for_inference(frame)  # the same tones the detector classifies
    band = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(band, [ellipse(box, RIM_OUTER)], 255)
    whole = band.copy()
    cv2.fillPoly(band, [ellipse(box, RIM_INNER)], 0)
    hue, lightness, saturation = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HLS))
    hue = hue % HUE_CYCLE  # OpenCV can round red up to 180
    lit = (band > 0) & (lightness > DARK_LIGHTNESS)
    if np.count_nonzero(lit) < detector.MIN_COLOR_PIXELS:
        return None
    colored = lit & (saturation >= detector.MIN_COLOR_SATURATION) & (lightness <= detector.MAX_COLOR_LIGHTNESS)
    result = {"colored": np.count_nonzero(colored) >= 0.5 * np.count_nonzero(lit)}
    pixels = lit
    if result["colored"]:
        pixels = colored.copy()
        pixels[colored] = main_hue(hue[colored])
        median, ranges = hue_range(hue[pixels])
        lab = cv2.cvtColor(plate_color.enhance_for_color_classification(image, whole), cv2.COLOR_BGR2LAB)
        center = tuple(float(round(np.median(lab[:, :, channel][pixels]))) for channel in (1, 2))
        name = guess_name(median, ranges)
        with (
            patch.dict(detector.HLS_HUE_RANGES, {name: ranges}),
            patch.dict(detector.LAB_COLOR_CENTERS, {name: center}),
        ):
            recognized = plate_color.classify_plate_hls(image, ellipse(box, RIM_OUTER))[0] == name
        result.update(
            hue=median, hue_ranges=ranges, lab_center=center, name=name,
            overlaps=overlaps(ranges), recognized=recognized,
            purity=np.count_nonzero(pixels) / np.count_nonzero(colored),
        )
    result["lightness"] = [int(v) for v in np.percentile(lightness[pixels], (5, 95))]
    result["saturation"] = [int(v) for v in np.percentile(saturation[pixels], (5, 95))]
    result["bgr"] = tuple(int(v) for v in np.median(frame[pixels], axis=0))
    return result


def describe(result):
    if result is None:
        return ["這裡太暗或框太小，請重新框一次"]
    light = f"亮度 L {result['lightness'][0]}～{result['lightness'][1]}　彩度 S {result['saturation'][0]}～{result['saturation'][1]}"
    if not result["colored"]:
        return ["白、灰、黑一類，沒有色相", light]
    hues = "、".join(f"{start}～{end}" for start, end in result["hue_ranges"])
    lines = [f"色相 H {hues}　（像 {result['name']}）", light]
    if result["purity"] < 0.7:
        lines.append("注意：框到別的顏色，請貼齊盤子邊緣重框")
    if result["overlaps"]:
        lines.append(f"注意：和現有的 {'、'.join(result['overlaps'])} 範圍重疊")
    return lines


def print_result(result):
    print("\n" + "\n".join(describe(result)))
    if result and result["colored"]:
        name = result["name"]
        print("要加進設定時（device/plate_detector/settings.py）：")
        print(f'  LAB_COLOR_CENTERS： "{name}": {result["lab_center"]},')
        print(f'  HLS_HUE_RANGES：    "{name}": {result["hue_ranges"]},')
        if not result["recognized"]:
            print("  注意：套用後同一個畫面仍認不出來，請換個位置再量")
    sys.stdout.flush()


def draw_text(image, lines, swatch=None):
    from PIL import Image, ImageDraw, ImageFont

    font_file = next((path for path in FONTS if Path(path).exists()), None)
    size = max(18, image.shape[0] // 28)
    height = (size + 8) * len(lines) + 12
    image[:height] = image[:height] // 4
    left = 12
    if swatch is not None:
        cv2.rectangle(image, (10, 10), (10 + 2 * size, height - 10), swatch, -1)
        left += 2 * size + 10
    canvas = Image.fromarray(image[:height, :, ::-1])
    font = ImageFont.truetype(font_file, size) if font_file else ImageFont.load_default()
    for row, line in enumerate(lines):
        ImageDraw.Draw(canvas).text((left, 6 + row * (size + 8)), line, font=font, fill=(255, 255, 255))
    image[:height] = np.asarray(canvas)[:, :, ::-1]


class Picker:
    """Pressing the mouse freezes the picture; releasing it measures the box."""

    def __init__(self):
        self.frame = self.start = self.box = self.result = None
        self.frozen = self.measured = False

    def on_mouse(self, event, x, y, _flags=0, _param=None):
        if self.frame is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.frozen, self.measured, self.start, self.box = True, False, (x, y), None
        elif self.start and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            height, width = self.frame.shape[:2]
            x, y = min(max(x, 0), width - 1), min(max(y, 0), height - 1)
            left, top = min(x, self.start[0]), min(y, self.start[1])
            self.box = (left, top, abs(x - self.start[0]), abs(y - self.start[1]))
            if event == cv2.EVENT_LBUTTONUP:
                self.start = None
                if min(self.box[2:]) < MIN_BOX_SIDE:
                    self.box = None
                    return
                self.result, self.measured = measure(self.frame, self.box), True
                print_result(self.result)

    def resume(self):
        self.frozen = self.measured = False
        self.start = self.box = None

    def view(self):
        image = self.frame.copy()
        if self.box and min(self.box[2:]) > 1:
            cv2.polylines(image, [ellipse(self.box)], True, (255, 0, 255), 2, cv2.LINE_AA)
        if self.measured:
            swatch = self.result["bgr"] if self.result else None
            draw_text(image, [*describe(self.result), "再框一次可重量　空白鍵：繼續播放　Q：結束"], swatch)
        else:
            draw_text(image, ["用滑鼠從盤子左上拉到右下，框住盤子　空白鍵：暫停／播放　Q：結束"])
        return image


def choose_camera():
    """Use the only real camera; ask only when there are several."""
    from plate_detector.camera_registry import enumerate_devices

    devices = [d for d in enumerate_devices() if "virtual" not in str(d.name).lower()]
    if not devices:
        raise SystemExit("找不到鏡頭，請確認 USB 有接好。")
    if len(devices) == 1:
        print("使用鏡頭：", devices[0].name)
        return int(devices[0].index)
    for number, device in enumerate(devices, start=1):
        print(f"  {number}. {device.name}")
    while True:
        answer = input(f"要用哪支鏡頭？輸入 1～{len(devices)}：").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(devices):
            return int(devices[int(answer) - 1].index)


def main(argv=None) -> None:
    from plate_detector.camera import open_source

    argv = sys.argv[1:] if argv is None else argv
    is_file = bool(argv)
    capture, frame = open_source(argv[0] if is_file else choose_camera())
    delay = 1
    if is_file:
        fps = capture.get(cv2.CAP_PROP_FPS)
        delay = int(1000 / fps) if 1 <= fps <= 120 else 33
    picker = Picker()
    picker.frame = frame
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, frame.shape[1], frame.shape[0])
    cv2.setMouseCallback(WINDOW, picker.on_mouse)
    try:
        while True:
            if not picker.frozen:
                ok, frame = capture.read()
                if ok:
                    picker.frame = frame
                elif is_file:
                    picker.frozen = True  # keep the last picture so it can still be measured
            cv2.imshow(WINDOW, picker.view())
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                if picker.frozen:
                    picker.resume()
                else:
                    picker.frozen = True
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
