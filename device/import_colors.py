"""匯入一家店的盤子顏色檔（AI_train 的「算盤子顏色」產生的 xxx_盤子顏色.json）。

    python import_colors.py 顏色檔.json    匯入
    python import_colors.py               跳出視窗選檔案
    python import_colors.py --restore     還原成上一次匯入之前
"""

import sys

from plate_detector import constants as const
from plate_detector.store_colors import install_store_colors, restore_store_colors

TARGET = const.project_path("detector_config/plate_colors.json")


def choose_file() -> str:
    try:
        import tkinter
        from tkinter import filedialog

        root = tkinter.Tk()
    except Exception:  # no desktop, for example over SSH
        return input("顏色檔的路徑：").strip().strip('"')
    root.withdraw()
    return filedialog.askopenfilename(title="選擇盤子顏色檔", filetypes=[("盤子顏色檔", "*.json")])


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--restore"]:
        done = restore_store_colors(TARGET)
        print("已還原成上一次匯入之前的顏色。重新啟動偵測程式後生效。" if done else "沒有可以還原的版本。")
        return 0 if done else 1
    source = argv[0] if argv else choose_file()
    if not source:
        print("沒有選檔案，什麼都沒改。")
        return 1
    try:
        data = install_store_colors(source, TARGET)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"這個檔案不能用，什麼都沒改：{error}")
        return 1
    print(f"已匯入{data.get('store') or ''}的盤子顏色：")
    for name, item in data["colors"].items():
        hues = "、".join(f"{start}～{end}" for start, end in item["hue_ranges"])
        print(f"  {item.get('label', name)}（代碼 {name}）　H {hues}")
    print("重新啟動偵測程式後生效。網站的「盤子設定」要有相同的代碼和價格，才能計價。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
