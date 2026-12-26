"""Bước 2: sinh 1.024 ảnh lỗi tổng hợp cho mỗi nhóm từ TRAIN (Mục III-E)."""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msila.config import SYNTHETIC, load_config, parse_categories
from msila.dataset import check_split
from msila.synthesis import SyntheticDefects, generate


def save_preview(category, config, size=96):
    """Ảnh xem nhanh: trái là ảnh đã dán lỗi, phải là cùng vùng đó với viền mask."""
    defects, cells = SyntheticDefects(category, config), []
    count = min(24, len(defects)) // 4 * 4
    for index in range(count):
        image, mask, y, x = defects.compose(index)
        cy = int(np.clip(y + mask.shape[0] // 2 - size // 2, 0, image.shape[0] - size))
        cx = int(np.clip(x + mask.shape[1] // 2 - size // 2, 0, image.shape[1] - size))
        full = np.zeros(image.shape[:2], np.uint8)
        full[y:y + mask.shape[0], x:x + mask.shape[1]] = mask
        crop = cv2.resize(image[cy:cy + size, cx:cx + size], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        zoom = cv2.resize(full[cy:cy + size, cx:cx + size], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(zoom, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cells.append(np.hstack([crop, cv2.drawContours(crop.copy(), contours, -1, (255, 0, 0), 1)]))
    rows = [np.hstack(cells[i:i + 4]) for i in range(0, count, 4)]
    cv2.imwrite(str(SYNTHETIC / category / "preview.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="+", default=["all"])
    parser.add_argument("--force", action="store_true", help="sinh lại dù đã có")
    args = parser.parse_args()
    config = load_config()
    for category in parse_categories(args.categories):
        if (SYNTHETIC / category / "manifest.json").is_file() and not args.force:
            print(f"{category}: đã có {len(SyntheticDefects(category, config))} ảnh lỗi")
            continue
        check_split(category, "train")
        records = generate(category, config, workers=os.cpu_count())
        save_preview(category, config)
        bands = Counter(r["band"] for r in records)
        print(f"{category}: {len(records)} ảnh lỗi | nhỏ/vừa/lớn = {bands[0]}/{bands[1]}/{bands[2]} | "
              f"dạng = {dict(Counter(r['type'] for r in records))} | "
              f"gần biên = {sum(r['near_edge'] for r in records)}", flush=True)


if __name__ == "__main__":
    main()
