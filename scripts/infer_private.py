"""Bước 5: suy luận hai tập private và ghi bản đồ theo định dạng nộp máy chủ MVTec AD 2.

  python scripts/infer_private.py --seed 303 --name msila_seed303

Ghi submissions/<name>/. Chạy lại lệnh sẽ tiếp tục phần còn thiếu.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msila.config import ROOT, load_config, parse_categories
from msila.dataset import PRIVATE_SPLITS, check_split, list_images, read_rgb
from msila.inference import predict, to_float16
from msila.model import FrozenEncoder
from msila.runs import load_locked, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, choices=(101, 202, 303), required=True)
    parser.add_argument("--name", required=True, help="tên bài nộp")
    parser.add_argument("--categories", nargs="+", default=["all"])
    args = parser.parse_args()
    config, root = load_config(), ROOT / "submissions" / args.name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = FrozenEncoder().to(device)
    for category in parse_categories(args.categories):
        head, lock = load_locked("full", args.seed, category, config, device)
        # Ghi lại mô hình đã dùng; không cho trộn bản đồ của hai checkpoint trong một bài nộp.
        used = {key: lock[key] for key in ("seed", "epoch", "threshold", "checkpoint_sha256", "git_commit")}
        # Để ngoài thư mục bài nộp: máy chủ chỉ chấp nhận đúng hai thư mục bản đồ.
        record = root.with_name(f"{args.name}_models") / f"{category}.json"
        if record.is_file() and json.loads(record.read_text(encoding="utf-8")) != used:
            raise SystemExit(f"{root} đã chứa kết quả {category} của checkpoint khác. Dùng --name mới")
        write_json(record, used)
        for split in PRIVATE_SPLITS:
            check_split(category, split)
            maps = root / "anomaly_images" / category / split
            masks = root / "anomaly_images_thresholded" / category / split
            maps.mkdir(parents=True, exist_ok=True)
            masks.mkdir(parents=True, exist_ok=True)
            for path in list_images(category, split):
                png = masks / f"{path.stem}.png"
                if png.is_file():       # PNG được ghi sau cùng nên có PNG nghĩa là ảnh đã xong
                    continue
                score = to_float16(predict(encoder, [head], read_rgb(path), config)[0])
                tifffile.imwrite(maps / f"{path.stem}.tiff", score)
                partial = png.with_suffix(".part")
                Image.fromarray(np.where(score > lock["threshold"], 255, 0).astype(np.uint8)).save(partial, "PNG")
                partial.replace(png)
            print(f"{category}/{split}: xong", flush=True)


if __name__ == "__main__":
    main()
