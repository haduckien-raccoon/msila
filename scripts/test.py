"""Bước 4: đánh giá mô hình đã khoá trên TESTpub (Bảng 7, 8, 9, 10). Chỉ tính điểm, không chỉnh gì.

Ghi runs/<biến thể>/seed<seed>/<nhóm>/test_public.json.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msila.config import VARIANTS, load_config, parse_categories
from msila.dataset import check_split, list_images, mask_path, read_mask, read_rgb
from msila.inference import predict, to_float16
from msila.metrics import AUPRO, BinaryF1
from msila.model import FrozenEncoder
from msila.runs import load_locked, run_dir, write_json


def evaluate(encoder, category, variant, seed, config, device):
    check_split(category, "test_public")
    head, lock = load_locked(variant, seed, category, config, device)
    hann = VARIANTS[variant]["hann"]
    aupro, f1, seconds = AUPRO(), BinaryF1(), 0.0
    paths = list_images(category, "test_public", "good") + list_images(category, "test_public", "bad")
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for path in paths:
        image = read_rgb(path)
        began = time.perf_counter()
        score = to_float16(predict(encoder, [head], image, config, hann)[0])   # .cpu() đồng bộ GPU
        seconds += time.perf_counter() - began
        mask = read_mask(mask_path(path)) if path.parent.name == "bad" else np.zeros(score.shape, bool)
        aupro.update(score, mask)
        f1.update(score > lock["threshold"], mask)
    result = {
        "variant": variant, "seed": seed, "category": category, "images": len(paths),
        "au_pro_005": aupro.compute(config["paper"]["max_fpr"]),
        # Ngưỡng được hiệu chỉnh cho cách ghép Hann nên không báo cáo F1 của biến thể Uniform.
        **(f1.compute() if hann else {}),
        "epoch": lock["epoch"], "threshold": lock["threshold"],
        "checkpoint_sha256": lock["checkpoint_sha256"],
        "seconds_per_image": seconds / len(paths),
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu"}
    write_json(run_dir(variant, seed, category) / "test_public.json", result)
    print(f"{variant}/seed{seed}/{category}: AU-PRO@0.05 {100 * result['au_pro_005']:.2f}%  "
          f"({result['seconds_per_image']:.2f} s/ảnh)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="+", default=["all"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=(101, 202, 303), default=[101, 202, 303])
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="full")
    args = parser.parse_args()
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = FrozenEncoder().to(device)
    for seed in args.seeds:
        for category in parse_categories(args.categories):
            evaluate(encoder, category, args.variant, seed, config, device)


if __name__ == "__main__":
    main()
