"""Đường dẫn, thông tin bộ dữ liệu (Bảng 3) và cấu hình khoá theo paper (Bảng 2)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
SYNTHETIC = ROOT / "data" / "synthetic"
DTD = ROOT / "data" / "dtd" / "images"
ANOMALY_LIBRARY = ROOT / "data" / "anomaly_library"
WEIGHTS = ROOT / "weights" / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
WEIGHTS_SHA256 = "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
DINOV3_REPO = ROOT / "third_party" / "dinov3"
RUNS = ROOT / "runs"

CATEGORIES = ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts")

# Bảng 3: số ảnh bình thường / lỗi. Hai tập private có cùng số ảnh.
COUNTS = {
    "can":         {"train": 412, "validation": 46, "test_public": (72, 90),  "test_private": 321},
    "fabric":      {"train": 387, "validation": 43, "test_public": (66, 90),  "test_private": 314},
    "fruit_jelly": {"train": 263, "validation": 37, "test_public": (20, 60),  "test_private": 255},
    "rice":        {"train": 313, "validation": 35, "test_public": (42, 90),  "test_private": 277},
    "sheet_metal": {"train": 137, "validation": 19, "test_public": (24, 90),  "test_private": 142},
    "vial":        {"train": 291, "validation": 41, "test_public": (35, 105), "test_private": 276},
    "wallplugs":   {"train": 293, "validation": 33, "test_public": (60, 90),  "test_private": 232},
    "walnuts":     {"train": 432, "validation": 48, "test_public": (60, 90),  "test_private": 228},
}

# Biến thể của Bảng 8: mỗi biến thể đổi đúng một lựa chọn so với "full".
VARIANTS = {
    "full":       {"context": True,  "adapter": True,  "fusion": "attention", "hann": True},
    "single_fov": {"context": False, "adapter": True,  "fusion": "attention", "hann": True},
    "no_adapter": {"context": True,  "adapter": False, "fusion": "attention", "hann": True},
    "concat":     {"context": True,  "adapter": True,  "fusion": "concat",    "hann": True},
    "uniform":    {"context": True,  "adapter": True,  "fusion": "attention", "hann": False},
}
TRAINED_VARIANTS = ("full", "single_fov", "no_adapter", "concat")   # uniform dùng lại checkpoint của full

PAPER = {
    "tile_size": 512, "tile_stride": 384, "context_size": 768, "context_input": 512,
    "encoder": "dinov3_vitb16", "encoder_dim": 768, "patch_size": 16, "blocks": [4, 8, 12],
    "adapter_r": 128, "adapter_d": 512, "fusion_dim": 64,
    "synthetic_per_category": 1024, "area_bands": [[4, 32], [33, 128], [129, 2048]],
    "epochs": 20, "optimizer": "AdamW", "learning_rate": 0.001, "batch_size": 64, "seeds": [101, 202, 303],
    "dev_tile": 1024, "dev_overlap": 0.2, "dev_alpha": [0.4, 0.9], "dev_blobs": [1, 3],
    "dev_area": [0.001, 0.1], "max_fpr": 0.05,
}


def load_config(path=ROOT / "configs" / "msila.yaml"):
    """Đọc cấu hình và dừng nếu phần "paper" khác giá trị đã công bố."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    given = config["paper"]
    wrong = [f"{key}: file ghi {given.get(key)!r}, paper ghi {PAPER.get(key)!r}"
             for key in sorted(PAPER.keys() | given.keys()) if given.get(key) != PAPER.get(key)]
    if wrong:
        raise ValueError("configs/msila.yaml lệch so với paper:\n  " + "\n  ".join(wrong))
    return config


def parse_categories(names):
    """['all'] -> đủ tám nhóm; tên sai -> báo lỗi."""
    if names == ["all"]:
        return list(CATEGORIES)
    unknown = set(names) - set(CATEGORIES)
    if unknown:
        raise SystemExit(f"Nhóm không hợp lệ: {sorted(unknown)}. Chọn trong {CATEGORIES} hoặc 'all'.")
    return list(names)
