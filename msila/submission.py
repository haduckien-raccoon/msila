"""Kiểm tra và đóng gói bài nộp MVTec AD 2, cùng định dạng với bài SuperADD đã thử:

<tên>/anomaly_images/<nhóm>/test_private/000_regular.tiff                (float16, một kênh)
<tên>/anomaly_images/<nhóm>/test_private_mixed/000_mixed.tiff
<tên>/anomaly_images_thresholded/<nhóm>/<phân hoạch>/<cùng tên>.png      (uint8, chỉ 0 và 255)
"""
import tarfile

import numpy as np
import tifffile
from PIL import Image

from .config import CATEGORIES, COUNTS
from .dataset import PRIVATE_SPLITS

FOLDERS = {"anomaly_images": ".tiff", "anomaly_images_thresholded": ".png"}


def check_submission(root):
    """Báo lỗi nếu thiếu/dư file, sai tên, sai kiểu dữ liệu hoặc hai bản đồ khác kích thước."""
    for category in CATEGORIES:
        for split in PRIVATE_SPLITS:
            suffix = "regular" if split == "test_private" else "mixed"
            expected = {f"{i:03d}_{suffix}" for i in range(COUNTS[category]["test_private"])}
            for folder, extension in FOLDERS.items():
                found = {path.name for path in (root / folder / category / split).glob("*")}
                if found != {name + extension for name in expected}:
                    raise ValueError(f"{folder}/{category}/{split}: có {len(found)} file, "
                                     f"cần đúng {len(expected)} file 000_{suffix}{extension}, ...")
            for name in sorted(expected):
                score = tifffile.imread(root / "anomaly_images" / category / split / f"{name}.tiff")
                binary = np.asarray(Image.open(
                    root / "anomaly_images_thresholded" / category / split / f"{name}.png"))
                where = f"{category}/{split}/{name}"
                if score.dtype != np.float16 or score.ndim != 2 or not np.isfinite(score).all():
                    raise ValueError(f"{where}: TIFF phải là float16 một kênh, không có NaN/Inf")
                if binary.dtype != np.uint8 or not np.isin(np.unique(binary), (0, 255)).all():
                    raise ValueError(f"{where}: PNG chỉ được chứa 0 và 255")
                if binary.shape != score.shape:
                    raise ValueError(f"{where}: TIFF {score.shape} và PNG {binary.shape} khác kích thước")


def pack(root, archive):
    """Nén đúng hai thư mục mà máy chủ yêu cầu; thư mục gốc trong file nén là tên bài nộp."""
    with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
        for folder in FOLDERS:
            tar.add(root / folder, arcname=f"{root.name}/{folder}")
    return archive
