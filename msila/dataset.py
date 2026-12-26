"""Đọc MVTec AD 2 từ data/mvtec_ad_2/<nhóm>/<phân hoạch>/... (xem data/README.md)."""
import cv2

from .config import COUNTS, DATASET

PRIVATE_SPLITS = ("test_private", "test_private_mixed")


def list_images(category, split, label="good"):
    """Danh sách ảnh đã sắp xếp. Hai tập private không có thư mục nhãn."""
    folder = DATASET / category / split
    if split not in PRIVATE_SPLITS:
        folder = folder / label
    return sorted(folder.glob("*.png"))


def mask_path(image_path):
    """Mask công khai của một ảnh lỗi TESTpub."""
    return image_path.parents[1] / "ground_truth" / "bad" / f"{image_path.stem}_mask.png"


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Không đọc được mask: {path}")
    return mask > 0


def check_split(category, split):
    """Dừng nếu thiếu dữ liệu hoặc số ảnh khác Bảng 3."""
    if split == "test_public":
        bad = list_images(category, split, "bad")
        found = (len(list_images(category, split, "good")), len(bad))
        missing = [p.name for p in bad if not mask_path(p).is_file()]
        if missing:
            raise SystemExit(f"{category}/test_public thiếu mask: {missing[:5]}")
    else:
        found = len(list_images(category, split))
    expected = COUNTS[category]["test_private" if split in PRIVATE_SPLITS else split]
    if found != expected:
        raise SystemExit(
            f"Dữ liệu {category}/{split} có {found} ảnh, Bảng 3 ghi {expected}.\n"
            f"Thư mục kiểm tra: {DATASET / category / split}\n"
            "Đặt dữ liệu vào đúng chỗ trước, theo data/README.md, hoặc chạy:\n"
            f"  python scripts/prepare_data.py --archives <thư mục chứa {category}.tar.gz> "
            f"--categories {category} --splits {split}")
