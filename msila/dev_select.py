"""DEV-select (Mục IV-B): ô 1024 cắt từ VAL, mỗi ô được trộn một kết cấu DTD, dùng để chọn epoch.

Quy trình kế thừa bước kiểm chứng bằng lỗi tổng hợp của ISVL++ (isvl_select_threshold.py).
"""
import cv2
import numpy as np
from torch.utils.data import Dataset

from .config import CATEGORIES, DTD
from .dataset import list_images, read_rgb
from .tiling import dev_grid


def ellipse_mask(size, rng, blobs, area):
    """Mask gồm 1-3 vùng elip, phủ khoảng 0,1-10% diện tích ô."""
    target = rng.uniform(*area)
    while True:
        mask = np.zeros((size, size), np.uint8)
        count = int(rng.integers(blobs[0], blobs[1] + 1))
        radius = np.sqrt(target * size * size / count / np.pi)
        for _ in range(count):
            center = (int(rng.integers(size)), int(rng.integers(size)))
            axes = tuple(int(np.clip(radius * rng.uniform(0.6, 2.0), 2, size // 2)) for _ in range(2))
            cv2.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
        if area[0] * 0.5 <= mask.mean() <= area[1] * 1.5:
            return mask


def blend_texture(tile, texture, rng, config):
    """Trộn kết cấu DTD vào ô với hệ số 0,4-0,9. Trả về (ô có lỗi, mask)."""
    paper = config["paper"]
    mask = ellipse_mask(tile.shape[0], rng, paper["dev_blobs"], paper["dev_area"])
    soft = mask.astype(np.float32)
    if rng.random() < config["implementation"]["dev_soft_blur"]:
        kernel = int(rng.choice([5, 7, 9, 11, 15]))
        soft = cv2.GaussianBlur(soft, (kernel, kernel), 0)
        soft /= soft.max()
    weight = soft[..., None] * rng.uniform(*paper["dev_alpha"])
    texture = cv2.resize(texture, tile.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    mixed = tile * (1 - weight) + texture * weight
    return np.rint(mixed).clip(0, 255).astype(np.uint8), mask > 0


class DevSelect(Dataset):
    """Mỗi phần tử là một ảnh VAL: (chiều cao, chiều rộng, [(y, x, ô có lỗi, mask)])."""

    def __init__(self, category, config):
        self.images = list_images(category, "validation")
        self.textures = sorted(DTD.rglob("*.jpg"))
        if not self.textures:
            raise SystemExit(f"Thiếu bộ kết cấu DTD: {DTD}. Chạy: python scripts/prepare_data.py --assets")
        self.config, self.category = config, CATEGORIES.index(category)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = read_rgb(self.images[index])
        size, tiles = self.config["paper"]["dev_tile"], []
        for number, (y, x) in enumerate(dev_grid(*image.shape[:2])):
            # Seed cố định theo (nhóm, ảnh, ô): DEV-select giống nhau ở mọi epoch, seed và biến thể.
            rng = np.random.default_rng([self.config["implementation"]["dev_seed"], self.category, index, number])
            texture = read_rgb(self.textures[rng.integers(len(self.textures))])
            tiles.append((y, x, *blend_texture(image[y:y + size, x:x + size], texture, rng, self.config)))
        return image.shape[0], image.shape[1], tiles
