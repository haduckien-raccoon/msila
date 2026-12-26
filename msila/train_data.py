"""Các ô huấn luyện của một epoch: 1.024 ô có lỗi tổng hợp và 1.024 ô bình thường từ TRAIN."""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import list_images, read_rgb
from .synthesis import SyntheticDefects
from .tiling import TILE, crop_context, tile_grid


def illumination(image, options, rng):
    """Tăng cường chiếu sáng trên ảnh: độ sáng, tương phản, chênh sáng tuyến tính. Không đổi mask."""
    if rng.random() >= options["probability"]:
        return None
    height, width = image.shape[:2]
    brightness, contrast = rng.uniform(*options["brightness"]), rng.uniform(*options["contrast"])
    slope_x, slope_y = rng.uniform(-options["gradient"], options["gradient"], 2)
    mean = np.array(cv2.mean(image)[:3], dtype=np.float32)

    def apply(crop, y0, x0):
        ys = np.linspace(-1, 1, height, dtype=np.float32)[y0:y0 + crop.shape[0], None, None]
        xs = np.linspace(-1, 1, width, dtype=np.float32)[None, x0:x0 + crop.shape[1], None]
        changed = ((crop - mean) * contrast + mean) * brightness * (1 + slope_x * xs + slope_y * ys)
        return np.rint(changed).clip(0, 255).astype(np.uint8)
    return apply


class TrainTiles(Dataset):
    """Trả về (vùng ngữ cảnh [3,768,768] uint8, mask của ô cục bộ [1,512,512] uint8).

    Ô cục bộ 512 là phần chính giữa của vùng ngữ cảnh. Thứ tự và phép ngẫu nhiên chỉ phụ thuộc
    (seed, epoch) nên huấn luyện tiếp sau khi Colab ngắt cho cùng một chuỗi dữ liệu.
    """

    def __init__(self, category, config, seed, epoch):
        self.options = config["implementation"]
        self.seed, self.epoch = seed, epoch
        self.defects = SyntheticDefects(category, config)
        self.normals = list_images(category, "train")
        rng = np.random.default_rng([seed, epoch])
        normal_order = rng.permutation(len(self.normals))
        items = [("defect", i) for i in range(len(self.defects))]
        items += [("normal", int(normal_order[i % len(normal_order)]))
                  for i in range(self.options["normal_tiles_per_epoch"])]
        self.items = [items[i] for i in rng.permutation(len(items))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, position):
        kind, index = self.items[position]
        rng = np.random.default_rng([self.seed, self.epoch, position])
        target = np.zeros((TILE, TILE), np.uint8)
        if kind == "defect":
            image, piece, top, left = self.defects.compose(index)
            y, x, target = self._defect_tile(image.shape, piece, top, left, rng)
        else:
            image = read_rgb(self.normals[index])
            grid = tile_grid(*image.shape[:2])
            y, x = grid[rng.integers(len(grid))]
        crop = crop_context(image, y, x, illumination(image, self.options["illumination"], rng))
        return torch.from_numpy(crop).permute(2, 0, 1), torch.from_numpy(target)[None]

    @staticmethod
    def _defect_tile(shape, piece, top, left, rng):
        """Chọn ngẫu nhiên trong các ô của lưới chứa phần lỗi lớn nhất."""
        ys, xs = np.nonzero(piece)
        ys, xs = ys + top, xs + left
        grid = tile_grid(*shape[:2])
        inside = [int(((ys >= y) & (ys < y + TILE) & (xs >= x) & (xs < x + TILE)).sum()) for y, x in grid]
        best = np.flatnonzero(np.array(inside) == max(inside))
        y, x = grid[best[rng.integers(len(best))]]
        keep = (ys >= y) & (ys < y + TILE) & (xs >= x) & (xs < x + TILE)
        target = np.zeros((TILE, TILE), np.uint8)
        target[ys[keep] - y, xs[keep] - x] = 1
        return y, x, target
