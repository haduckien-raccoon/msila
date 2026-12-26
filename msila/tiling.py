"""Chia ô, cắt hai trường nhìn và cửa sổ ghép ô (Mục III-A, III-D, IV-B)."""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import PAPER

TILE, STRIDE, CONTEXT = PAPER["tile_size"], PAPER["tile_stride"], PAPER["context_size"]
MARGIN = (CONTEXT - TILE) // 2      # ô cục bộ nằm chính giữa vùng ngữ cảnh (Hình 3a)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)    # chuẩn hoá của DINOv3 LVD-1689M
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def tile_starts(length):
    """Toạ độ bắt đầu của các ô 512, bước trượt 384; ô cuối dịch vào để khít mép ảnh."""
    if length < TILE:
        raise ValueError(f"Cạnh ảnh {length} nhỏ hơn kích thước ô {TILE}")
    starts = list(range(0, length - TILE + 1, STRIDE))
    if starts[-1] != length - TILE:
        starts.append(length - TILE)
    return starts


def tile_grid(height, width):
    return [(y, x) for y in tile_starts(height) for x in tile_starts(width)]


def dev_starts(length, tile=PAPER["dev_tile"], overlap=PAPER["dev_overlap"]):
    """Toạ độ các ô 1024 của DEV-select, theo quy tắc cắt chồng lấn thích ứng của ISVL++."""
    if length <= tile:
        return [0]
    if length % tile == 0:
        return list(range(0, length, tile))
    count = math.ceil((length - tile) / int(tile * (1 - overlap))) + 1
    return np.round(np.linspace(0, length - tile, count)).astype(int).tolist()


def dev_grid(height, width):
    return [(y, x) for y in dev_starts(height) for x in dev_starts(width)]


def crop_context(image, y, x, transform=None):
    """Cắt vùng 768 x 768 quanh ô bắt đầu tại (y, x) của ảnh HWC uint8.

    Phần nằm ngoài ảnh được đệm phản chiếu. `transform` (tăng cường chiếu sáng) nhận phần
    ảnh thật và toạ độ của nó trước khi đệm.
    """
    height, width = image.shape[:2]
    top, left, bottom, right = y - MARGIN, x - MARGIN, y - MARGIN + CONTEXT, x - MARGIN + CONTEXT
    y0, x0, y1, x1 = max(top, 0), max(left, 0), min(bottom, height), min(right, width)
    crop = image[y0:y1, x0:x1]
    if transform is not None:
        crop = transform(crop, y0, x0)
    return cv2.copyMakeBorder(crop, y0 - top, bottom - y1, x0 - left, right - x1, cv2.BORDER_REFLECT_101)


def make_views(context):
    """[B,3,768,768] trong [0,1] -> (ô cục bộ 512, ngữ cảnh 768 thu về 512), đã chuẩn hoá.

    Huấn luyện và suy luận cùng gọi hàm này nên hai trường nhìn luôn được tạo giống nhau.
    """
    local = context[..., MARGIN:MARGIN + TILE, MARGIN:MARGIN + TILE]
    wide = F.interpolate(context, size=PAPER["context_input"], mode="bilinear", align_corners=False)
    mean, std = MEAN.to(context), STD.to(context)
    return (local - mean) / std, (wide - mean) / std


def blending_window(hann, floor, device):
    """w_t trong Công thức (4): cửa sổ Hann hai chiều, hoặc w_t = 1 cho biến thể Uniform."""
    if not hann:
        return torch.ones(TILE, TILE, device=device)
    line = torch.hann_window(TILE, periodic=False, device=device)
    return torch.outer(line, line).clamp_min(floor)
