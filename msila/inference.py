"""Suy luận toàn ảnh ở FP32: hai trường nhìn -> bản đồ điểm ở độ phân giải gốc (Hình 2, hàng trên)."""
import torch
import torch.nn.functional as F

from .tiling import CONTEXT, MARGIN, TILE, blending_window, tile_grid

EPS = 1e-8      # epsilon trong Công thức (4)


@torch.no_grad()
def predict(encoder, heads, image, config, hann=True):
    """image: HWC uint8 RGB. Trả về [số head, H, W] trong [0, 1].

    Nhận nhiều head để chấm mọi epoch chỉ với một lượt encoder (encoder đóng băng nên kết quả
    giống hệt khi chạy riêng từng epoch).
    """
    options = config["implementation"]
    device = next(encoder.parameters()).device
    pixels = torch.from_numpy(image).to(device).permute(2, 0, 1).float() / 255
    height, width = pixels.shape[-2:]
    padded = F.pad(pixels[None], (MARGIN,) * 4, mode="reflect")[0]
    window = blending_window(hann, options["hann_floor"], device)
    total = torch.zeros(len(heads), height, width, device=device)
    weight = torch.zeros(height, width, device=device)
    grid = tile_grid(height, width)
    for start in range(0, len(grid), options["inference_tile_batch"]):
        chunk = grid[start:start + options["inference_tile_batch"]]
        # Ảnh đã đệm 128 pixel mỗi phía nên vùng ngữ cảnh của ô (y, x) bắt đầu đúng tại (y, x).
        features = encoder(torch.stack([padded[:, y:y + CONTEXT, x:x + CONTEXT] for y, x in chunk]),
                           use_context=heads[0].use_context)
        for index, head in enumerate(heads):
            for (y, x), score in zip(chunk, head(features).sigmoid()[:, 0]):
                total[index, y:y + TILE, x:x + TILE] += window * score
        for y, x in chunk:
            weight[y:y + TILE, x:x + TILE] += window
    return total / (weight + EPS)


def to_float16(score_map):
    """Bản đồ float16, đúng kiểu dữ liệu của file TIFF nộp lên máy chủ."""
    return score_map.half().cpu().numpy()
