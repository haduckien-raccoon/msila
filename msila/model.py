"""Kiến trúc MSILA (Mục III, Hình 2)."""
import hashlib
import sys

import torch
import torch.nn.functional as F
from torch import nn

from .config import DINOV3_REPO, PAPER, VARIANTS, WEIGHTS, WEIGHTS_SHA256
from .tiling import CONTEXT, MARGIN, make_views

DIM, FUSED, BLOCKS, PATCH = PAPER["encoder_dim"], PAPER["fusion_dim"], PAPER["blocks"], PAPER["patch_size"]
GRID = PAPER["tile_size"] // PATCH      # lưới 32 x 32 token


class FrozenEncoder(nn.Module):
    """DINOv3 ViT-B/16 đóng băng; trả đặc trưng sau khối 4, 8, 12."""

    def __init__(self, pretrained=True):
        super().__init__()
        if not (DINOV3_REPO / "dinov3").is_dir():
            raise SystemExit(f"Thiếu mã nguồn DINOv3 ở {DINOV3_REPO}. Chạy: python scripts/prepare_data.py --assets")
        sys.path.insert(0, str(DINOV3_REPO))
        from dinov3.hub.backbones import dinov3_vitb16
        self.backbone = dinov3_vitb16(pretrained=False)
        if pretrained:
            if not WEIGHTS.is_file():
                raise SystemExit(f"Thiếu trọng số DINOv3: {WEIGHTS}. Xem weights/README.md")
            digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
            if digest != WEIGHTS_SHA256:
                raise SystemExit(f"Sai file trọng số DINOv3 ViT-B/16 (sha256 {digest})")
            self.backbone.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True), strict=True)
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)     # luôn ở chế độ eval

    @torch.no_grad()
    def forward(self, context_crop, use_context=True):
        """[B,3,768,768] trong [0,1] -> {"local_4": [B,768,32,32], ..., "context_12": ...}."""
        local, wide = make_views(context_crop)
        views = {"local": local, "context": wide} if use_context else {"local": local}
        features = {}
        for view, pixels in views.items():
            outputs = self.backbone.get_intermediate_layers(
                pixels, n=[block - 1 for block in BLOCKS], reshape=True, norm=True)
            features.update({f"{view}_{block}": output for block, output in zip(BLOCKS, outputs)})
        return features


class ResidualAdapter(nn.Module):
    """Công thức (1): Z + A(Z), A gồm thắt cổ chai r và tích chập depthwise, chiều nội bộ d.

    Lớp cuối của A khởi tạo bằng 0 nên lúc đầu adapter giữ nguyên đặc trưng tiền huấn luyện.
    """

    def __init__(self, dim=DIM, r=PAPER["adapter_r"], d=PAPER["adapter_d"]):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(dim, r, 1),
            nn.Conv2d(r, r, 3, padding=1, groups=r),
            nn.GELU(),
            nn.Conv2d(r, d, 1),
            nn.GELU(),
            nn.Conv2d(d, dim, 1),
        )
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)

    def forward(self, z):
        return z + self.branch(z)


class ContextAlignment(nn.Module):
    """Ánh xạ lưới token ngữ cảnh (24 pixel/token) về lưới cục bộ (16 pixel/token), Hình 3b.

    Nội suy song tuyến tại tâm từng token cục bộ, viết thành R F R^T để gradient có tính tất định.
    """

    def __init__(self):
        super().__init__()
        token = CONTEXT / GRID                                              # 24 pixel gốc
        centers = (torch.arange(GRID) + 0.5) * PATCH + MARGIN               # tâm token cục bộ
        position = centers / token - 0.5
        low = position.floor().long()
        fraction = position - low
        matrix = torch.zeros(GRID, GRID)
        rows = torch.arange(GRID)
        matrix[rows, low] = 1 - fraction
        matrix[rows, low + 1] = fraction
        self.register_buffer("matrix", matrix, persistent=False)

    def forward(self, feature):
        return self.matrix @ feature @ self.matrix.T


class PositionAttention(nn.Module):
    """Công thức (2): logit q_i(p) cho từng luồng, softmax theo luồng, tổng có trọng số."""

    def __init__(self, streams, dim=FUSED):
        super().__init__()
        self.score = nn.Conv2d(dim, 1, 1, bias=False)
        self.stream_bias = nn.Parameter(torch.zeros(streams))
        nn.init.zeros_(self.score.weight)

    def weights(self, values):
        batch, streams, dim, height, width = values.shape
        logits = self.score(values.flatten(0, 1)).view(batch, streams, height, width)
        return (logits + self.stream_bias.view(1, -1, 1, 1)).softmax(dim=1)

    def forward(self, values):
        return (self.weights(values).unsqueeze(2) * values).sum(dim=1)


class ConcatFusion(nn.Module):
    """Biến thể Concat (Bảng 8): nối đặc trưng rồi chiếu về 64 kênh để giữ nguyên decoder."""

    def __init__(self, streams, dim=FUSED):
        super().__init__()
        self.project = nn.Conv2d(streams * dim, dim, 1)

    def forward(self, values):
        return self.project(values.flatten(1, 2))


class MSILAHead(nn.Module):
    """Phần được học: adapter, phép chiếu, khối hợp nhất và decoder."""

    def __init__(self, variant="full"):
        super().__init__()
        options = VARIANTS[variant]
        self.use_context = options["context"]
        views = ("local", "context") if self.use_context else ("local",)
        self.streams = [(view, block) for view in views for block in BLOCKS]
        self.adapters = nn.ModuleDict({
            f"{view}_{block}": ResidualAdapter() if options["adapter"] else nn.Identity()
            for view, block in self.streams})
        self.projections = nn.ModuleDict({str(block): nn.Conv2d(DIM, FUSED, 1) for block in BLOCKS})
        self.align = ContextAlignment()
        fusion = PositionAttention if options["fusion"] == "attention" else ConcatFusion
        self.fusion = fusion(len(self.streams))
        self.decoder = nn.Sequential(nn.Conv2d(FUSED, FUSED, 3, padding=1), nn.GELU(), nn.Conv2d(FUSED, 1, 1))

    def project(self, features):
        """Đặc trưng đóng băng -> V_i đã căn chỉnh, [B, số luồng, 64, 32, 32]."""
        values = []
        for view, block in self.streams:
            value = self.projections[str(block)](self.adapters[f"{view}_{block}"](features[f"{view}_{block}"]))
            values.append(self.align(value) if view == "context" else value)
        return torch.stack(values, dim=1)

    def forward(self, features):
        """Logit của ô ở 512 x 512; bản đồ điểm là sigmoid của logit này (Công thức 3)."""
        logits = self.decoder(self.fusion(self.project(features)))
        return F.interpolate(logits, size=PAPER["tile_size"], mode="bilinear", align_corners=False)
