"""Ảnh lỗi tổng hợp để huấn luyện (Mục III-E): 1.024 ảnh mỗi nhóm, mỗi ảnh một mảnh lỗi.

Quy trình ba bước kế thừa ISVL++ (github.com/ISVL119/isvl-plusplus, CC BY-NC 4.0): tách tiền cảnh;
lấy mảnh dạng khối/dạng đường từ thư viện, co giãn và xoay ngẫu nhiên; dán vào tiền cảnh ở độ phân
giải gốc. Ràng buộc bổ sung của MSILA: diện tích mask thuộc đúng một trong ba dải, mỗi dải 1/3.

Chỉ lưu mảnh đã dán và toạ độ, không lưu lại cả ảnh gốc; ảnh lỗi được dựng lại chính xác khi đọc.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image

from .config import ANOMALY_LIBRARY, CATEGORIES, SYNTHETIC
from .dataset import list_images, read_rgb

# Bốn dạng lỗi -> thư mục mảnh lỗi của ISVL++ (dạng khối: blocky_defect, dạng đường: linear_defect).
DEFECT_SOURCES = {
    "pinhole":       ["blocky_defect/bottle"],
    "scratch":       ["linear_defect/hair", "linear_defect/tube", "linear_defect/screw"],
    "texture":       ["blocky_defect/contamination"],
    "contamination": ["blocky_defect/capsules", "blocky_defect/nut"],
}
# Lỗ kim chỉ có nghĩa ở hai dải nhỏ và vừa; dải lớn dùng ba dạng còn lại.
TYPES_BY_BAND = (("pinhole", "scratch", "texture", "contamination"),
                 ("pinhole", "scratch", "texture", "contamination"),
                 ("scratch", "texture", "contamination"))
# Nền của từng nhóm: vật liệu phủ kín khung hình, hoặc vật thể trên nền sáng / nền tối.
BACKGROUND = {"can": None, "fabric": None, "rice": None, "sheet_metal": None,
              "fruit_jelly": "bright", "vial": "bright", "wallplugs": "dark", "walnuts": "dark"}
MAX_ATTEMPTS = 2000


def foreground(image, category):
    """Mask tiền cảnh: toàn ảnh, hoặc Otsu + đóng/mở hình thái + lấp lỗ như bước dự phòng của ISVL++."""
    background = BACKGROUND[category]
    if background is None:
        return np.ones(image.shape[:2], dtype=bool)
    signal = 255 - image.min(axis=2) if background == "bright" else image.max(axis=2)
    _, mask = cv2.threshold(signal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(mask), contours, -1, 255, -1) > 0


def load_library():
    """{dạng lỗi: [(đường dẫn tương đối, ảnh RGBA)]}"""
    library = {}
    for defect, folders in DEFECT_SOURCES.items():
        paths = [p for folder in folders for p in sorted((ANOMALY_LIBRARY / folder).glob("*.png"))]
        if not paths:
            raise SystemExit(f"Thiếu thư viện mảnh lỗi: {ANOMALY_LIBRARY}. "
                             "Chạy: python scripts/prepare_data.py --assets")
        library[defect] = [(p.relative_to(ANOMALY_LIBRARY).as_posix(), Image.open(p).convert("RGBA"))
                           for p in paths]
    return library


def transform_piece(piece, target_area, rng):
    """Co giãn để diện tích gần target_area, xoay góc ngẫu nhiên; ảnh và mask biến đổi cùng nhau."""
    opaque = int((np.asarray(piece)[..., 3] > 0).sum())
    scale = float(np.sqrt(target_area / opaque))
    size = (max(1, round(piece.width * scale)), max(1, round(piece.height * scale)))
    angle = float(rng.uniform(0, 360))
    moved = piece.resize(size, Image.NEAREST).rotate(angle, resample=Image.NEAREST, expand=True)
    pixels = np.asarray(moved)
    ys, xs = np.nonzero(pixels[..., 3])
    if len(ys) == 0:
        return None, scale, angle
    return pixels[ys.min():ys.max() + 1, xs.min():xs.max() + 1], scale, angle


def make_defect(image, category, index, library, bands, options, rng, grayscale):
    """Dán một mảnh vào ảnh. Trả về (mảnh RGBA đã dán, thông tin)."""
    height, width = image.shape[:2]
    band = index % 3                                          # ba dải chia đều
    low, high = bands[band]
    types = TYPES_BY_BAND[band]
    defect = types[(index // 3) % len(types)]
    inside = foreground(image, category)
    edge = np.ones_like(inside)
    margin = options["boundary_px"]
    edge[margin:height - margin, margin:width - margin] = False
    near_edge = bool(rng.random() < options["boundary_probability"])
    allowed = np.flatnonzero(inside & (edge if near_edge else ~edge))
    if len(allowed) == 0:                                     # vật thể không chạm vùng đó của ảnh
        near_edge = not near_edge
        allowed = np.flatnonzero(inside & (edge if near_edge else ~edge))
    if len(allowed) == 0:
        raise RuntimeError(f"Không tìm được tiền cảnh trong ảnh thứ {index} của {category}")

    for _ in range(MAX_ATTEMPTS):
        name, piece = library[defect][rng.integers(len(library[defect]))]
        patch, scale, angle = transform_piece(piece, int(rng.integers(low, high + 1)), rng)
        if patch is None:
            continue
        cy, cx = divmod(int(allowed[rng.integers(len(allowed))]), width)
        y, x = cy - patch.shape[0] // 2, cx - patch.shape[1] // 2
        y0, x0 = max(y, 0), max(x, 0)
        y1, x1 = min(y + patch.shape[0], height), min(x + patch.shape[1], width)
        patch = patch[y0 - y:y1 - y, x0 - x:x1 - x].copy()
        mask = (patch[..., 3] > 0) & inside[y0:y1, x0:x1]
        area = int(mask.sum())
        # Đúng dải diện tích và là một vùng liền khối.
        if not low <= area <= high or cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] != 2:
            continue
        if grayscale:
            patch[..., :3] = cv2.cvtColor(patch[..., :3], cv2.COLOR_RGB2GRAY)[..., None]
        patch[..., 3] = mask * 255
        return patch, {"index": index, "type": defect, "band": band, "area": area, "x": x0, "y": y0,
                       "near_edge": near_edge, "piece": name, "scale": scale, "angle": angle}
    raise RuntimeError(f"{category} #{index}: không tạo được lỗi {defect} trong dải {low}-{high} điểm ảnh")


def generate(category, config, workers):
    """Sinh toàn bộ ảnh lỗi của một nhóm; mỗi ảnh có seed riêng nên kết quả không phụ thuộc số luồng."""
    paper, options = config["paper"], config["implementation"]
    sources, library = list_images(category, "train"), load_library()
    folder = SYNTHETIC / category
    (folder / "patches").mkdir(parents=True, exist_ok=True)

    def one(index):
        rng = np.random.default_rng([options["synthetic_seed"], CATEGORIES.index(category), index])
        source = sources[rng.integers(len(sources))]
        with Image.open(source) as handle:
            grayscale = handle.mode == "L"
        patch, info = make_defect(read_rgb(source), category, index, library, paper["area_bands"],
                                  options, rng, grayscale)
        Image.fromarray(patch).save(folder / "patches" / f"{index:04d}.png")
        return {**info, "source": source.name}

    with ThreadPoolExecutor(workers) as pool:
        records = list(pool.map(one, range(paper["synthetic_per_category"])))
    manifest = {"category": category, "seed": options["synthetic_seed"], "area_bands": paper["area_bands"],
                "defects": records}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return records


class SyntheticDefects:
    """Đọc lại các ảnh lỗi đã sinh."""

    def __init__(self, category, config):
        self.folder = SYNTHETIC / category
        if not (self.folder / "manifest.json").is_file():
            raise SystemExit(f"Chưa có ảnh lỗi tổng hợp của {category}. "
                             f"Chạy: python scripts/make_synthetic.py --categories {category}")
        manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        self.records = manifest["defects"]
        if (len(self.records) != config["paper"]["synthetic_per_category"]
                or manifest["area_bands"] != config["paper"]["area_bands"]):
            raise SystemExit(f"{self.folder} được sinh bằng cấu hình khác. Chạy lại make_synthetic.py --force")
        self.sources = {path.name: path for path in list_images(category, "train")}

    def __len__(self):
        return len(self.records)

    def compose(self, index):
        """Trả về (ảnh lỗi x_syn, mask của mảnh, toạ độ y, x của mảnh)."""
        record = self.records[index]
        image = read_rgb(self.sources[record["source"]])
        patch = np.asarray(Image.open(self.folder / "patches" / f"{index:04d}.png"))
        mask, y, x = patch[..., 3] > 0, record["y"], record["x"]
        image[y:y + mask.shape[0], x:x + mask.shape[1]][mask] = patch[..., :3][mask]
        return image, mask, y, x
