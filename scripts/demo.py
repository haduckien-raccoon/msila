"""Demo trên ảnh TESTpub bằng mô hình đã khoá.

  python scripts/demo.py --category fruit_jelly --count 2     # lưu hình như Hình 7
  python scripts/demo.py --app --share                        # giao diện web Gradio
"""
import argparse
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msila.config import CATEGORIES, DATASET, ROOT, load_config
from msila.dataset import list_images, mask_path, read_mask, read_rgb
from msila.inference import predict, to_float16
from msila.model import FrozenEncoder
from msila.runs import load_locked
from msila.visualize import panels

TITLES = ("Ảnh vào", "Mask chuẩn", "Bản đồ điểm", "Dự đoán")
CONFIG = load_config()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def encoder():
    return FrozenEncoder().to(DEVICE)


@lru_cache(maxsize=None)
def locked(seed, category):
    return load_locked("full", seed, category, CONFIG, DEVICE)


def available(category):
    """Tên ảnh TESTpub dạng 'bad/000_regular'."""
    return [f"{label}/{p.stem}" for label in ("bad", "good") for p in list_images(category, "test_public", label)]


def analyse(seed, category, name):
    """Chạy MSILA trên một ảnh. Trả về bốn ảnh minh hoạ và phần mô tả."""
    path = DATASET / category / "test_public" / f"{name}.png"
    image = read_rgb(path)
    mask = read_mask(mask_path(path)) if name.startswith("bad/") else np.zeros(image.shape[:2], bool)
    head, lock = locked(seed, category)
    score = to_float16(predict(encoder(), [head], image, CONFIG)[0])
    prediction = score > lock["threshold"]
    hit = int((prediction & mask).sum())
    text = (f"{category}/{name} | nhãn thật: {'LỖI' if mask.any() else 'BÌNH THƯỜNG'} | "
            f"dự đoán: {'LỖI' if prediction.any() else 'BÌNH THƯỜNG'}\n"
            f"Điểm cao nhất {float(score.max()):.4f}, ngưỡng đã khoá {lock['threshold']:.6g} "
            f"(seed {seed}, epoch {lock['epoch']})\n"
            f"Điểm ảnh lỗi thật {int(mask.sum())}, phát hiện đúng {hit}, "
            f"dương tính giả {int(prediction.sum()) - hit}")
    return panels(image, mask, score, lock["threshold"]), text


def save_figure(seed, category, names):
    figure, axes = plt.subplots(len(names), 4, figsize=(14, 3.6 * len(names)), squeeze=False)
    for row, name in zip(axes, names):
        images, text = analyse(seed, category, name)
        print(text)
        for axis, picture, title in zip(row, images, TITLES):
            axis.imshow(picture)
            axis.set_title(title)
            axis.axis("off")
    figure.tight_layout()
    path = ROOT / "outputs" / "demo" / f"{category}_seed{seed}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"Đã lưu {path}")


def build_app(seed):
    import gradio as gr
    ready = [c for c in CATEGORIES if available(c)]
    if not ready:
        raise SystemExit("Chưa có ảnh TESTpub trong data/. Xem data/README.md")
    with gr.Blocks(title="MSILA") as app:
        gr.Markdown("# MSILA: phân đoạn bất thường trên MVTec AD 2\n"
                    "Chọn nhóm và ảnh TESTpub. Ở ô Dự đoán: viền xanh là mask chuẩn, vùng đỏ là dự đoán.")
        with gr.Row():
            category = gr.Dropdown(ready, value=ready[0], label="Nhóm sản phẩm")
            name = gr.Dropdown(available(ready[0]), value=available(ready[0])[0], label="Ảnh TESTpub")
            button = gr.Button("Phân tích", variant="primary")
        with gr.Row():
            pictures = [gr.Image(label=title, format="jpeg") for title in TITLES]
        details = gr.Textbox(label="Kết quả", lines=3)
        category.change(lambda c: gr.Dropdown(choices=available(c), value=available(c)[0]), category, name)

        def show(selected_category, selected_name):
            images, text = analyse(seed, selected_category, selected_name)
            return [*images, text]
        button.click(show, [category, name], [*pictures, details])
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, choices=(101, 202, 303), default=303)
    parser.add_argument("--category", choices=CATEGORIES, default="fruit_jelly")
    parser.add_argument("--images", nargs="+", help="ví dụ: bad/000_regular good/001_regular")
    parser.add_argument("--count", type=int, default=2, help="số ảnh lỗi và số ảnh bình thường khi không có --images")
    parser.add_argument("--app", action="store_true", help="mở giao diện web")
    parser.add_argument("--share", action="store_true", help="tạo đường dẫn công khai tạm thời (cần khi chạy Colab)")
    args = parser.parse_args()
    if args.app:
        build_app(args.seed).launch(share=args.share)
        return
    names = available(args.category)
    if not names:
        raise SystemExit(f"Chưa có {args.category}/test_public trong data/. Xem data/README.md")
    chosen = args.images or [n for label in ("bad/", "good/")
                             for n in [m for m in names if m.startswith(label)][:args.count]]
    save_figure(args.seed, args.category, chosen)


if __name__ == "__main__":
    main()
