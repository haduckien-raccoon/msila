"""Bước 3: huấn luyện, chọn epoch và khoá mô hình, đúng trình tự Công thức (7).

  TRAIN (20 epoch) -> DEV-select (chọn epoch theo AU-PRO@0.05) -> VAL (tính ngưỡng) -> khoá

Kết quả ở runs/<biến thể>/seed<seed>/<nhóm>/: history.csv, dev_select.csv, best.pt, locked.json.
Script này không đọc ảnh kiểm thử nào.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msila.config import SYNTHETIC, TRAINED_VARIANTS, load_config, parse_categories
from msila.dataset import check_split, list_images, read_rgb
from msila.dev_select import DevSelect
from msila.inference import predict, to_float16
from msila.losses import msila_loss
from msila.metrics import AUPRO, NormalQuantile
from msila.model import FrozenEncoder, MSILAHead
from msila.runs import git_commit, run_dir, sha256, write_json
from msila.train_data import TrainTiles

WORKERS = min(8, os.cpu_count() or 1)


def as_is(item):
    """DataLoader giữ nguyên phần tử, không gộp batch."""
    return item


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(encoder, category, variant, seed, config, folder, device):
    """Tối ưu adapter, phép chiếu, khối hợp nhất và decoder. Lưu head sau mỗi epoch."""
    paper, options = config["paper"], config["implementation"]
    torch.manual_seed(seed)
    head = MSILAHead(variant).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=paper["learning_rate"],
                                  weight_decay=options["weight_decay"])
    history, last = [], folder / "last.pt"
    if last.is_file():      # Colab ngắt giữa chừng: tiếp tục từ epoch đã lưu
        state = torch.load(last, map_location=device, weights_only=True)
        if state["config"] != config:
            raise SystemExit(f"{last} được train bằng cấu hình khác. Xoá thư mục {folder} để train lại từ đầu")
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
    for epoch in range(len(history) + 1, paper["epochs"] + 1):
        began, sums = time.time(), torch.zeros(3, device=device)
        head.train()
        data = TrainTiles(category, config, seed, epoch)
        loader = DataLoader(data, batch_size=paper["batch_size"], num_workers=WORKERS, pin_memory=True)
        for context, mask in loader:
            context = context.to(device, non_blocking=True).float() / 255
            mask = mask.to(device, non_blocking=True).float()
            losses = msila_loss(head(encoder(context, head.use_context)), mask, options["dice_eps"])
            if not torch.isfinite(losses[0]):
                raise RuntimeError(f"Loss không hữu hạn ở epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            losses[0].backward()
            optimizer.step()
            sums += torch.stack(losses).detach() * len(context)
        loss, bce, dice = (sums / len(data)).tolist()
        history.append({"epoch": epoch, "loss": loss, "bce": bce, "dice": dice})
        torch.save(head.state_dict(), folder / f"epoch_{epoch:02d}.pt")
        torch.save({"head": head.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
                    "config": config}, folder / "last.tmp")
        (folder / "last.tmp").replace(last)
        write_csv(folder / "history.csv", history)
        print(f"  epoch {epoch:2d}/{paper['epochs']}  loss {loss:.4f} (BCE {bce:.4f}, Dice {dice:.4f})  "
              f"{time.time() - began:.0f} s", flush=True)
    return sum(p.numel() for p in head.parameters())


def select_epoch(encoder, category, variant, config, folder, device):
    """Công thức (8): epoch có AU-PRO@0.05 cao nhất trên DEV-select, bằng điểm thì lấy epoch sớm hơn."""
    paper = config["paper"]
    epochs, heads = range(1, paper["epochs"] + 1), []
    for epoch in epochs:
        head = MSILAHead(variant).to(device).eval()
        head.load_state_dict(torch.load(folder / f"epoch_{epoch:02d}.pt", map_location=device, weights_only=True))
        heads.append(head)
    metrics = [AUPRO() for _ in heads]
    loader = DataLoader(DevSelect(category, config), batch_size=None, num_workers=WORKERS,
                        collate_fn=as_is)
    for height, width, tiles in loader:
        # Ghép bản đồ điểm (trung bình ở vùng chồng lấn) và mask (hợp) về toạ độ ảnh gốc.
        total = torch.zeros(len(heads), height, width, device=device)
        count = torch.zeros(height, width, device=device)
        merged = np.zeros((height, width), dtype=bool)
        for y, x, tile, mask in tiles:
            window = np.s_[y:y + mask.shape[0], x:x + mask.shape[1]]
            total[(slice(None), *window)] += predict(encoder, heads, tile, config)
            count[window] += 1
            merged[window] |= mask
        for metric, score in zip(metrics, total / count):
            metric.update(to_float16(score), merged)
    scores = [metric.compute(paper["max_fpr"]) for metric in metrics]
    write_csv(folder / "dev_select.csv", [{"epoch": e, "au_pro_005": s} for e, s in zip(epochs, scores)])
    best = int(np.argmax(scores))       # argmax trả về vị trí đầu tiên khi bằng điểm
    return epochs[best], scores[best], heads[best]


def calibrate(encoder, head, category, config):
    """Công thức (9): ngưỡng là phân vị 1 - alpha_op của điểm trên ảnh VAL gốc, chưa chèn lỗi."""
    quantile = NormalQuantile()
    for path in list_images(category, "validation"):
        quantile.update(to_float16(predict(encoder, [head], read_rgb(path), config)[0]))
    return quantile.compute(config["implementation"]["alpha_op"])


def run(encoder, category, variant, seed, config, device):
    folder = run_dir(variant, seed, category)
    if (folder / "locked.json").is_file():
        print(f"{variant}/seed{seed}/{category}: đã khoá, bỏ qua", flush=True)
        return
    check_split(category, "train")
    check_split(category, "validation")
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{variant}/seed{seed}/{category}", flush=True)
    parameters = train(encoder, category, variant, seed, config, folder, device)
    epoch, score, head = select_epoch(encoder, category, variant, config, folder, device)
    threshold = calibrate(encoder, head, category, config)
    torch.save(head.state_dict(), folder / "best.pt")
    write_json(folder / "locked.json", {
        "variant": variant, "seed": seed, "category": category,
        "epoch": epoch, "dev_select_au_pro_005": score,
        "threshold": threshold, "alpha_op": config["implementation"]["alpha_op"],
        "trainable_parameters": parameters, "checkpoint_sha256": sha256(folder / "best.pt"),
        "synthetic_manifest_sha256": sha256(SYNTHETIC / category / "manifest.json"),
        "git_commit": git_commit(), "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "config": config})
    for path in [*folder.glob("epoch_*.pt"), folder / "last.pt"]:
        path.unlink()
    print(f"  KHOÁ: epoch {epoch}, DEV-select AU-PRO@0.05 {score:.4f}, ngưỡng {threshold:.6g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="+", default=["all"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=(101, 202, 303), default=[101, 202, 303])
    parser.add_argument("--variant", choices=TRAINED_VARIANTS, default="full")
    args = parser.parse_args()
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    encoder = FrozenEncoder().to(device)
    for seed in args.seeds:
        for category in parse_categories(args.categories):
            run(encoder, category, args.variant, seed, config, device)


if __name__ == "__main__":
    main()
