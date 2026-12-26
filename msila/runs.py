"""Thư mục kết quả và mô hình đã khoá: runs/<biến thể>/seed<seed>/<nhóm>/."""
import hashlib
import json
import subprocess

import torch

from .config import ROOT, RUNS
from .model import MSILAHead


def run_dir(variant, seed, category):
    return RUNS / variant / f"seed{seed}" / category


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit():
    """Mã commit đang chạy; thêm "-modified" nếu code đã bị sửa so với commit đó."""
    def git(*command):
        return subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "HEAD") or "unknown"
    return commit + ("-modified" if git("status", "--porcelain", "--untracked-files=no") else "")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def load_locked(variant, seed, category, config, device):
    """Nạp mô hình đã khoá (epoch theo DEV-select, ngưỡng theo VAL). Trả về (head, thông tin khoá)."""
    source = "full" if variant == "uniform" else variant     # Uniform chỉ đổi bước ghép ô
    folder = run_dir(source, seed, category)
    if not (folder / "locked.json").is_file():
        raise SystemExit(f"Chưa có mô hình đã khoá ở {folder}. Chạy: python scripts/train.py "
                         f"--categories {category} --seeds {seed} --variant {source}")
    lock = json.loads((folder / "locked.json").read_text(encoding="utf-8"))
    if lock["config"] != config:
        raise SystemExit(f"{folder} được train bằng cấu hình khác configs/msila.yaml hiện tại")
    if sha256(folder / "best.pt") != lock["checkpoint_sha256"]:
        raise SystemExit(f"{folder / 'best.pt'} đã bị thay đổi sau khi khoá")
    head = MSILAHead(source).to(device).eval()
    head.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True))
    return head, lock
