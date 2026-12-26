"""Tổng hợp runs/ thành bảng cho paper: Bảng 7/9 (ba seed), Bảng 8 (ablation), Bảng 10 (chi phí), Hình 6.

Mọi số được đọc nguyên từ test_public.json / history.csv, không nhân hệ số, không điền số thiếu.
Kết quả ở runs/report/: tables.md và training_loss.png.
"""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msila.config import CATEGORIES, PAPER, RUNS, VARIANTS
from msila.runs import run_dir

ABLATION_SEED = 303     # Mục V-D


def read(variant, seed, category):
    path = run_dir(variant, seed, category) / "test_public.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows]) + "\n"


def cell(values, form="{:.2f}"):
    """Trung bình; để trống ("—") nếu thiếu bất kỳ giá trị nào."""
    return "—" if any(v is None for v in values) else form.format(mean(values))


def score(result, key="au_pro_005"):
    return None if result is None or key not in result else 100 * result[key]


def seeds_table():
    seeds, grid, rows = PAPER["seeds"], {}, []
    for category in CATEGORIES:
        results = [read("full", seed, category) for seed in seeds]
        grid[category] = values = [score(r) for r in results]
        complete = None not in values
        rows.append([category] + [f"{v:.2f} ({r['epoch']})" if r else "—" for v, r in zip(values, results)]
                    + [f"{mean(values):.2f} ± {stdev(values):.2f}" if complete else "—"])
    macro = [[grid[c][i] for c in CATEGORIES] for i in range(len(seeds))]
    done = all(None not in column for column in macro)
    means = [mean(column) for column in macro] if done else []
    rows.append(["Trung bình"] + [cell(column) for column in macro]
                + [f"{mean(means):.2f} ± {stdev(means):.2f}" if done else "—"])
    return table(["Nhóm"] + [f"Seed {s} (epoch)" for s in seeds] + ["TB ± ĐLC"], rows)


def variants_table():
    grid = {v: [score(read(v, ABLATION_SEED, c)) for c in CATEGORIES] for v in VARIANTS}
    rows = [[c] + [cell([grid[v][i]]) for v in VARIANTS] for i, c in enumerate(CATEGORIES)]
    rows.append(["Trung bình"] + [cell(grid[v]) for v in VARIANTS])
    return table(["Nhóm", *VARIANTS], rows)


def threshold_table():
    rows = []
    for key, name in (("seg_f1", "SegF1"), ("class_f1", "ClassF1")):
        per_seed = [[score(read("full", s, c), key) for c in CATEGORIES] for s in PAPER["seeds"]]
        rows.append([name] + [cell(values) for values in per_seed])
    return table(["Chỉ số (macro)"] + [f"Seed {s}" for s in PAPER["seeds"]], rows)


def cost_table():
    results = [r for s in PAPER["seeds"] for c in CATEGORIES if (r := read("full", s, c))]
    if not results:
        return "Chưa có kết quả.\n"
    images = sum(r["images"] for r in results)
    seconds = sum(r["seconds_per_image"] * r["images"] for r in results) / images
    memory = max((r["peak_vram_mib"] or 0) for r in results)
    return table(["Độ trễ (giây/ảnh)", "VRAM đỉnh (MiB)", "Số lượt ảnh", "Thiết bị"],
                 [[f"{seconds:.2f}", f"{memory:.0f}", str(images), ", ".join(sorted({r["device"] for r in results}))]])


def loss_figure(path):
    figure, axes = plt.subplots(2, 4, figsize=(14, 5.5), sharex=True, sharey=True)
    for category, axis in zip(CATEGORIES, axes.flat):
        for seed in PAPER["seeds"]:
            history = run_dir("full", seed, category) / "history.csv"
            if history.is_file():
                with open(history) as handle:
                    rows = list(csv.DictReader(handle))
                axis.plot([int(r["epoch"]) for r in rows], [float(r["loss"]) for r in rows], label=f"seed {seed}")
        axis.set_title(category)
        axis.grid(alpha=0.3)
        if axis.lines:
            axis.legend(fontsize=8)
    figure.supxlabel("Epoch")
    figure.supylabel("Loss")
    figure.tight_layout()
    figure.savefig(path, dpi=200)


def main():
    folder = RUNS / "report"
    folder.mkdir(parents=True, exist_ok=True)
    text = "\n".join([
        "## Bảng 9 (và cột MSILA của Bảng 7): AU-PRO@0.05 (%) trên TESTpub", seeds_table(),
        f"## Bảng 8: ablation, seed {ABLATION_SEED}, AU-PRO@0.05 (%)", variants_table(),
        "## SegF1 và ClassF1 (%) trên TESTpub tại ngưỡng đã khoá", threshold_table(),
        "## Bảng 10: chi phí suy luận", cost_table()])
    (folder / "tables.md").write_text(text, encoding="utf-8")
    loss_figure(folder / "training_loss.png")
    print(text)
    print(f"Đã ghi {folder / 'tables.md'} và {folder / 'training_loss.png'}")


if __name__ == "__main__":
    main()
