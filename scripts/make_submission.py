"""Bước 6: kiểm tra bài nộp rồi nén thành submissions/<name>.tar.gz để tải lên benchmark.mvtec.com."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msila.config import ROOT
from msila.submission import check_submission, pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    root = ROOT / "submissions" / args.name
    check_submission(root)
    print("Đủ 8 nhóm x 2 tập private, đúng định dạng. Đang nén...", flush=True)
    archive = pack(root, root.with_name(f"{args.name}.tar.gz"))
    print(f"Đã tạo {archive} ({archive.stat().st_size / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
