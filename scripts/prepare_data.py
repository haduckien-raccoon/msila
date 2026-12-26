"""Bước 1 (bắt buộc trước khi train): đặt dữ liệu và tài nguyên vào đúng thư mục.

  python scripts/prepare_data.py --assets
      -> third_party/dinov3, data/dtd, data/anomaly_library
  python scripts/prepare_data.py --archives <thư mục> --categories can --splits train validation
      -> giải nén <thư mục>/can.tar.gz vào data/mvtec_ad_2/can/ và đối chiếu số ảnh với Bảng 3
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msila.config import ANOMALY_LIBRARY, DATASET, DINOV3_REPO, DTD, parse_categories
from msila.dataset import check_split

SPLITS = ("train", "validation", "test_public", "test_private", "test_private_mixed")
DINOV3 = ("https://github.com/facebookresearch/dinov3.git", "6876159a11b4df116f30f667f8c9888617df0751")
ISVL = ("https://github.com/ISVL119/isvl-plusplus.git", "ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb")
ISVL_LIBRARY = "sam3-260512/data/anomaly"
DTD_URL = "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz"
DTD_MD5 = "fff73e5086ae6bdbea199a49dfb8a4c1"


def checkout(url, commit, target, only=None):
    """Lấy đúng một commit; `only` giới hạn vào một thư mục con."""
    subprocess.run(["git", "init", "-q", str(target)], check=True)
    if only:
        subprocess.run(["git", "-C", str(target), "sparse-checkout", "set", "--no-cone", f"/{only}/"], check=True)
    subprocess.run(["git", "-C", str(target), "fetch", "-q", "--depth", "1", "--filter=blob:none", url, commit],
                   check=True)
    subprocess.run(["git", "-C", str(target), "-c", f"remote.origin.url={url}",
                    "-c", "remote.origin.promisor=true", "checkout", "-q", "FETCH_HEAD"], check=True)


def prepare_assets():
    if not (DINOV3_REPO / "dinov3").is_dir():
        checkout(*DINOV3, DINOV3_REPO)
    if not ANOMALY_LIBRARY.is_dir():
        clone = ANOMALY_LIBRARY.with_name("isvl_checkout")
        shutil.rmtree(clone, ignore_errors=True)
        checkout(*ISVL, clone, only=ISVL_LIBRARY)
        shutil.move(clone / ISVL_LIBRARY, ANOMALY_LIBRARY)
        shutil.rmtree(clone)
    if not DTD.is_dir():
        archive = DTD.parents[1] / "dtd-r1.0.1.tar.gz"
        archive.parent.mkdir(parents=True, exist_ok=True)
        print("Tải DTD (khoảng 600 MB)...", flush=True)
        urllib.request.urlretrieve(DTD_URL, archive)
        if hashlib.md5(archive.read_bytes()).hexdigest() != DTD_MD5:
            raise SystemExit("File DTD tải về bị hỏng, hãy chạy lại")
        with tarfile.open(archive) as tar:
            tar.extractall(archive.parent, filter="data")
        archive.unlink()
    print("Đã có DINOv3 (mã nguồn), DTD và thư viện mảnh lỗi ISVL++")


def extract(archive, category, splits):
    """Giải nén các phân hoạch cần dùng, chấp nhận file nén có hoặc không có thư mục bọc ngoài."""
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            position = next((i for i, part in enumerate(parts) if part in SPLITS), None)
            if not member.isfile() or position is None or parts[position] not in splits:
                continue
            if ".." in parts or parts[-1].startswith("."):
                continue
            target = DATASET.joinpath(category, *parts[position:])
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            with tar.extractfile(member) as source, open(partial, "wb") as output:
                shutil.copyfileobj(source, output)
            partial.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", action="store_true", help="tải DINOv3 (mã nguồn), DTD, thư viện mảnh lỗi")
    parser.add_argument("--archives", type=Path, help="thư mục chứa <nhóm>.tar.gz của MVTec AD 2")
    parser.add_argument("--categories", nargs="+", default=["all"])
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["train", "validation"])
    args = parser.parse_args()
    if not args.assets and not args.archives:
        parser.error("cần --assets hoặc --archives")
    if args.assets:
        prepare_assets()
    if args.archives:
        for category in parse_categories(args.categories):
            try:
                for split in args.splits:
                    check_split(category, split)
            except SystemExit:
                print(f"Giải nén {category}: {', '.join(args.splits)}", flush=True)
                extract(args.archives / f"{category}.tar.gz", category, args.splits)
            for split in args.splits:
                check_split(category, split)
            print(f"{category}: đủ ảnh theo Bảng 3 ({', '.join(args.splits)})", flush=True)


if __name__ == "__main__":
    main()
