# MSILA: Multi-Scale Industrial Local-context Adapters

Phân đoạn bất thường trên ảnh công nghiệp độ phân giải cao (MVTec AD 2), dùng DINOv3 ViT-B/16 đóng băng. Nhánh `feat_final` là bản cài đặt theo paper *"Adapter đa tỷ lệ trên DINOv3 đóng băng cho phân đoạn bất thường công nghiệp: Đánh giá trên MVTec AD 2"*.

```text
Ảnh H×W ─┬─ ô cục bộ 512 ────────┐
         └─ ngữ cảnh 768 → 512 ──┴─ DINOv3 (khối 4, 8, 12) ─ 6 residual adapter
   ─ chiếu 64 kênh, căn chỉnh tọa độ ─ chú ý theo vị trí ─ decoder ─ ghép ô Hann ─ bản đồ điểm S
```

Repo chỉ chứa code. Dữ liệu, trọng số và kết quả không nằm trên GitHub.

## 1. Cấu trúc

```text
configs/msila.yaml      cấu hình duy nhất; phần "paper" bị khoá
msila/                  thư viện
  config.py             giá trị khoá theo Bảng 2, số ảnh Bảng 3, biến thể Bảng 8
  tiling.py             chia ô, hai trường nhìn, cửa sổ Hann
  model.py              encoder đóng băng, adapter, căn chỉnh, chú ý, decoder
  synthesis.py          ảnh lỗi tổng hợp cho TRAIN
  dev_select.py         ô lỗi DTD để chọn epoch
  train_data.py, losses.py, inference.py, metrics.py, runs.py, submission.py, visualize.py
scripts/                các bước chạy, theo thứ tự ở mục 4
notebooks/              4 notebook Colab, chỉ gọi các script trên
tests/                  kiểm tra code khớp paper
data/, weights/         nơi đặt dữ liệu và trọng số (có README riêng)
```

## 2. Chuẩn bị (bắt buộc trước khi train)

| Cần có | Đặt ở đâu |
|---|---|
| 8 file `<nhóm>.tar.gz` của MVTec AD 2 | một thư mục bất kỳ; script giải nén vào `data/mvtec_ad_2/` |
| `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` | `weights/` |

DTD, thư viện mảnh lỗi và mã nguồn DINOv3 được script tự tải. Chi tiết: [data/README.md](data/README.md), [weights/README.md](weights/README.md).

## 3. Chạy trên Google Colab

Đặt sẵn trên Drive, trong thư mục dự án: `data/<nhóm>.tar.gz` và `weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`. Chọn runtime GPU, mở lần lượt các notebook, sửa biến `DRIVE` ở ô đầu nếu cần, rồi Run All.

| Notebook | Việc làm |
|---|---|
| [01_train.ipynb](notebooks/01_train.ipynb) | Đặt dữ liệu, sinh lỗi, huấn luyện 3 seed và 3 biến thể ablation |
| [02_test_public.ipynb](notebooks/02_test_public.ipynb) | Đánh giá TESTpub, xuất bảng và hình cho paper |
| [03_private_submission.ipynb](notebooks/03_private_submission.ipynb) | Suy luận hai tập private, tạo file nộp máy chủ |
| [04_demo.ipynb](notebooks/04_demo.ipynb) | Demo trên ảnh TESTpub |

Kết quả ghi thẳng vào `msila_final/` trên Drive. Nếu Colab ngắt, chạy lại notebook: phần đã xong được bỏ qua, phần dở tiếp tục từ epoch đã lưu.

## 4. Chạy bằng dòng lệnh

```bash
pip install -r requirements.txt

# Bước 1. Đặt dữ liệu vào data/ và kiểm tra số ảnh
python scripts/prepare_data.py --assets
python scripts/prepare_data.py --archives /duong/dan/mvtec_ad_2 --splits train validation test_public

# Bước 2. Sinh 1.024 ảnh lỗi mỗi nhóm (xem data/synthetic/<nhóm>/preview.png)
python scripts/make_synthetic.py

# Bước 3. Huấn luyện, chọn epoch, tính ngưỡng, khoá mô hình
python scripts/train.py --seeds 101 202 303
python scripts/train.py --seeds 303 --variant single_fov      # tương tự: no_adapter, concat

# Bước 4. Đánh giá TESTpub và lập bảng
python scripts/test.py --seeds 101 202 303
python scripts/test.py --seeds 303 --variant single_fov       # tương tự: no_adapter, concat, uniform
python scripts/report.py

# Bước 5-6. Bài nộp máy chủ MVTec AD 2
python scripts/prepare_data.py --archives /duong/dan/mvtec_ad_2 --splits test_private test_private_mixed
python scripts/infer_private.py --seed 303 --name msila_seed303
python scripts/make_submission.py --name msila_seed303

# Demo
python scripts/demo.py --category fruit_jelly --count 2
python scripts/demo.py --app
```

Thêm `--categories can fabric` để chỉ chạy một số nhóm. Script không có tham số nào thay đổi siêu tham số.

## 5. Kết quả nằm ở đâu

`runs/<biến thể>/seed<seed>/<nhóm>/`

| File | Nội dung |
|---|---|
| `history.csv` | loss, BCE, Dice từng epoch |
| `dev_select.csv` | AU-PRO@0.05 trên DEV-select của cả 20 epoch |
| `best.pt`, `locked.json` | mô hình đã khoá: epoch, ngưỡng, mã băm, commit, cấu hình |
| `test_public.json` | điểm TESTpub, độ trễ, VRAM |

`runs/report/tables.md` và `training_loss.png` tổng hợp các file trên cho Bảng 7–10 và Hình 6. Số trong paper phải lấy từ đây hoặc từ máy chủ MVTec. Ô chưa chạy đủ hiện "—".
