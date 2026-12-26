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

## 6. Đối chiếu paper và code

| Paper | Giá trị | Code |
|---|---|---|
| Hai trường nhìn (III-A) | ô 512, bước 384; ngữ cảnh 768 → 512 | `tiling.py` |
| Encoder (III-A) | DINOv3 ViT-B/16 đóng băng, khối 4, 8, 12 | `model.py: FrozenEncoder` |
| Công thức (1) | 6 adapter riêng, r = 128, d = 512, tích chập depthwise | `model.py: ResidualAdapter` |
| Căn chỉnh (Hình 3) | token 24 pixel → 16 pixel, lưới 32 × 32 | `model.py: ContextAlignment` |
| Công thức (2) | softmax theo 6 luồng tại từng vị trí | `model.py: PositionAttention` |
| Công thức (3) | Conv3×3, GELU, Conv1×1: 36.993 tham số | `model.py: MSILAHead.decoder` |
| Công thức (4) | ghép ô Hann, hoặc w = 1 (Uniform) | `inference.py: predict` |
| Lỗi tổng hợp (III-E) | 1.024 ảnh/nhóm; 4–32, 33–128, 129–2048 điểm ảnh, mỗi dải 1/3 | `synthesis.py` |
| Công thức (5) | BCE + Dice, Dice chỉ trên mẫu có lỗi | `losses.py` |
| Bảng 2 | 20 epoch, AdamW, 10⁻³, batch 64, seed 101/202/303 | `configs/msila.yaml` |
| DEV-select (IV-B) | ô 1024, DTD, hệ số trộn 0,4–0,9, 1–3 elip; 1.750 ô | `dev_select.py` |
| Công thức (8) | AU-PRO@0.05 cao nhất, bằng điểm lấy epoch sớm | `train.py: select_epoch` |
| Công thức (9) | phân vị trên VAL gốc | `train.py: calibrate` |
| Công thức (10), (11) | AU-PRO@0.05 | `metrics.py: AUPRO` |
| Ablation (Bảng 8) | Single-FOV, No Adapter, Concat, Uniform | `config.py: VARIANTS` |

Decoder có 36.993 tham số; toàn bộ phần được học (adapter, phép chiếu, hợp nhất, decoder) có 3.543.175 tham số.

## 7. Paper chưa nêu

Các chi tiết dưới đây cần thiết để chạy nhưng paper không ghi giá trị. Chúng nằm ở mục `implementation` của `configs/msila.yaml` hoặc trong code, và nên được bổ sung vào paper.

| Chi tiết | Lựa chọn trong code |
|---|---|
| α_op của ngưỡng, Công thức (9) | 10⁻⁴ |
| Weight decay; lịch learning rate | 10⁻⁴; không đổi suốt 20 epoch |
| Số ô mỗi epoch | 1.024 ô có lỗi (mỗi ảnh lỗi một ô) + 1.024 ô bình thường |
| Chiếu sáng khi huấn luyện | xác suất 0,5; độ sáng và tương phản 0,9–1,1; chênh sáng tuyến tính 0,08 |
| Tách tiền cảnh | toàn ảnh với can, fabric, rice, sheet_metal; Otsu với bốn nhóm có nền. ISVL++ dùng SAM 3 |
| Bốn dạng lỗi → mảnh của ISVL++ | lỗ kim: bottle; vết xước: hair, tube, screw; kết cấu: contamination; nhiễm bẩn: capsules, nut |
| Vị trí "gần biên ảnh" | 50% số lỗi, trong phạm vi 128 pixel từ mép, nếu vật thể có ở đó |
| Ngữ cảnh vượt mép ảnh | đệm phản chiếu |
| Lớp chiếu 64 kênh | một lớp cho mỗi độ sâu, dùng chung hai trường nhìn |
| Logit chú ý | Conv1×1 dùng chung cộng độ lệch riêng từng luồng |
| Biến thể Concat | nối 6 × 64 kênh rồi Conv1×1 về 64 kênh |
| Hann ở mép ảnh | chặn dưới 10⁻³ |
| ClassF1 khi tự tính trên TESTpub | ảnh là lỗi nếu có ít nhất một điểm vượt ngưỡng; điểm chính thức do máy chủ tính |

## 8. Quy tắc để kết quả đáng tin

- Chốt cấu hình trước khi train. Không đổi cấu hình, epoch, ngưỡng hay seed nộp bài sau khi xem điểm TESTpub hoặc điểm máy chủ.
- `train.py` không đọc ảnh kiểm thử. Mô hình khoá bằng mã SHA-256; sửa `best.pt` hoặc đổi cấu hình thì test, infer và demo đều dừng.
- `locked.json` ghi commit đã dùng, kèm `-modified` nếu code bị sửa trên Colab.

## 9. Kiểm tra code và lỗi thường gặp

```bash
python -m pytest -q tests      # chạy trên CPU, không cần dữ liệu
```

| Hiện tượng | Cách xử lý |
|---|---|
| "Dữ liệu ... có N ảnh, Bảng 3 ghi M" | thiếu hoặc thừa ảnh trong `data/`; giải nén lại từ file gốc |
| "Sai file trọng số DINOv3" | tải đúng ViT-B/16 LVD-1689M |
| "lệch so với paper" | khôi phục `configs/msila.yaml` |
| Hết VRAM khi suy luận | giảm `inference_tile_batch` trước khi train; giá trị này không đổi cách tính điểm |

## 10. Nguồn

- [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) (CC BY-NC-SA 4.0), [DINOv3](https://github.com/facebookresearch/dinov3) (DINOv3 License), [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/).
- Quy trình sinh lỗi, DEV-select và thư viện mảnh lỗi kế thừa [ISVL++](https://github.com/ISVL119/isvl-plusplus) (CC BY-NC 4.0), commit `ba197c8`.
