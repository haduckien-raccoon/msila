"""AU-PRO@0.05 (Công thức 10, 11), phân vị ngưỡng (Công thức 9), SegF1 và ClassF1.

Mọi chỉ số tính trên bản đồ float16, giống file TIFF nộp lên máy chủ. Số float16 trong [0, 1]
chỉ có 15.361 giá trị và thứ tự của chúng trùng thứ tự mẫu bit, nên histogram theo mẫu bit cho
kết quả CHÍNH XÁC (không phải xấp xỉ theo bin) mà không cần giữ mọi bản đồ trong RAM.
"""
import cv2
import numpy as np

LEVELS = int(np.float16(1.0).view(np.uint16)) + 1


def levels_of(score):
    if score.dtype != np.float16 or score.min() < 0 or score.max() > 1:
        raise ValueError("Cần bản đồ float16 trong [0, 1]")
    return np.abs(score).view(np.uint16)


class AUPRO:
    """Cộng dồn từng ảnh, rồi tính diện tích dưới đường PRO với FPR từ 0 đến max_fpr."""

    def __init__(self):
        self.normal = np.zeros(LEVELS, dtype=np.int64)
        self.overlap = np.zeros(LEVELS)
        self.regions = 0

    def update(self, score, mask):
        levels = levels_of(score)
        self.normal += np.bincount(levels[~mask], minlength=LEVELS)
        if mask.any():
            count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
            inside = labels[mask]
            area = np.bincount(inside, minlength=count)
            self.overlap += np.bincount(levels[mask], weights=1.0 / area[inside], minlength=LEVELS)
            self.regions += count - 1

    def compute(self, max_fpr):
        if not self.regions or not self.normal.sum():
            raise ValueError("AU-PRO cần ít nhất một vùng lỗi và một điểm ảnh bình thường")
        # Hạ dần ngưỡng từ điểm cao nhất; các điểm cùng giá trị vào cùng một bước.
        fpr = np.concatenate([[0.0], np.cumsum(self.normal[::-1]) / self.normal.sum()])
        pro = np.concatenate([[0.0], np.cumsum(self.overlap[::-1]) / self.regions])
        inside = int(np.searchsorted(fpr, max_fpr, side="right"))
        x, y = fpr[:inside], pro[:inside]
        if x[-1] < max_fpr:
            x0, y0, x1, y1 = fpr[inside - 1], pro[inside - 1], fpr[inside], pro[inside]
            x = np.append(x, max_fpr)
            y = np.append(y, y0 + (y1 - y0) * (max_fpr - x0) / (x1 - x0))
        return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2) / max_fpr)


class NormalQuantile:
    """tau = Q_{1 - alpha}: mức điểm nhỏ nhất mà tỷ lệ điểm ảnh có S > tau không vượt alpha."""

    def __init__(self):
        self.counts = np.zeros(LEVELS, dtype=np.int64)

    def update(self, score):
        self.counts += np.bincount(levels_of(score).ravel(), minlength=LEVELS)

    def compute(self, alpha):
        above = self.counts.sum() - np.cumsum(self.counts)
        level = int(np.argmax(above <= alpha * self.counts.sum()))
        return float(np.uint16(level).view(np.float16))


class BinaryF1:
    """SegF1 gộp mọi điểm ảnh của nhóm; ClassF1 coi ảnh là lỗi khi có ít nhất một điểm vượt ngưỡng."""

    def __init__(self):
        self.pixel = np.zeros(3, dtype=np.int64)    # TP, FP, FN
        self.image = np.zeros(3, dtype=np.int64)

    def update(self, prediction, mask):
        self.pixel += [int((prediction & mask).sum()), int((prediction & ~mask).sum()),
                       int((~prediction & mask).sum())]
        flagged, defective = bool(prediction.any()), bool(mask.any())
        self.image += [flagged and defective, flagged and not defective, defective and not flagged]

    @staticmethod
    def _f1(counts):
        tp, fp, fn = map(int, counts)
        return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0

    def compute(self):
        return {"seg_f1": self._f1(self.pixel), "class_f1": self._f1(self.image)}
