"""Hình bốn cột như Hình 7: ảnh vào, mask chuẩn, bản đồ điểm, dự đoán tại ngưỡng đã khoá."""
import cv2
import matplotlib
import numpy as np


def color_map(score):
    """Bản đồ điểm S trong [0, 1] theo thang màu cố định, không kéo giãn theo từng ảnh."""
    return (matplotlib.colormaps["inferno"](np.clip(score.astype(np.float32), 0, 1))[..., :3] * 255).astype(np.uint8)


def overlay(image, prediction, mask):
    """Tô đỏ vùng dự đoán, viền xanh lá là mask chuẩn."""
    result = image.copy()
    result[prediction] = (0.4 * result[prediction] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(result, contours, -1, (0, 255, 0), max(2, image.shape[1] // 600))


def panels(image, mask, score, threshold):
    """Bốn ảnh RGB cùng kích thước."""
    truth = np.repeat((mask * 255).astype(np.uint8)[..., None], 3, axis=2)
    return [image, truth, color_map(score), overlay(image, score > threshold, mask)]
