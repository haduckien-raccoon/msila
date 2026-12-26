"""Kiểm tra code khớp paper. Chạy trên CPU, không cần dữ liệu: python -m pytest -q tests"""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msila import submission, synthesis
from msila.config import COUNTS, PAPER, ROOT, VARIANTS, load_config
from msila.dev_select import blend_texture
from msila.inference import predict
from msila.losses import msila_loss
from msila.metrics import AUPRO, BinaryF1, NormalQuantile
from msila.model import MSILAHead, ContextAlignment, PositionAttention
from msila.tiling import crop_context, dev_grid, make_views, tile_grid, tile_starts

CONFIG = load_config()
SIZES = {"can": (1024, 2232), "fabric": (2048, 2448), "fruit_jelly": (1520, 2100), "rice": (2048, 2448),
         "sheet_metal": (1056, 4224), "vial": (1900, 1400), "wallplugs": (2048, 2448), "walnuts": (2048, 2448)}


def features(batch=2):
    return {f"{v}_{b}": torch.randn(batch, 768, 32, 32) for v in ("local", "context") for b in (4, 8, 12)}


def count(module):
    return sum(p.numel() for p in module.parameters())


class MeanEncoder(torch.nn.Module):
    """Encoder giả: đặc trưng là trung bình màu của từng patch, để kiểm tra hình học."""
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, crop, use_context=True):
        local, wide = make_views(crop)
        views = {"local": local, "context": wide} if use_context else {"local": local}
        return {f"{v}_{b}": F.avg_pool2d(x, 16).repeat(1, 256, 1, 1) for v, x in views.items() for b in (4, 8, 12)}


def test_config_is_locked_to_paper(tmp_path):
    changed = copy.deepcopy(CONFIG)
    changed["paper"]["batch_size"] = 32
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match="batch_size"):
        load_config(tmp_path / "c.yaml")


def test_dataset_totals_match_table_3():
    assert sum(c["train"] for c in COUNTS.values()) == 2528
    assert sum(c["validation"] for c in COUNTS.values()) == 302
    assert sum(c["test_public"][0] for c in COUNTS.values()) == 379
    assert sum(c["test_public"][1] for c in COUNTS.values()) == 705
    assert sum(c["test_private"] for c in COUNTS.values()) == 748 + 1297


def test_dev_select_tiles_match_table_3():
    per_image = {c: len(dev_grid(*size)) for c, size in SIZES.items()}
    assert per_image == {"can": 3, "fabric": 6, "fruit_jelly": 6, "rice": 6, "sheet_metal": 10,
                         "vial": 6, "wallplugs": 6, "walnuts": 6}
    assert sum(per_image[c] * COUNTS[c]["validation"] for c in COUNTS) == 1750


def test_tiles_overlap_128_and_cover_image():
    assert tile_starts(2448)[:3] == [0, 384, 768] and tile_starts(2448)[-1] == 2448 - 512
    assert tile_starts(512) == [0]


def test_parameter_counts():
    head = MSILAHead()
    assert count(head.decoder) == 36_993                                      # Bảng 2
    assert len({id(a) for a in head.adapters.values()}) == 6                  # mỗi luồng một adapter riêng
    assert count(head.adapters["local_4"]) == 559_744
    assert count(head) == 6 * 559_744 + 3 * 49_216 + (64 + 6) + 36_993 == 3_543_175


@pytest.mark.parametrize("variant, streams", [("full", 6), ("single_fov", 3), ("no_adapter", 6), ("concat", 6)])
def test_variants(variant, streams):
    head = MSILAHead(variant)
    assert len(head.streams) == streams and count(head.decoder) == 36_993
    assert (count(head.adapters) == 0) == (not VARIANTS[variant]["adapter"])
    values = head.project(features())
    assert values.shape == (2, streams, 64, 32, 32) and head.fusion(values).shape == (2, 64, 32, 32)
    assert head(features()).shape == (2, 1, 512, 512)


def test_adapter_starts_as_identity_and_all_parts_learn():
    torch.manual_seed(0)
    head, inputs = MSILAHead(), features()
    assert torch.equal(head.adapters["context_8"](inputs["context_8"]), inputs["context_8"])
    before = copy.deepcopy(head.state_dict())
    optimizer = torch.optim.AdamW(head.parameters(), lr=PAPER["learning_rate"], weight_decay=0)
    mask = (torch.rand(2, 1, 512, 512) > 0.9).float()
    for _ in range(3):
        optimizer.zero_grad()
        msila_loss(head(inputs), mask, 1e-6)[0].backward()
        optimizer.step()
    unchanged = [k for k, v in head.state_dict().items() if torch.equal(v, before[k])]
    assert unchanged == []


def test_attention_weights_sum_to_one_per_position():
    fusion = PositionAttention(6)
    torch.nn.init.normal_(fusion.score.weight)
    weights = fusion.weights(torch.randn(2, 6, 64, 32, 32))
    assert weights.shape == (2, 6, 32, 32) and (weights >= 0).all()
    assert torch.allclose(weights.sum(1), torch.ones(2, 32, 32), atol=1e-6)


def test_context_alignment_maps_tokens_to_same_image_position():
    # Đặc trưng ngữ cảnh = toạ độ pixel của tâm token; sau căn chỉnh phải bằng tâm token cục bộ.
    axis = (torch.arange(32) + 0.5) * 24 - 128
    aligned = ContextAlignment()(axis.expand(1, 1, 32, 32))
    assert torch.allclose(aligned[0, 0, 0], (torch.arange(32) + 0.5) * 16, atol=1e-3)
    feature = torch.randn(1, 4, 32, 32)
    centers = ((torch.arange(32) + 0.5) * 16 + 128) / 768 * 2 - 1
    grid = torch.stack(torch.meshgrid(centers, centers, indexing="xy"), dim=-1)[None]
    assert torch.allclose(ContextAlignment()(feature), F.grid_sample(feature, grid, align_corners=False), atol=1e-5)


def test_training_and_inference_crops_are_identical():
    image = np.random.default_rng(0).integers(0, 256, (1100, 1300, 3), dtype=np.uint8)
    padded = F.pad(torch.from_numpy(image).permute(2, 0, 1)[None].float(), (128,) * 4, mode="reflect")[0]
    for y, x in tile_grid(1100, 1300):
        assert np.array_equal(crop_context(image, y, x), padded[:, y:y + 768, x:x + 768].permute(1, 2, 0).numpy())


def test_dice_only_uses_samples_with_defects():
    logits, mask = torch.randn(3, 1, 8, 8), torch.zeros(3, 1, 8, 8)
    total, bce, dice = msila_loss(logits, mask, 1e-6)
    assert dice == 0 and total == bce
    mask[1, 0, :2] = 1
    p, m = logits[1].sigmoid(), mask[1]
    expected = 1 - (2 * (p * m).sum() + 1e-6) / (p.sum() + m.sum() + 1e-6)
    assert torch.allclose(msila_loss(logits, mask, 1e-6)[2], expected)


@pytest.mark.parametrize("hann", [True, False])
def test_stitching_is_a_weighted_average(hann):
    head = MSILAHead().eval()
    image = np.random.default_rng(1).integers(0, 256, (700, 1000, 3), dtype=np.uint8)
    for parameter in head.decoder[-1].parameters():
        torch.nn.init.zeros_(parameter)                                       # mọi ô có điểm 0,5
    score = predict(MeanEncoder(), [head], image, CONFIG, hann)[0]
    assert score.shape == (700, 1000) and torch.allclose(score, torch.full_like(score, 0.5), atol=1e-4)


def test_many_heads_equal_one_head_at_a_time():
    torch.manual_seed(0)
    heads = [MSILAHead().eval() for _ in range(3)]
    image = np.random.default_rng(2).integers(0, 256, (600, 640, 3), dtype=np.uint8)
    together = predict(MeanEncoder(), heads, image, CONFIG)
    for index, head in enumerate(heads):
        assert torch.equal(together[index], predict(MeanEncoder(), [head], image, CONFIG)[0])


def slow_aupro(scores, masks, limit):
    """Cài đặt trực tiếp Công thức (10), (11): thử từng ngưỡng."""
    import cv2
    regions = []
    for i, mask in enumerate(masks):
        n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        regions += [(i, labels == k) for k in range(1, n)]
    normal = np.concatenate([s[~m] for s, m in zip(scores, masks)])
    points = [(0.0, 0.0)]
    for t in np.unique(np.concatenate([s.ravel() for s in scores]))[::-1]:
        points.append(((normal >= t).mean(), np.mean([(scores[i][r] >= t).mean() for i, r in regions])))
    fpr, pro = map(np.array, zip(*points))
    x = np.union1d(np.linspace(0, limit, 200_001), fpr[fpr <= limit])
    y = np.interp(x, fpr, pro)
    return float(((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2).sum() / limit)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_aupro_equals_direct_definition(seed):
    rng = np.random.default_rng(seed)
    masks = [np.zeros((40, 50), bool) for _ in range(3)]
    masks[0][3:9, 4:12] = masks[0][20:22, 30:45] = masks[1][10:30, 10:15] = True
    scores = [np.clip(rng.random((40, 50)) * 0.7 + 0.3 * m * rng.random(), 0, 1).astype(np.float16) for m in masks]
    metric = AUPRO()
    for score, mask in zip(scores, masks):
        metric.update(score, mask)
    assert metric.compute(0.05) == pytest.approx(slow_aupro(scores, masks, 0.05), abs=2e-4)


def test_aupro_perfect_and_blind():
    mask = np.zeros((100, 100), bool)
    mask[10:20, 10:20] = True
    for score, expected in ((mask.astype(np.float16), 1.0), (np.zeros((100, 100), np.float16), 0.025)):
        metric = AUPRO()
        metric.update(score, mask)
        assert metric.compute(0.05) == pytest.approx(expected, abs=1e-6)


def test_threshold_is_the_upper_quantile():
    score = np.random.default_rng(0).random((400, 500)).astype(np.float16)
    quantile = NormalQuantile()
    quantile.update(score)
    threshold = quantile.compute(0.01)
    assert (score > threshold).mean() <= 0.01 < (score >= threshold).mean()


def test_f1():
    truth, guess = np.zeros((4, 4), bool), np.zeros((4, 4), bool)
    truth[0], guess[0, :2], guess[1, 0] = True, True, True
    metric = BinaryF1()
    metric.update(guess, truth)
    metric.update(np.zeros((4, 4), bool), np.zeros((4, 4), bool))
    assert metric.compute() == {"seg_f1": pytest.approx(4 / 7), "class_f1": 1.0}


def test_dev_blend_only_changes_the_blended_area():
    rng = np.random.default_rng(0)
    tile = np.full((1024, 1024, 3), 100, np.uint8)
    for _ in range(5):
        mixed, mask = blend_texture(tile, np.full((300, 400, 3), 220, np.uint8), rng, CONFIG)
        assert 0.0005 <= mask.mean() <= 0.15
        core = mixed[mask].astype(float)
        assert core.max() <= 100 + 0.9 * 120 + 1 and core.max() >= 100 + 0.4 * 120 - 1
        far = ~(np.pad(mask, 8)[8:-8, 8:-8] | (mixed != 100).any(2))
        assert (mixed[far] == 100).all()


@pytest.mark.skipif(not (ROOT / "data" / "anomaly_library").is_dir(), reason="chưa chạy prepare_data.py --assets")
def test_synthetic_defects_respect_area_bands():
    image = np.random.default_rng(0).integers(60, 200, (1024, 1100, 3), dtype=np.uint8)
    library, seen = synthesis.load_library(), set()
    for index in range(33):
        patch, info = synthesis.make_defect(image, "rice", index, library, PAPER["area_bands"],
                                            CONFIG["implementation"], np.random.default_rng(index), False)
        low, high = PAPER["area_bands"][index % 3]
        assert low <= info["area"] == int((patch[..., 3] > 0).sum()) <= high
        seen.add(info["type"])
    assert seen == set(synthesis.DEFECT_SOURCES)


def test_submission_checker(tmp_path, monkeypatch):
    import tifffile
    from PIL import Image
    monkeypatch.setattr(submission, "CATEGORIES", ("can",))
    monkeypatch.setattr(submission, "COUNTS", {"can": {"test_private": 2}})
    for split, suffix in (("test_private", "regular"), ("test_private_mixed", "mixed")):
        for folder in submission.FOLDERS:
            (tmp_path / folder / "can" / split).mkdir(parents=True)
        for i in range(2):
            name = f"{i:03d}_{suffix}"
            tifffile.imwrite(tmp_path / "anomaly_images/can" / split / f"{name}.tiff", np.zeros((8, 9), np.float16))
            Image.fromarray(np.zeros((8, 9), np.uint8)).save(
                tmp_path / "anomaly_images_thresholded/can" / split / f"{name}.png")
    submission.check_submission(tmp_path)
    tifffile.imwrite(tmp_path / "anomaly_images/can/test_private/000_regular.tiff", np.zeros((8, 9), np.float32))
    with pytest.raises(ValueError, match="float16"):
        submission.check_submission(tmp_path)
    (tmp_path / "anomaly_images/can/test_private/001_regular.tiff").unlink()
    with pytest.raises(ValueError, match="1 file"):
        submission.check_submission(tmp_path)
