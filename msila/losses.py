"""Hàm mất mát, Công thức (5): L = L_BCE + L_Dice."""
import torch
import torch.nn.functional as F


def msila_loss(logits, mask, eps):
    """logits, mask: [B,1,H,W]. Dice chỉ tính trên mẫu có mask khác rỗng."""
    bce = F.binary_cross_entropy_with_logits(logits, mask)
    positive = mask.flatten(1).any(dim=1)
    if not positive.any():
        return bce, bce, torch.zeros_like(bce)
    probability, target = logits.sigmoid()[positive].flatten(1), mask[positive].flatten(1)
    overlap = (2 * (probability * target).sum(1) + eps) / (probability.sum(1) + target.sum(1) + eps)
    dice = (1 - overlap).mean()
    return bce + dice, bce, dice
