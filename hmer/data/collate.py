"""Gộp các mẫu có chiều rộng khác nhau thành một batch cho CTC."""
from __future__ import annotations

import math

import torch


def ctc_collate(batch, downsample: int = 4) -> dict:
    """
    batch: list[(tensor (1,H,W_i), list[int] nhãn, str nhãn)]
    Trả về dict:
        images         (B, 1, H, W_max)  - đệm 0 bên phải (0 = nền)
        widths         (B,)              - chiều rộng thật
        targets        (sum L_i,)        - nhãn nối liền (định dạng 1-D của nn.CTCLoss)
        target_lengths (B,)
        texts          list[str]
    """
    images, targets, texts = zip(*batch)
    widths = [img.shape[-1] for img in images]
    max_w = int(math.ceil(max(widths) / downsample) * downsample)
    c, h = images[0].shape[0], images[0].shape[1]
    out = torch.zeros(len(images), c, h, max_w, dtype=images[0].dtype)
    for i, img in enumerate(images):
        out[i, :, :, : img.shape[-1]] = img
    return {
        "images": out,
        "widths": torch.tensor(widths, dtype=torch.long),
        "targets": torch.tensor([t for seq in targets for t in seq], dtype=torch.long),
        "target_lengths": torch.tensor([len(seq) for seq in targets], dtype=torch.long),
        "texts": list(texts),
    }
