"""Độ đo đánh giá cho bài toán nhận dạng chuỗi ký hiệu."""
from __future__ import annotations

from typing import Sequence


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Khoảng cách Levenshtein giữa 2 chuỗi token."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def character_error_rate(preds: Sequence[Sequence], targets: Sequence[Sequence]) -> float:
    """CER = tổng khoảng cách chỉnh sửa / tổng độ dài nhãn (tính trên token)."""
    total_dist = sum(edit_distance(p, t) for p, t in zip(preds, targets))
    total_len = sum(len(t) for t in targets)
    return total_dist / max(1, total_len)


def expression_accuracy(preds: Sequence[Sequence], targets: Sequence[Sequence]) -> float:
    """ExpRate = tỉ lệ biểu thức được nhận dạng đúng hoàn toàn (độ đo chuẩn của CROHME)."""
    if not targets:
        return 0.0
    return sum(list(p) == list(t) for p, t in zip(preds, targets)) / len(targets)
