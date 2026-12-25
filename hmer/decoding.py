"""Module 3 (phần suy luận) - Giải mã đầu ra CTC.

* greedy_decode      : lấy argmax từng khung -> gộp ký tự lặp -> bỏ blank.
* beam_search_decode : CTC prefix beam search, cộng dồn xác suất mọi đường căn chỉnh
                       cho cùng một chuỗi kết quả (chính xác hơn greedy).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

import numpy as np
import torch

NEG_INF = -float("inf")


def _logsumexp(*values: float) -> float:
    m = max(values)
    if m == NEG_INF:
        return NEG_INF
    return m + math.log(sum(math.exp(v - m) for v in values))


def collapse_ctc(ids: Sequence[int], blank: int = 0) -> list[int]:
    """Quy tắc CTC: gộp các nhãn lặp liền nhau rồi loại bỏ blank. Ví dụ: a a - a b b -> a a b."""
    out, prev = [], None
    for idx in ids:
        if idx != prev and idx != blank:
            out.append(int(idx))
        prev = idx
    return out


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor, blank: int = 0) -> list[list[int]]:
    """log_probs: (T, B, C), lengths: (B,) -> danh sách chuỗi chỉ số cho từng mẫu."""
    best = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()  # (B, T)
    lens = lengths.cpu().tolist()
    return [collapse_ctc(seq[: int(n)], blank) for seq, n in zip(best, lens)]


def beam_search_decode(
    log_probs: np.ndarray | torch.Tensor,
    beam_width: int = 10,
    blank: int = 0,
    prune_threshold: float = -12.0,
) -> tuple[list[int], float]:
    """CTC prefix beam search cho MỘT mẫu.

    log_probs: (T, C) log-xác suất. Trả về (chuỗi chỉ số tốt nhất, log-xác suất của chuỗi).
    Mỗi tiền tố lưu 2 giá trị: p_b (kết thúc bằng blank) và p_nb (kết thúc bằng ký tự thường).
    """
    if isinstance(log_probs, torch.Tensor):
        log_probs = log_probs.detach().float().cpu().numpy()
    t_max, _ = log_probs.shape
    beams: dict[tuple, tuple[float, float]] = {(): (0.0, NEG_INF)}

    for t in range(t_max):
        lp = log_probs[t]
        candidates = np.where(lp > prune_threshold)[0]
        if candidates.size == 0:
            candidates = np.array([int(lp.argmax())])
        next_beams: dict[tuple, list[float]] = defaultdict(lambda: [NEG_INF, NEG_INF])

        for prefix, (p_b, p_nb) in beams.items():
            for c in candidates:
                c = int(c)
                p = float(lp[c])
                if c == blank:
                    entry = next_beams[prefix]
                    entry[0] = _logsumexp(entry[0], p_b + p, p_nb + p)
                    continue
                last = prefix[-1] if prefix else None
                new_prefix = prefix + (c,)
                entry = next_beams[new_prefix]
                if c == last:
                    # Ký tự lặp chỉ tạo ký tự mới nếu có blank ngăn cách
                    entry[1] = _logsumexp(entry[1], p_b + p)
                    same = next_beams[prefix]
                    same[1] = _logsumexp(same[1], p_nb + p)
                else:
                    entry[1] = _logsumexp(entry[1], p_b + p, p_nb + p)

        ranked = sorted(next_beams.items(), key=lambda kv: _logsumexp(*kv[1]), reverse=True)
        beams = {k: (v[0], v[1]) for k, v in ranked[:beam_width]}

    best_prefix, (p_b, p_nb) = max(beams.items(), key=lambda kv: _logsumexp(*kv[1]))
    return list(best_prefix), _logsumexp(p_b, p_nb)
