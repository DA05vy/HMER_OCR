"""Nạp checkpoint và nhận dạng ảnh biểu thức (dùng cho predict.py và giao diện Streamlit sau này)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from .config import ModelConfig
from .decoding import beam_search_decode, collapse_ctc
from .image_ops import ImageLike, has_ink, ink_array, ink_to_tensor
from .models import CRNN
from .utils import resolve_device
from .vocab import Vocab


@dataclass
class RecognitionResult:
    tokens: list[str]
    text: str           # token nối liền, ví dụ "2x^2+3=7"
    confidence: float   # 0..1 (ước lượng)
    elapsed_ms: float = 0.0


class Recognizer:
    def __init__(self, checkpoint: str | Path, device: str = "auto", beam_width: int = 1):
        self.device = resolve_device(device)
        # Checkpoint do chính train.py tạo ra (tin cậy) nên tắt weights_only
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.vocab = Vocab(ckpt["vocab"])
        self.config = ModelConfig(**ckpt["model_config"])
        self.model = CRNN.from_config(self.config)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()
        self.beam_width = beam_width

    @torch.no_grad()
    def recognize(
        self,
        image: ImageLike,
        beam_width: Optional[int] = None,
        denoise: bool = False,
        binarize: bool = False,
    ) -> RecognitionResult:
        t0 = time.perf_counter()
        ink = ink_array(image, denoise=denoise, binarize=binarize)
        if not has_ink(ink):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RecognitionResult(tokens=[], text="", confidence=0.0, elapsed_ms=elapsed_ms)

        x = ink_to_tensor(ink, self.config.img_height, drop_outliers=binarize).unsqueeze(0).to(self.device)
        widths = torch.tensor([x.shape[-1]], device=self.device)
        log_probs, lengths = self.model(x, widths)
        lp = log_probs[: int(lengths[0]), 0]  # (T, C)

        bw = self.beam_width if beam_width is None else beam_width
        if bw > 1:
            ids, score = beam_search_decode(lp, bw, self.vocab.blank_id)
            confidence = math.exp(score / max(1, len(ids)))  # xác suất trung bình theo token
        else:
            best_lp, best_ids = lp.max(dim=-1)
            ids = collapse_ctc(best_ids.tolist(), self.vocab.blank_id)
            confidence = float(best_lp.mean().exp())  # xác suất trung bình theo khung hình
        tokens = self.vocab.decode(ids)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RecognitionResult(
            tokens=tokens,
            text="".join(tokens),
            confidence=min(1.0, confidence),
            elapsed_ms=elapsed_ms,
        )
