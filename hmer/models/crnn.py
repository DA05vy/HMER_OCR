"""CRNN = CNN (Module 1) + BiLSTM (Module 2) + đầu ra cho CTC (Module 3).

Luồng dữ liệu:
    ảnh (B,1,64,W) --CNN--> (B,T,512) --> (T,B,512)
        --BiLSTM+Linear--> (T,B,hidden) --Dropout--> --BiLSTM+Linear--> (T,B,num_classes)
        --log_softmax--> log-xác suất cho nn.CTCLoss

Module 3 (Transcription) gồm hàm mất mát nn.CTCLoss khi huấn luyện (xem train.py)
và bộ giải mã CTC khi suy luận (xem hmer/decoding.py).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..config import ModelConfig
from .cnn import FeatureExtractor
from .rnn import BidirectionalLSTM


class CRNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        img_height: int = 64,
        in_channels: int = 1,
        cnn_out: int = 512,
        rnn_hidden: int = 256,
        rnn_impl: str = "torch",
        dropout: float = 0.2,
    ):
        super().__init__()
        self.config = ModelConfig(
            num_classes=num_classes,
            img_height=img_height,
            in_channels=in_channels,
            cnn_out=cnn_out,
            rnn_hidden=rnn_hidden,
            rnn_impl=rnn_impl,
            dropout=dropout,
        )
        self.cnn = FeatureExtractor(in_channels, img_height, cnn_out, dropout=dropout / 2)
        self.rnn1 = BidirectionalLSTM(cnn_out, rnn_hidden, rnn_hidden, impl=rnn_impl)
        self.dropout = nn.Dropout(dropout)
        self.rnn2 = BidirectionalLSTM(rnn_hidden, rnn_hidden, num_classes, impl=rnn_impl)

    @classmethod
    def from_config(cls, cfg: ModelConfig) -> "CRNN":
        return cls(**cfg.to_dict())

    @property
    def downsample(self) -> int:
        return FeatureExtractor.downsample_w

    def output_lengths(self, widths: torch.Tensor) -> torch.Tensor:
        """Chiều rộng ảnh (trước khi đệm) -> số bước thời gian hợp lệ ở đầu ra."""
        return torch.div(widths, self.downsample, rounding_mode="floor").clamp(min=1).long()

    def forward(self, images: torch.Tensor, widths: Optional[torch.Tensor] = None):
        """
        images: (B, 1, H, W)  - ảnh đã đệm về cùng chiều rộng W
        widths: (B,)          - chiều rộng thật của từng ảnh (None = dùng W cho tất cả)
        Trả về: log_probs (T, B, num_classes), output_lengths (B,)
        """
        feats = self.cnn(images)                   # (B, T, D)
        seq = feats.transpose(0, 1).contiguous()   # (T, B, D)
        t_max, batch = seq.shape[0], seq.shape[1]
        if widths is None:
            lengths = torch.full((batch,), t_max, dtype=torch.long, device=seq.device)
        else:
            lengths = self.output_lengths(widths.to(seq.device)).clamp(max=t_max)
        x = self.rnn1(seq, lengths)
        x = self.dropout(x)
        logits = self.rnn2(x, lengths)
        return F.log_softmax(logits.float(), dim=-1), lengths

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
