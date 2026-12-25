"""Module 1 - Feature Extraction (CNN).

Kiến trúc kiểu VGG như trong bài báo CRNN (Shi et al., 2015), tự ghép nối từ
Conv2d + BatchNorm2d + ReLU + MaxPool2d:

    Input  (B, 1, 64, W)
    Block1 Conv 64   + MaxPool 2x2          -> (B,  64, 32, W/2)
    Block2 Conv 128  + MaxPool 2x2          -> (B, 128, 16, W/4)
    Block3 Conv 256 x2 + MaxPool (2,1)      -> (B, 256,  8, W/4)
    Block4 Conv 512 x2 + MaxPool (2,1)      -> (B, 512,  4, W/4)

Pooling (2,1) chỉ giảm chiều cao, giữ nguyên chiều rộng để chuỗi đầu ra đủ dài
cho CTC. Cuối cùng mỗi cột của feature map (512 kênh x 4 hàng) được làm phẳng và
chiếu tuyến tính thành 1 vector -> chuỗi T = W/4 vector theo trục ngang.
Việc giữ 4 hàng (thay vì lấy trung bình) giúp mô hình biết vị trí theo chiều dọc,
cần thiết để phân biệt số mũ (x^2) với chữ số thường.
"""
from __future__ import annotations

import torch
from torch import nn


class ConvBNReLU(nn.Sequential):
    """Conv2d 3x3 (giữ nguyên kích thước) -> BatchNorm2d -> ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=1, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class FeatureExtractor(nn.Module):
    downsample_h = 16
    downsample_w = 4

    def __init__(self, in_channels: int = 1, img_height: int = 64, out_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        if img_height % self.downsample_h != 0:
            raise ValueError(f"img_height phải chia hết cho {self.downsample_h}, nhận {img_height}")
        self.img_height = img_height
        self.body = nn.Sequential(
            # Block 1
            ConvBNReLU(in_channels, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2
            ConvBNReLU(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3
            ConvBNReLU(128, 256),
            ConvBNReLU(256, 256),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Block 4
            ConvBNReLU(256, 512),
            ConvBNReLU(512, 512),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Dropout2d(dropout),
        )
        self.feat_height = img_height // self.downsample_h
        self.feat_channels = 512
        # "Map-to-Sequence": mỗi cột (512 x feat_height) -> 1 vector out_dim
        self.proj = nn.Linear(self.feat_channels * self.feat_height, out_dim)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> chuỗi đặc trưng (B, T=W/4, out_dim)."""
        f = self.body(x)
        b, c, h, w = f.shape
        if h != self.feat_height:
            raise ValueError(
                f"Ảnh đầu vào cao {x.shape[2]}px, mô hình được khởi tạo cho {self.img_height}px"
            )
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)  # (B, T, C*H')
        return self.proj(f)
