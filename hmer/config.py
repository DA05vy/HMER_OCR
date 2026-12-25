"""Cấu hình mô hình (được lưu kèm checkpoint để tái tạo mô hình khi suy luận)."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    num_classes: int            # số lớp đầu ra = số ký hiệu + 1 (blank)
    img_height: int = 64        # chiều cao ảnh đầu vào (phải chia hết cho 16)
    in_channels: int = 1        # ảnh xám
    cnn_out: int = 512          # số chiều vector đặc trưng mỗi bước thời gian sau CNN
    rnn_hidden: int = 256       # số unit ẩn mỗi chiều của BiLSTM
    rnn_impl: str = "torch"     # "torch" (nn.LSTM, nhanh) | "scratch" (LSTM tự cài đặt)
    dropout: float = 0.2

    def to_dict(self) -> dict:
        return asdict(self)
