"""Module 2 - Sequence Modeling (BiLSTM).

Cung cấp 2 cách cài đặt có cùng giao diện:
  * impl="torch"  : dùng nn.LSTM (cuDNN) - nhanh, dùng khi huấn luyện thật.
  * impl="scratch": LSTM tự cài đặt từ các phép nhân ma trận và hàm kích hoạt,
                    đúng công thức gốc - phục vụ mục tiêu "build from scratch".

Công thức một bước LSTM (cài trong LSTMCellScratch):
    i_t = sigmoid(W_xi x_t + W_hi h_{t-1} + b_i)      cổng vào
    f_t = sigmoid(W_xf x_t + W_hf h_{t-1} + b_f)      cổng quên
    g_t = tanh   (W_xg x_t + W_hg h_{t-1} + b_g)      ứng viên bộ nhớ
    o_t = sigmoid(W_xo x_t + W_ho h_{t-1} + b_o)      cổng ra
    c_t = f_t * c_{t-1} + i_t * g_t
    h_t = o_t * tanh(c_t)

Hai cách cài đặt cho kết quả giống hệt nhau khi dùng chung trọng số
(xem BiLSTMScratch.load_from_torch và tests/test_model.py).

Tất cả tensor chuỗi có dạng (T, B, D); `lengths` (B,) là số bước hợp lệ của từng mẫu
(các ảnh trong batch có chiều rộng khác nhau nên được đệm thêm).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def reverse_padded(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Đảo ngược chuỗi theo thời gian, chỉ trong phạm vi độ dài hợp lệ của từng mẫu.

    x: (T, B, D), lengths: (B,). Phần đệm (t >= length) giữ nguyên vị trí.
    """
    t_max, batch = x.shape[0], x.shape[1]
    steps = torch.arange(t_max, device=x.device).unsqueeze(1).expand(t_max, batch)
    lens = lengths.to(x.device).unsqueeze(0)
    index = torch.where(steps < lens, lens - 1 - steps, steps)
    return x.gather(0, index.unsqueeze(-1).expand_as(x))


class LSTMCellScratch(nn.Module):
    """Một ô LSTM. 4 cổng được gộp chung trong một ma trận (thứ tự i, f, g, o như PyTorch)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.input_proj = nn.Linear(input_size, 4 * hidden_size)                # W_x x + b
        self.hidden_proj = nn.Linear(hidden_size, 4 * hidden_size, bias=False)  # W_h h
        self.reset_parameters()

    def reset_parameters(self) -> None:
        k = 1.0 / math.sqrt(self.hidden_size)
        for p in self.parameters():
            nn.init.uniform_(p, -k, k)
        # Khởi tạo bias cổng quên = 1 giúp gradient truyền xa hơn ở đầu quá trình huấn luyện
        with torch.no_grad():
            self.input_proj.bias[self.hidden_size: 2 * self.hidden_size].fill_(1.0)

    def forward(self, x_proj_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        """x_proj_t: (B, 4H) = input_proj(x_t) đã tính trước; state = (h, c) mỗi cái (B, H)."""
        h_prev, c_prev = state
        gates = x_proj_t + self.hidden_proj(h_prev)
        i, f, g, o = gates.chunk(4, dim=-1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, c


class LSTMLayerScratch(nn.Module):
    """LSTM một chiều chạy qua toàn bộ chuỗi (vòng lặp theo thời gian)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.cell = LSTMCellScratch(input_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_max, batch, _ = x.shape
        hidden = self.cell.hidden_size
        # Phần phụ thuộc x_t không phụ thuộc h_{t-1} nên tính một lần cho mọi t (tăng tốc)
        x_proj = self.cell.input_proj(x)  # (T, B, 4H)
        h = x_proj.new_zeros(batch, hidden)
        c = x_proj.new_zeros(batch, hidden)
        outputs = []
        for t in range(t_max):
            h, c = self.cell(x_proj[t], (h, c))
            outputs.append(h)
        return torch.stack(outputs, dim=0)  # (T, B, H)


class BiLSTMScratch(nn.Module):
    """LSTM hai chiều: một LSTM đọc trái->phải, một LSTM đọc phải->trái, nối kết quả."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.forward_layer = LSTMLayerScratch(input_size, hidden_size)
        self.backward_layer = LSTMLayerScratch(input_size, hidden_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        out_fwd = self.forward_layer(x)
        # Đảo chuỗi trong phạm vi hợp lệ để chiều ngược bắt đầu từ ký hiệu cuối, không phải phần đệm
        out_bwd = reverse_padded(self.backward_layer(reverse_padded(x, lengths)), lengths)
        return torch.cat([out_fwd, out_bwd], dim=-1)  # (T, B, 2H)

    @torch.no_grad()
    def load_from_torch(self, lstm: nn.LSTM) -> None:
        """Sao chép trọng số từ nn.LSTM(bidirectional=True, num_layers=1)."""
        for layer, suffix in ((self.forward_layer, ""), (self.backward_layer, "_reverse")):
            cell = layer.cell
            cell.input_proj.weight.copy_(getattr(lstm, f"weight_ih_l0{suffix}"))
            cell.input_proj.bias.copy_(
                getattr(lstm, f"bias_ih_l0{suffix}") + getattr(lstm, f"bias_hh_l0{suffix}")
            )
            cell.hidden_proj.weight.copy_(getattr(lstm, f"weight_hh_l0{suffix}"))


class BidirectionalLSTM(nn.Module):
    """BiLSTM + Linear (đúng như khối "Bidirectional LSTM" trong bài báo CRNN).

    (T, B, input_size) -> (T, B, output_size)
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int, impl: str = "torch"):
        super().__init__()
        if impl not in ("torch", "scratch"):
            raise ValueError("impl phải là 'torch' hoặc 'scratch'")
        self.impl = impl
        if impl == "torch":
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers=1, bidirectional=True)
        else:
            self.rnn = BiLSTMScratch(input_size, hidden_size)
        self.linear = nn.Linear(2 * hidden_size, output_size)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        t_max, batch, _ = x.shape
        if lengths is None:
            lengths = torch.full((batch,), t_max, dtype=torch.long, device=x.device)
        if self.impl == "torch":
            packed = pack_padded_sequence(x, lengths.cpu().long(), enforce_sorted=False)
            out, _ = self.rnn(packed)
            out, _ = pad_packed_sequence(out, total_length=t_max)
        else:
            out = self.rnn(x, lengths)
        return self.linear(out)
