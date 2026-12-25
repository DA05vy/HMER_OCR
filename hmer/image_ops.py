"""Tiền xử lý ảnh dùng chung cho huấn luyện và suy luận.

Quy ước đầu vào mô hình: tensor (1, H, W), giá trị [0, 1], NÉT CHỮ SÁNG (1) trên NỀN TỐI (0).
Ảnh bất kỳ (nền trắng chữ đen, ảnh chụp, canvas RGBA...) đều được đưa về quy ước này,
cắt sát vùng có nét chữ, thêm viền và co giãn về chiều cao cố định, giữ tỉ lệ khung hình.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import torch
from PIL import Image, ImageFilter

ImageLike = Union[str, Path, Image.Image, np.ndarray]


def load_image(img: ImageLike) -> Image.Image:
    if isinstance(img, (str, Path)):
        with Image.open(img) as im:
            return im.copy()
    if isinstance(img, np.ndarray):
        return Image.fromarray(img)
    return img


def to_grayscale(img: Image.Image) -> Image.Image:
    """Chuyển về ảnh xám; ảnh có kênh alpha được ghép lên nền trắng."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return img.convert("L")


def otsu_threshold(arr: np.ndarray) -> int:
    """Tìm ngưỡng nhị phân hóa tối ưu theo thuật toán Otsu (cực đại hóa phương sai giữa 2 lớp)."""
    flat = np.asarray(arr, dtype=np.uint8).ravel()
    if flat.size == 0 or int(flat.min()) == int(flat.max()):
        return 127
    hist = np.bincount(flat, minlength=256).astype(np.float64)
    total = float(flat.size)
    bins = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)
    w1 = total - w0
    sum_total = float(np.dot(hist, bins))
    sum0 = np.cumsum(hist * bins)
    valid = (w0 > 0) & (w1 > 0)
    mu0 = np.zeros(256, dtype=np.float64)
    mu1 = np.zeros(256, dtype=np.float64)
    mu0[valid] = sum0[valid] / w0[valid]
    mu1[valid] = (sum_total - sum0[valid]) / w1[valid]
    between_var = w0 * w1 * (mu0 - mu1) ** 2
    between_var[~valid] = -1.0
    max_val = between_var.max()
    best = np.flatnonzero(np.isclose(between_var, max_val, rtol=0.0, atol=1e-12))
    return int(best[len(best) // 2])


def ink_array(
    img: ImageLike,
    denoise: bool = False,
    binarize: bool = False,
) -> np.ndarray:
    """Trả về mảng uint8 với nét chữ sáng trên nền tối.

    - denoise=True  : lọc Gaussian làm mượt nhiễu hạt (phù hợp ảnh chụp từ camera).
    - binarize=True : nhị phân hóa tự động Otsu tách nét bút khỏi nền giấy.
    """
    gray = to_grayscale(load_image(img))
    if denoise:
        gray = gray.filter(ImageFilter.GaussianBlur(radius=1.0))
    arr = np.asarray(gray, dtype=np.uint8)
    light_bg = float(np.median(arr)) > 127.0

    if binarize:
        # Ảnh gần như đồng nhất (bảng trống / giấy trắng) -> không khuếch đại nhiễu
        if int(arr.max()) - int(arr.min()) < 15:
            return np.zeros_like(arr)
        thresh = otsu_threshold(arr)
        mask = (arr <= thresh) if light_bg else (arr > thresh)
        return np.where(mask, 255, 0).astype(np.uint8)

    # Nền chiếm đa số pixel -> trung vị sáng nghĩa là nền trắng, cần đảo màu.
    # Với nền tối nhưng không đen tuyệt đối (như ảnh bảng đen xanh #14261d), trừ đi mức nền để nền về 0.
    median_val = float(np.median(arr))
    if light_bg:
        arr = 255 - arr
        bg = 255.0 - median_val
    else:
        bg = median_val
    if bg > 5.0 and bg < 120.0:
        arr = np.clip((arr.astype(np.float32) - bg) * (255.0 / max(1.0, 255.0 - bg)), 0, 255).astype(np.uint8)
    return arr


def has_ink(arr: np.ndarray, threshold: int = 40) -> bool:
    """Kiểm tra mảng nét chữ (nét sáng trên nền tối) có chứa nét vẽ hay không."""
    return bool((arr > threshold).any())


def crop_to_ink(arr: np.ndarray, threshold: int = 40) -> np.ndarray:
    """Cắt sát vùng có nét chữ (arr: nét sáng trên nền tối)."""
    mask = arr > threshold
    if not mask.any():
        return arr
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return arr[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]


def ink_to_tensor(
    arr: np.ndarray,
    img_height: int = 64,
    pad_ratio: float = 0.08,
    max_width: int = 2048,
) -> torch.Tensor:
    """Mảng nét chữ (nét sáng trên nền tối) -> tensor (1, img_height, W) miền [0, 1]."""
    arr = crop_to_ink(arr)
    pad = max(2, int(round(arr.shape[0] * pad_ratio)))
    arr = np.pad(arr, ((pad, pad), (pad, pad)), constant_values=0)
    h, w = arr.shape
    new_w = int(round(w * img_height / h))
    new_w = int(np.clip(new_w, 4, max_width))
    resized = Image.fromarray(arr).resize((new_w, img_height), Image.BILINEAR)
    tensor = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0)
    return tensor.unsqueeze(0)


def preprocess_image(
    img: ImageLike,
    img_height: int = 64,
    pad_ratio: float = 0.08,
    max_width: int = 2048,
    denoise: bool = False,
    binarize: bool = False,
) -> torch.Tensor:
    """Ảnh -> tensor (1, img_height, W) sẵn sàng đưa vào CRNN."""
    arr = ink_array(img, denoise=denoise, binarize=binarize)
    return ink_to_tensor(arr, img_height=img_height, pad_ratio=pad_ratio, max_width=max_width)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Chuyển tensor (1, H, W) miền [0, 1] về ảnh xám PIL để hiển thị trực quan."""
    arr = (tensor.squeeze(0).detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def min_ctc_frames(token_ids_or_tokens) -> int:
    """Số bước thời gian tối thiểu để CTC có thể căn chỉnh nhãn:
    độ dài nhãn + số cặp token lặp liền nhau (cần chèn blank ở giữa)."""
    seq = list(token_ids_or_tokens)
    repeats = sum(1 for a, b in zip(seq, seq[1:]) if a == b)
    return len(seq) + repeats


def pad_for_ctc(x: torch.Tensor, tokens, downsample: int = 4) -> torch.Tensor:
    """Đệm thêm bên phải nếu ảnh quá hẹp so với độ dài nhãn."""
    min_w = (min_ctc_frames(tokens) + 1) * downsample
    if x.shape[-1] < min_w:
        x = torch.nn.functional.pad(x, (0, min_w - x.shape[-1]), value=0.0)
    return x
