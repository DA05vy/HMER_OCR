"""Sinh dữ liệu biểu thức toán viết tay tổng hợp (synthetic) cho CRNN + CTC.

Bộ Kaggle "Handwritten Math Symbols" chỉ gồm ảnh TỪNG ký hiệu riêng lẻ (45x45),
trong khi CRNN cần ảnh CẢ BIỂU THỨC kèm chuỗi nhãn. Module này:
  1. ExpressionGenerator : sinh ngẫu nhiên chuỗi token theo các dạng bài
                           (phương trình bậc 1, bậc 2, biểu thức số học, bất phương trình...).
  2. SymbolSource        : cung cấp ảnh từng ký hiệu
                           - KaggleSymbolSource: ảnh viết tay thật từ bộ Kaggle
                           - FontSymbolSource  : vẽ bằng font chữ viết tay có sẵn trong máy
                                                 (Ink Free, Segoe Print...) để chạy thử ngay.
  3. ExpressionRenderer  : ghép các ký hiệu thành ảnh biểu thức (co giãn, lệch dòng,
                           số mũ thu nhỏ + nâng lên, xoay, nhiễu...).
  4. SyntheticExpressionDataset : torch Dataset trả về (ảnh tensor, nhãn id, nhãn text).
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import Dataset

from ..image_ops import pad_for_ctc, preprocess_image
from ..vocab import DEFAULT_TOKENS, VIRTUAL_TOKENS, Vocab

# --------------------------------------------------------------------------------------
# Ánh xạ tên thư mục của bộ Kaggle (xainano/handwrittenmathsymbols) -> token
# --------------------------------------------------------------------------------------
KAGGLE_FOLDER_TO_TOKEN = {
    **{str(d): str(d) for d in range(10)},
    "X": "x", "x": "x", "y": "y", "z": "z",
    "+": "+", "-": "-", "times": "*", "div": "/", "forward_slash": "/", "=": "=",
    "(": "(", ")": ")",
    ",": ",", "!": "!",
    "sqrt": "sqrt", "sin": "sin", "cos": "cos", "tan": "tan", "log": "log", "pi": "pi",
    "lt": "<", "gt": ">", "leq": "<=", "geq": ">=", "neq": "!=",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _pick(rng: np.random.Generator, seq: Sequence):
    return seq[int(rng.integers(len(seq)))]


def crop_dark_ink(arr: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Cắt sát nét chữ của ảnh nền trắng - chữ tối."""
    mask = arr < threshold
    if not mask.any():
        return arr
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return arr[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]


# ======================================================================================
# 1. Nguồn ảnh ký hiệu
# ======================================================================================
class SymbolSource(ABC):
    """Trả về ảnh một ký hiệu: mảng uint8, nền trắng (255), nét tối, đã cắt sát."""

    @property
    @abstractmethod
    def tokens(self) -> set[str]:
        ...

    @abstractmethod
    def sample(self, token: str, rng: np.random.Generator) -> np.ndarray:
        ...


class KaggleSymbolSource(SymbolSource):
    """Đọc bộ Handwritten Math Symbols (Kaggle).

    Cấu trúc thư mục mong đợi:  <root>/extracted_images/<tên ký hiệu>/*.jpg
    (hoặc <root>/<tên ký hiệu>/*.jpg). Ảnh của mỗi lớp được chia cố định thành
    phần train/val theo `val_ratio` để tập kiểm định dùng nét chữ chưa thấy khi huấn luyện.
    """

    def __init__(
        self,
        root: str | Path,
        wanted_tokens: Optional[Iterable[str]] = None,
        max_per_class: Optional[int] = 2000,
        split: str = "train",
        val_ratio: float = 0.1,
        seed: int = 0,
        verbose: bool = True,
    ):
        root = Path(root)
        if (root / "extracted_images").is_dir():
            root = root / "extracted_images"
        if not root.is_dir():
            raise FileNotFoundError(
                f"Không tìm thấy thư mục dữ liệu Kaggle: {root}. "
                "Tải tại https://www.kaggle.com/datasets/xainano/handwrittenmathsymbols"
            )
        if split not in ("train", "val", "all"):
            raise ValueError("split phải là 'train', 'val' hoặc 'all'")
        wanted = set(wanted_tokens) if wanted_tokens else None
        # Lưu theo từng nhóm thư mục gốc để các dạng ký hiệu khác nhau cùng 1 token
        # (ví dụ 'div' ÷ và 'forward_slash' / cùng ánh xạ sang '/') được chọn cân bằng 50/50
        self._groups: dict[str, list[list[np.ndarray]]] = {}

        for folder in sorted(os.listdir(root)):
            token = KAGGLE_FOLDER_TO_TOKEN.get(folder)
            if token is None or (wanted is not None and token not in wanted):
                continue
            files = sorted(f for f in (root / folder).iterdir() if f.suffix.lower() in IMAGE_EXTS)
            order = np.random.default_rng(seed).permutation(len(files))
            files = [files[i] for i in order]
            n_val = int(round(len(files) * val_ratio))
            if split == "train":
                files = files[n_val:]
            elif split == "val":
                files = files[:n_val]
            if max_per_class:
                files = files[:max_per_class]
            crops = []
            for f in files:
                with Image.open(f) as im:
                    crops.append(crop_dark_ink(np.asarray(im.convert("L"), dtype=np.uint8)))
            if crops:
                self._groups.setdefault(token, []).append(crops)
            if verbose:
                print(f"  [Kaggle/{split}] {folder:>14} -> {token!r:7} : {len(crops)} ảnh")

        if not self._groups:
            raise RuntimeError(f"Không đọc được ảnh ký hiệu nào trong {root}")

    @property
    def tokens(self) -> set[str]:
        return set(self._groups)

    def sample(self, token: str, rng: np.random.Generator) -> np.ndarray:
        groups = self._groups[token]
        images = groups[0] if len(groups) == 1 else groups[int(rng.integers(len(groups)))]
        return images[int(rng.integers(len(images)))]


class MixedSymbolSource(SymbolSource):
    """Kết hợp nguồn viết tay thật (chính) và nguồn font viết tay (phụ) theo tỉ lệ chọn."""

    def __init__(self, primary: SymbolSource, secondary: SymbolSource, secondary_prob: float = 0.15):
        self.primary = primary
        self.secondary = secondary
        self.secondary_prob = float(np.clip(secondary_prob, 0.0, 1.0))
        self._tokens = primary.tokens | secondary.tokens

    @property
    def tokens(self) -> set[str]:
        return set(self._tokens)

    def sample(self, token: str, rng: np.random.Generator) -> np.ndarray:
        in_p = token in self.primary.tokens
        in_s = token in self.secondary.tokens
        if in_p and in_s:
            use_sec = rng.random() < self.secondary_prob
            return self.secondary.sample(token, rng) if use_sec else self.primary.sample(token, rng)
        if in_p:
            return self.primary.sample(token, rng)
        return self.secondary.sample(token, rng)


# Font chữ viết tay có sẵn trên Windows (và một số font dự phòng trên Linux/macOS)
HANDWRITING_FONTS = ["Inkfree.ttf", "segoepr.ttf", "segoeprb.ttf", "segoesc.ttf", "comic.ttf"]
SYMBOL_FONTS = ["seguisym.ttf", "arial.ttf", "cambria.ttc", "segoeui.ttf", "DejaVuSans.ttf"]
# Ký hiệu cần vẽ bằng glyph Unicode (font viết tay thường không có các glyph này)
TOKEN_GLYPHS = {"*": "×", "/": "÷", "sqrt": "√", "pi": "π", "<=": "≤", ">=": "≥", "!=": "≠"}


def find_fonts(names: Sequence[str]) -> list[str]:
    windir = Path(os.environ.get("WINDIR", "C:/Windows"))
    dirs = [
        windir / "Fonts",
        Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts"),
    ]
    found = []
    for name in names:
        for d in dirs:
            if not d.is_dir():
                continue
            direct = d / name
            if direct.is_file():
                found.append(str(direct))
                break
            if not str(d).lower().startswith(str(windir).lower()):
                matches = list(d.rglob(name))
                if matches:
                    found.append(str(matches[0]))
                    break
    return found


class FontSymbolSource(SymbolSource):
    """Vẽ ký hiệu bằng font chữ (dùng để chạy thử pipeline khi chưa có dữ liệu Kaggle)."""

    def __init__(
        self,
        handwriting_fonts: Optional[Sequence[str]] = None,
        symbol_fonts: Optional[Sequence[str]] = None,
        font_size_range: tuple[int, int] = (44, 72),
    ):
        self.hand_fonts = list(handwriting_fonts or find_fonts(HANDWRITING_FONTS))
        self.symbol_fonts = list(symbol_fonts or find_fonts(SYMBOL_FONTS))
        if not self.hand_fonts and not self.symbol_fonts:
            raise RuntimeError("Không tìm thấy font nào. Hãy truyền đường dẫn font .ttf thủ công.")
        self.hand_fonts = self.hand_fonts or self.symbol_fonts
        self.symbol_fonts = self.symbol_fonts or self.hand_fonts
        self.font_size_range = font_size_range
        self._cache: dict = {}

    def __getstate__(self):  # đối tượng font không pickle được -> bỏ cache khi gửi sang worker
        state = self.__dict__.copy()
        state["_cache"] = {}
        return state

    @property
    def tokens(self) -> set[str]:
        return set(DEFAULT_TOKENS) - VIRTUAL_TOKENS

    def _font(self, path: str, size: int):
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size)
        return self._cache[key]

    def sample(self, token: str, rng: np.random.Generator) -> np.ndarray:
        text = TOKEN_GLYPHS.get(token, token)
        fonts = self.symbol_fonts if token in TOKEN_GLYPHS else self.hand_fonts
        size = int(rng.integers(self.font_size_range[0], self.font_size_range[1] + 1))
        font = self._font(_pick(rng, fonts), size)
        stroke_w = int(rng.integers(0, 2))
        canvas = Image.new("L", (size * (len(text) + 2) + 60, size * 2 + 40), 255)
        draw = ImageDraw.Draw(canvas)
        # Với hàm 3 chữ (sin/cos/tan/log), đôi khi vẽ từng chữ cái tách nhẹ nhau để mô phỏng viết tay bằng chuột
        if token in ("sin", "cos", "tan", "log") and rng.random() < 0.45:
            x = 20
            for ch in text:
                y = 20 + int(rng.integers(-3, 4))
                draw.text((x, y), ch, fill=0, font=font, stroke_width=stroke_w, stroke_fill=0)
                bbox = draw.textbbox((x, y), ch, font=font, stroke_width=stroke_w)
                ch_w = max(4, bbox[2] - bbox[0])
                x += ch_w + int(rng.integers(max(1, size // 14), max(3, size // 4)))
        else:
            draw.text((20, 20), text, fill=0, font=font, stroke_width=stroke_w, stroke_fill=0)
        canvas = canvas.rotate(float(rng.uniform(-6, 6)), resample=Image.BILINEAR, fillcolor=255)
        return crop_dark_ink(np.asarray(canvas, dtype=np.uint8))


# ======================================================================================
# 2. Sinh chuỗi token biểu thức
# ======================================================================================
def _digits(n: int) -> list[str]:
    return list(str(abs(int(n))))


def _number(n: int) -> list[str]:
    return (["-"] if n < 0 else []) + _digits(n)


def _poly(terms: Sequence[tuple[int, Sequence[str]]]) -> list[str]:
    """[(3, ['x','^','2']), (-1, ['x']), (5, [])] -> 3x^2 - x + 5 (dạng token)."""
    out: list[str] = []
    for coef, var in terms:
        if coef == 0:
            continue
        mag = abs(coef)
        body = ([] if (mag == 1 and var) else _digits(mag)) + list(var)
        if not out:
            out += (["-"] if coef < 0 else []) + body
        else:
            out += ["-" if coef < 0 else "+"] + body
    return out or ["0"]


def _nonzero(rng: np.random.Generator, lo: int, hi: int) -> int:
    while True:
        v = int(rng.integers(lo, hi + 1))
        if v != 0:
            return v


class ExpressionGenerator:
    """Sinh ngẫu nhiên chuỗi token theo các dạng bài toán phổ thông."""

    def __init__(
        self,
        available_tokens: Optional[Iterable[str]] = None,
        weights: Optional[dict[str, float]] = None,
        max_tokens: int = 24,
    ):
        self.templates: dict[str, tuple[Callable, float]] = {
            "simple_arith": (self._simple_arith, 2.0),
            "simple_eq": (self._simple_eq, 2.2),
            "linear": (self._linear, 2.2),
            "linear_both": (self._linear_both, 1.2),
            "quadratic": (self._quadratic_roots, 2.5),
            "quadratic_random": (self._quadratic_random, 1.0),
            "paren": (self._paren, 1.2),
            "rational": (self._rational, 1.1),
            "arithmetic": (self._arithmetic, 1.6),
            "arithmetic_paren": (self._arithmetic_paren, 0.9),
            "power": (self._power, 1.2),
            "sqrt": (self._sqrt, 2.0),
            "inequality": (self._inequality, 2.8),
            "two_var": (self._two_var, 0.8),
            "pi_expr": (self._pi_expr, 1.8),
            "func": (self._func, 2.6),
            "decimal": (self._decimal, 1.8),
            "factorial": (self._factorial, 1.6),
            "free_combo": (self._free_combo, 2.8),
            "random_seq": (self._random_seq, 2.2),
        }
        if weights:
            for name, w in weights.items():
                fn, _ = self.templates[name]
                self.templates[name] = (fn, float(w))
        self.available = (set(available_tokens) | VIRTUAL_TOKENS) if available_tokens else None
        self.max_tokens = max_tokens
        names = [n for n, (_, w) in self.templates.items() if w > 0]
        probs = np.array([self.templates[n][1] for n in names], dtype=np.float64)
        self._names, self._probs = names, probs / probs.sum()

    def sample(self, rng: np.random.Generator) -> list[str]:
        for _ in range(100):
            name = self._names[int(rng.choice(len(self._names), p=self._probs))]
            tokens = self.templates[name][0](rng)
            if len(tokens) <= self.max_tokens and (
                self.available is None or all(t in self.available for t in tokens)
            ):
                return tokens
        raise RuntimeError("Không sinh được biểu thức phù hợp với tập ký hiệu hiện có")

    # ---- các dạng bài ----
    @staticmethod
    def _var(rng):
        return _pick(rng, ["x", "x", "x", "x", "y", "z"])

    def _simple_arith(self, rng):  # biểu thức ngắn hay viết thử: 2+3, 5*4, 8/2, 1+2=3
        a = int(rng.integers(1, 20))
        b = int(rng.integers(1, 20))
        op = _pick(rng, ["+", "-", "*", "/"])
        tokens = _digits(a) + [op] + _digits(b)
        if rng.random() < 0.25:
            c = int(rng.integers(0, 30))
            tokens += ["="] + _digits(c)
        return tokens

    def _simple_eq(self, rng):  # phương trình ngắn gọn hay viết tay: 2x=6, x+3=7, 2x+3=7, x^2-4=0
        v = self._var(rng)
        r = rng.random()
        if r < 0.28:  # ax = c
            a, c = _nonzero(rng, 2, 9), int(rng.integers(1, 30))
            return _digits(a) + [v, "="] + _digits(c)
        if r < 0.62:  # x ± b = c  hoặc  ax ± b = c (số nhỏ 1 chữ số)
            a = _pick(rng, [1, 1, 2, 3, 4, 5])
            b = _nonzero(rng, -9, 9)
            c = int(rng.integers(0, 20))
            return _poly([(a, [v]), (b, [])]) + ["="] + _digits(c)
        # x^2 - c = 0 hoặc x^2 + bx + c = 0 (hệ số nhỏ)
        if rng.random() < 0.4:
            c = _pick(rng, [1, 4, 9, 16, 25])
            return [v, "^", "2", "-"] + _digits(c) + ["=", "0"]
        r1, r2 = int(rng.integers(-5, 6)), int(rng.integers(-5, 6))
        return _poly([(1, [v, "^", "2"]), (-(r1 + r2), [v]), (r1 * r2, [])]) + ["=", "0"]

    def _rational(self, rng):  # phương trình chứa phép chia: 1/(x-1)=2, x/2=3, (x+1)/3=4
        v = self._var(rng)
        r = rng.random()
        if r < 0.45:
            a = int(rng.integers(1, 10))
            b = _nonzero(rng, -6, 6)
            c = int(rng.integers(1, 10))
            return _digits(a) + ["/", "(", v, "-" if b < 0 else "+"] + _digits(b) + [")", "="] + _digits(c)
        if r < 0.75:
            d = int(rng.integers(2, 10))
            c = int(rng.integers(1, 15))
            return [v, "/"] + _digits(d) + ["="] + _digits(c)
        b = _nonzero(rng, -9, 9)
        d = int(rng.integers(2, 9))
        c = int(rng.integers(1, 12))
        return ["(", v, "-" if b < 0 else "+"] + _digits(b) + [")", "/"] + _digits(d) + ["="] + _digits(c)

    def _linear(self, rng):  # ax + b = c
        v = self._var(rng)
        a, b, c = _nonzero(rng, -12, 12), int(rng.integers(-20, 21)), int(rng.integers(-30, 31))
        return _poly([(a, [v]), (b, [])]) + ["="] + _number(c)

    def _linear_both(self, rng):  # ax + b = cx + d
        v = self._var(rng)
        a = _nonzero(rng, -9, 9)
        c = _nonzero(rng, -9, 9)
        b, d = int(rng.integers(-20, 21)), int(rng.integers(-20, 21))
        return _poly([(a, [v]), (b, [])]) + ["="] + _poly([(c, [v]), (d, [])])

    def _quadratic_roots(self, rng):  # a(x - r1)(x - r2) khai triển -> nghiệm nguyên
        r1, r2 = int(rng.integers(-9, 10)), int(rng.integers(-9, 10))
        a = _pick(rng, [1, 1, 1, -1, 2, 3])
        b, c = -a * (r1 + r2), a * r1 * r2
        return _poly([(a, ["x", "^", "2"]), (b, ["x"]), (c, [])]) + ["=", "0"]

    def _quadratic_random(self, rng):
        a = _nonzero(rng, -5, 5)
        b, c = int(rng.integers(-15, 16)), int(rng.integers(-20, 21))
        rhs = _number(int(rng.integers(-10, 11))) if rng.random() < 0.3 else ["0"]
        return _poly([(a, ["x", "^", "2"]), (b, ["x"]), (c, [])]) + ["="] + rhs

    def _paren(self, rng):  # a(x ± b) = c
        v = self._var(rng)
        a, b, c = _nonzero(rng, -9, 9), _nonzero(rng, -15, 15), int(rng.integers(-40, 41))
        head = (["-"] if a < 0 else []) + ([] if abs(a) == 1 else _digits(a))
        return head + ["(", v, "-" if b < 0 else "+"] + _digits(b) + [")", "="] + _number(c)

    def _arithmetic(self, rng):  # n op n op n
        n = int(rng.integers(2, 5))
        tokens = _digits(int(rng.integers(0, 100)))
        for _ in range(n - 1):
            tokens += [_pick(rng, ["+", "-", "*", "/"])] + _digits(int(rng.integers(1, 100)))
        return tokens

    def _arithmetic_paren(self, rng):  # (a op b) op c  hoặc  a op (b op c)
        a, b, c = (_digits(int(rng.integers(1, 50))) for _ in range(3))
        op1, op2 = _pick(rng, ["+", "-"]), _pick(rng, ["*", "/", "+", "-"])
        if rng.random() < 0.5:
            return ["("] + a + [op1] + b + [")", op2] + c
        return a + [op2, "("] + b + [op1] + c + [")"]

    def _power(self, rng):
        r = rng.random()
        v = self._var(rng)
        if r < 0.35:  # n^k op m
            return _digits(int(rng.integers(1, 13))) + ["^"] + _digits(int(rng.integers(2, 4))) + [
                _pick(rng, ["+", "-", "*"])
            ] + _digits(int(rng.integers(1, 50)))
        if r < 0.65:  # x^2 = c
            return [v, "^", "2", "="] + _digits(_pick(rng, [1, 4, 9, 16, 25, 36, 49, 64, 81, 100]))
        if r < 0.85:  # x^3 ± c = 0 hoặc x^3 ± ax = 0
            if rng.random() < 0.5:
                c = _pick(rng, [1, 8, 27, 64])
                return [v, "^", "3", _pick(rng, ["-", "+"])] + _digits(c) + ["=", "0"]
            a = _nonzero(rng, -6, 6)
            return _poly([(1, [v, "^", "3"]), (a, [v])]) + ["=", "0"]
        # x^k ± c = 0 (bậc 3 hoặc 4)
        deg = _pick(rng, ["3", "4"])
        c = int(rng.integers(1, 17))
        return [v, "^", deg, _pick(rng, ["-", "+"])] + _digits(c) + ["=", "0"]

    def _sqrt(self, rng):
        v = self._var(rng)
        r = rng.random()
        # ~25% dạng viết tắt không ngoặc (√x, √9, √x=3, √x+1=4, 2√x=6)
        if r < 0.25:
            sub = rng.random()
            n_val = _pick(rng, [2, 3, 4, 9, 16, 25, 36, 49, 64, 81])
            if sub < 0.20:  # √x hoặc √9
                return ["sqrt", v] if rng.random() < 0.55 else ["sqrt"] + _digits(n_val)
            if sub < 0.50:  # √x = c
                return ["sqrt", v, "="] + _digits(int(rng.integers(0, 13)))
            if sub < 0.78:  # √x ± b = c  hoặc  √n ± m
                op = _pick(rng, ["+", "-"])
                if rng.random() < 0.65:
                    return ["sqrt", v, op] + _digits(int(rng.integers(1, 10))) + ["="] + _digits(
                        int(rng.integers(1, 16))
                    )
                return ["sqrt"] + _digits(n_val) + [op] + _digits(int(rng.integers(1, 15)))
            # a√x = c hoặc a*√x = c
            a = int(rng.integers(2, 6))
            mul = ["*"] if rng.random() < 0.4 else []
            return _digits(a) + mul + ["sqrt", v, "="] + _digits(int(rng.integers(2, 18)))

        # ~75% dạng sqrt(...) — khi render sẽ tự vẽ cả kiểu gạch ngang trùm đầu (√[x+1]) lẫn kiểu √(x+1)
        if r < 0.37:  # biểu thức ngắn không có '=': √x, √9, √(x+1)
            if rng.random() < 0.45:
                return ["sqrt", "(", v, ")"]
            if rng.random() < 0.5:
                return ["sqrt", "("] + _digits(_pick(rng, [2, 3, 4, 9, 16, 25, 36, 49, 64, 81])) + [")"]
            b = _nonzero(rng, -9, 9)
            return ["sqrt", "(", v, "-" if b < 0 else "+"] + _digits(b) + [")"]
        if r < 0.55:  # sqrt(x) = c
            return ["sqrt", "(", v, ")", "="] + _digits(int(rng.integers(0, 13)))
        if r < 0.74:  # sqrt(x ± b) = c hoặc sqrt(ax ± b) = c
            b = _nonzero(rng, -9, 9)
            c = int(rng.integers(0, 10))
            if rng.random() < 0.65:
                return ["sqrt", "(", v, "-" if b < 0 else "+"] + _digits(b) + [")", "="] + _digits(c)
            a = int(rng.integers(2, 5))
            return ["sqrt", "("] + _digits(a) + [v, "-" if b < 0 else "+"] + _digits(b) + [")", "="] + _digits(c)
        if r < 0.87:  # sqrt(x) = x ± c hoặc sqrt(x^2 ± c) = d
            if rng.random() < 0.65:
                c = _nonzero(rng, -6, 6)
                return ["sqrt", "(", v, ")", "=", v, "-" if c < 0 else "+"] + _digits(c)
            c = int(rng.integers(1, 10))
            d = int(rng.integers(1, 10))
            return ["sqrt", "(", v, "^", "2", _pick(rng, ["+", "-"])] + _digits(c) + [")", "="] + _digits(d)
        if r < 0.94:  # a*sqrt(x) = c hoặc a sqrt(x) = c
            a = int(rng.integers(2, 6))
            c = int(rng.integers(2, 16))
            mul = ["*"] if rng.random() < 0.5 else []
            return _digits(a) + mul + ["sqrt", "(", v, ")", "="] + _digits(c)
        return ["sqrt", "("] + _digits(_pick(rng, [4, 9, 16, 25, 36, 49, 64, 81, 100, 2, 3])) + [
            ")", _pick(rng, ["+", "-", "*"])
        ] + _digits(int(rng.integers(1, 20)))

    def _inequality(self, rng):  # đa dạng cả dạng ngắn (x < 5, 2x <= 6) và ax + b < c
        v = self._var(rng)
        op = _pick(rng, ["<", ">", "<=", ">=", "!="])
        r = rng.random()
        if r < 0.25:  # x < 5
            return [v, op] + _number(int(rng.integers(-15, 21)))
        if r < 0.50:  # 2x <= 6
            a = _nonzero(rng, -9, 9)
            return _poly([(a, [v])]) + [op] + _number(int(rng.integers(-20, 21)))
        a, b, c = _nonzero(rng, -9, 9), int(rng.integers(-20, 21)), int(rng.integers(-20, 21))
        return _poly([(a, [v]), (b, [])]) + [op] + _number(c)

    def _two_var(self, rng):  # ax + by = c, ay + bz = c, ax + bz = c
        v1, v2 = _pick(rng, [("x", "y"), ("x", "y"), ("y", "z"), ("x", "z")])
        a, b, c = _nonzero(rng, -9, 9), _nonzero(rng, -9, 9), int(rng.integers(-20, 21))
        return _poly([(a, [v1]), (b, [v2])]) + ["="] + _number(c)

    def _pi_expr(self, rng):  # đa dạng ngữ cảnh cho pi (độc lập, hệ số, phân số, phương trình, cộng trừ)
        r = rng.random()
        v = self._var(rng)
        if r < 0.14:  # pi đứng độc lập hoặc có dấu trừ
            return ["-", "pi"] if rng.random() < 0.25 else ["pi"]
        if r < 0.34:  # 2*pi, 3pi, pi/2, 2pi/3
            a = int(rng.integers(2, 10))
            d = _pick(rng, [2, 3, 4, 6])
            sub = rng.random()
            if sub < 0.35:
                return _digits(a) + ["*", "pi"]
            if sub < 0.65:
                return _digits(a) + ["pi"]
            if sub < 0.85:
                return ["pi", "/"] + _digits(d)
            return _digits(a) + ["pi", "/"] + _digits(d)
        if r < 0.62:  # 2pi + 1, 2*pi - 3, pi + 4, pi/2 + 1
            op = _pick(rng, ["+", "-"])
            b = int(rng.integers(1, 15))
            sub = rng.random()
            if sub < 0.35:
                return _digits(int(rng.integers(2, 10))) + ["pi", op] + _digits(b)
            if sub < 0.70:
                return _digits(int(rng.integers(2, 10))) + ["*", "pi", op] + _digits(b)
            if sub < 0.85:
                return ["pi", op] + _digits(b)
            return ["pi", "/"] + _digits(_pick(rng, [2, 3, 4, 6])) + [op] + _digits(b)
        if r < 0.86:  # x = pi, x = pi/2, x + pi = 5, 2x = pi
            sub = rng.random()
            if sub < 0.35:
                return [v, "=", "pi"]
            if sub < 0.65:
                return [v, "=", "pi", "/"] + _digits(_pick(rng, [2, 3, 4, 6]))
            if sub < 0.85:
                return [v, _pick(rng, ["+", "-"]), "pi", "="] + _number(int(rng.integers(-9, 15)))
            return _digits(int(rng.integers(2, 6))) + [v, "=", "pi"]
        # sin(pi/6), cos(pi), 2*pi*3
        if rng.random() < 0.6:
            fn = _pick(rng, ["sin", "cos", "tan"])
            if rng.random() < 0.5:
                return [fn, "(", "pi", ")"]
            return [fn, "(", "pi", "/"] + _digits(_pick(rng, [2, 3, 4, 6])) + [")"]
        return _digits(int(rng.integers(2, 10))) + ["pi", "*"] + _digits(int(rng.integers(1, 10)))

    def _func(self, rng):  # đa dạng biểu thức & phương trình chứa sin, cos, tan, log
        v = self._var(rng)
        if rng.random() < 0.72:
            fn = _pick(rng, ["sin", "cos", "tan"])
            r = rng.random()
            rhs = _pick(rng, [["0"], ["1"], ["-", "1"], ["1", "/", "2"], ["-", "1", "/", "2"]])
            if r < 0.18:  # sin(x)
                return [fn, "(", v, ")"]
            if r < 0.48:  # sin(x) = 0 / 1 / 1/2
                return [fn, "(", v, ")", "="] + rhs
            if r < 0.76:  # 2*sin(x) - 1 = 0  hoặc  2sin(x) = 1
                a = int(rng.integers(2, 7))
                mul = ["*"] if rng.random() < 0.55 else []
                if rng.random() < 0.55:
                    b = _nonzero(rng, -5, 5)
                    return _digits(a) + mul + [fn, "(", v, ")", "-" if b < 0 else "+"] + _digits(b) + ["=", "0"]
                return _digits(a) + mul + [fn, "(", v, ")", "="] + _number(int(rng.integers(-5, 6)))
            # sin(2x) = 0 hoặc cos(x + 1) = 0
            if rng.random() < 0.5:
                a = int(rng.integers(2, 5))
                return [fn, "("] + _digits(a) + [v, ")", "="] + rhs
            b = _nonzero(rng, -5, 5)
            return [fn, "(", v, "-" if b < 0 else "+"] + _digits(b) + [")", "="] + rhs

        # log (~28% của _func -> tương đương mỗi hàm lượng giác ~24%)
        r = rng.random()
        if r < 0.20:  # log(x) hoặc log(n) + m
            if rng.random() < 0.5:
                return ["log", "(", v, ")"]
            return ["log", "("] + _digits(int(rng.integers(1, 20))) + [")", _pick(rng, ["+", "-"])] + _digits(
                int(rng.integers(1, 10))
            )
        if r < 0.50:  # log(x) = c
            return ["log", "(", v, ")", "="] + _digits(int(rng.integers(0, 10)))
        if r < 0.80:  # log(x + b) = c hoặc log(ax - b) = c
            b = _nonzero(rng, -9, 9)
            c = int(rng.integers(0, 7))
            if rng.random() < 0.5:
                return ["log", "(", v, "-" if b < 0 else "+"] + _digits(b) + [")", "="] + _digits(c)
            a = int(rng.integers(2, 6))
            return ["log", "("] + _digits(a) + [v, "-" if b < 0 else "+"] + _digits(b) + [")", "="] + _digits(c)
        # a*log(x) = c
        a = int(rng.integers(2, 6))
        mul = ["*"] if rng.random() < 0.55 else []
        return _digits(a) + mul + ["log", "(", v, ")", "="] + _digits(int(rng.integers(0, 10)))

    @staticmethod
    def _dec_num(rng, max_int: int = 19, max_frac_digits: int = 2) -> list[str]:
        whole = int(rng.integers(0, max_int + 1))
        n_frac = int(rng.integers(1, max_frac_digits + 1))
        frac = int(rng.integers(1, 10 ** n_frac))
        frac_str = str(frac).zfill(n_frac).rstrip("0") or "5"
        return _digits(whole) + [","] + list(frac_str)

    def _decimal(self, rng):  # biểu thức & phương trình chứa số thập phân dùng dấu phẩy ','
        v = self._var(rng)
        r = rng.random()
        if r < 0.45:  # 2,5 + 1,5  hoặc  3,4 * 2
            a = self._dec_num(rng, 15, 2)
            op = _pick(rng, ["+", "-", "*", "/"])
            b = self._dec_num(rng, 12, 1) if rng.random() < 0.7 else _digits(int(rng.integers(2, 15)))
            return a + [op] + b
        if r < 0.80:  # 0,5x + 2 = 4  hoặc  1,5x - 2,5 = 5
            a = self._dec_num(rng, 9, 1)
            b = self._dec_num(rng, 9, 1) if rng.random() < 0.45 else _digits(int(rng.integers(1, 15)))
            c = self._dec_num(rng, 15, 1) if rng.random() < 0.35 else _digits(int(rng.integers(0, 20)))
            op = _pick(rng, ["+", "-"])
            return a + [v, op] + b + ["="] + c
        # x + 2,5 = 6  hoặc  2x = 3,5
        if rng.random() < 0.5:
            return [v, _pick(rng, ["+", "-"])] + self._dec_num(rng, 12, 1) + ["="] + _digits(int(rng.integers(1, 20)))
        return _digits(int(rng.integers(2, 9))) + [v, "="] + self._dec_num(rng, 15, 1)

    def _factorial(self, rng):  # biểu thức & phương trình chứa giai thừa '!'
        v = self._var(rng)
        r = rng.random()
        if r < 0.25:  # 5!
            return _digits(int(rng.integers(1, 10))) + ["!"]
        if r < 0.65:  # 4! + 3!, 5! - 2!, 6! / 4!, 3! * 2
            a = int(rng.integers(1, 9))
            b = int(rng.integers(1, 8))
            op = _pick(rng, ["+", "-", "*", "/"])
            if rng.random() < 0.65:
                return _digits(a) + ["!", op] + _digits(b) + ["!"]
            return _digits(a) + ["!", op] + _digits(int(rng.integers(1, 20)))
        if r < 0.82:  # (2 + 3)!  hoặc  (5 - 2)!
            a = int(rng.integers(1, 6))
            b = int(rng.integers(1, 5))
            return ["("] + _digits(a) + ["+"] + _digits(b) + [")", "!"]
        # 3! + 2x = 10  hoặc  2x = 3! + 4 (tránh đặt '!' ngay trước '=' gây nhầm với '!=')
        a = _pick(rng, [1, 2, 3])
        k = int(rng.integers(2, 6))
        c = int(rng.integers(0, 30))
        var_term = [v] if a == 1 else _digits(a) + [v]
        if rng.random() < 0.5:
            return _digits(k) + ["!", _pick(rng, ["+", "-"])] + var_term + ["="] + _digits(c)
        return var_term + ["="] + _digits(k) + ["!", _pick(rng, ["+", "-"])] + _digits(max(1, c))

    def _free_atom(self, rng) -> list[str]:
        """Sinh một mảnh biểu thức tự do để ghép tổ hợp bất kỳ (phá vỡ bias khuôn mẫu cố định)."""
        v = self._var(rng)
        r = rng.random()
        if r < 0.22:  # hàm lượng giác / log với đối số đa dạng: cos(5pi), tan(pi/4), log(4), sin(x)
            fn = _pick(rng, ["sin", "cos", "tan", "log"])
            arg_r = rng.random()
            if arg_r < 0.28:
                arg = [v]
            elif arg_r < 0.52:
                arg = _digits(int(rng.integers(1, 20)))
            elif arg_r < 0.76:
                arg = _digits(int(rng.integers(2, 9))) + ["pi"]
            else:
                arg = ["pi", "/"] + _digits(_pick(rng, [2, 3, 4, 6]))
            return [fn, "("] + arg + [")"]
        if r < 0.36:  # căn thức
            inner = [v] if rng.random() < 0.5 else _digits(int(rng.integers(2, 25)))
            return ["sqrt", "("] + inner + [")"]
        if r < 0.52:  # tổng/hiệu/tích 2 hạng tử ngắn: 1+7, 2x-3, x+1
            if rng.random() < 0.5:
                return _digits(int(rng.integers(1, 15))) + [_pick(rng, ["+", "-", "*"])] + _digits(int(rng.integers(1, 15)))
            a = _pick(rng, [1, 2, 3, 4])
            head = [v] if a == 1 else _digits(a) + [v]
            return head + [_pick(rng, ["+", "-"])] + _digits(int(rng.integers(1, 12)))
        if r < 0.66:  # số thập phân hoặc giai thừa
            if rng.random() < 0.5:
                return self._dec_num(rng, 12, 1)
            return _digits(int(rng.integers(2, 8))) + ["!"]
        if r < 0.80:  # lũy thừa hoặc ẩn
            if rng.random() < 0.5:
                return [v, "^", str(int(rng.integers(2, 4)))]
            return [v]
        # hằng số / pi
        return ["pi"] if rng.random() < 0.35 else _digits(int(rng.integers(0, 30)))

    def _free_combo(self, rng):  # tổ hợp tự do: log(4) > cos(5pi), tan(pi/4) = 1 + 7, x + sin(x) = 7...
        left = self._free_atom(rng)
        if rng.random() < 0.35:
            left = left + [_pick(rng, ["+", "-"])] + self._free_atom(rng)
        rel = _pick(rng, ["=", "=", "<", ">", "<=", ">=", "!="])
        right = self._free_atom(rng)
        # Tránh đặt '!' ngay trước '=' gây nhầm với '!='
        if left[-1] == "!" and rel == "=":
            rel = _pick(rng, ["<", ">", "<=", ">="])
        return left + [rel] + right

    def _random_seq(self, rng):  # chuỗi ký hiệu ngẫu nhiên giúp CNN+BiLSTM đọc đúng từng nét, không học vẹt template
        pool = sorted((self.available if self.available is not None else set(DEFAULT_TOKENS)) - VIRTUAL_TOKENS)
        if not pool:
            return ["0"]
        length = int(rng.integers(4, min(13, self.max_tokens + 1)))
        seq: list[str] = []
        for _ in range(length):
            tok = _pick(rng, pool)
            # Tránh tạo chuỗi '!' đứng ngay trước '=' (khớp thành '!=')
            if seq and seq[-1] == "!" and tok == "=":
                tok = _pick(rng, [t for t in pool if t != "="] or pool)
            seq.append(tok)
        return seq


# ======================================================================================
# 3. Ghép ký hiệu thành ảnh biểu thức
# ======================================================================================
@dataclass(frozen=True)
class TokenStyle:
    h: float           # chiều cao tối đa (tỉ lệ so với chiều cao chữ số)
    w: float           # chiều rộng tối đa
    cy: float = 0.5    # tâm theo chiều dọc (0 = đỉnh dòng chữ, 1 = đáy dòng chữ)


DEFAULT_STYLE = TokenStyle(1.0, 1.0, 0.5)
_OP_STYLE = TokenStyle(0.6, 0.6, 0.55)
_FUNC_STYLE = TokenStyle(0.95, 3.8, 0.52)
TOKEN_STYLES: dict[str, TokenStyle] = {
    "x": TokenStyle(0.80, 0.85, 0.56),
    "z": TokenStyle(0.76, 0.85, 0.58),
    "y": TokenStyle(0.95, 0.85, 0.64),
    "pi": TokenStyle(0.88, 0.95, 0.56),
    "+": _OP_STYLE, "*": TokenStyle(0.5, 0.5, 0.55), "/": TokenStyle(0.85, 0.65, 0.52),
    "-": TokenStyle(0.2, 0.65, 0.55),
    "=": TokenStyle(0.45, 0.70, 0.55),
    "<": _OP_STYLE, ">": _OP_STYLE, "<=": _OP_STYLE, ">=": _OP_STYLE, "!=": _OP_STYLE,
    "(": TokenStyle(1.12, 0.45, 0.5), ")": TokenStyle(1.12, 0.45, 0.5),
    ",": TokenStyle(0.32, 0.25, 0.88),
    "!": TokenStyle(1.0, 0.35, 0.50),
    "sqrt": TokenStyle(1.15, 1.85, 0.48),
    "sin": _FUNC_STYLE, "cos": _FUNC_STYLE, "tan": _FUNC_STYLE, "log": _FUNC_STYLE,
}


def _find_matching_paren(tokens: Sequence[str], open_idx: int) -> Optional[int]:
    depth = 0
    for j in range(open_idx, len(tokens)):
        if tokens[j] == "(":
            depth += 1
        elif tokens[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    return None


def _draw_short_sqrt_glyph(H: float, rng: np.random.Generator) -> np.ndarray:
    """Vẽ một dấu căn √ viết tay cao tự nhiên (không bị bóp lùn) với gạch ngang ngắn hoặc không gạch."""
    h = max(24, int(round(H * rng.uniform(0.95, 1.25))))
    has_bar = rng.random() < 0.6
    w = max(18, int(round(h * (rng.uniform(0.85, 1.35) if has_bar else rng.uniform(0.55, 0.85)))))
    stroke = max(2, int(round(H * rng.uniform(0.05, 0.11))))
    pad = stroke + 4
    canvas = Image.new("L", (w + 2 * pad, h + 2 * pad), 255)
    d = ImageDraw.Draw(canvas)
    pts = [
        (pad + w * rng.uniform(0.0, 0.08), pad + h * rng.uniform(0.52, 0.68)),
        (pad + w * rng.uniform(0.18, 0.30), pad + h * rng.uniform(0.45, 0.60)),
        (pad + w * rng.uniform(0.38, 0.52), pad + h * rng.uniform(0.90, 0.98)),
        (pad + w * (rng.uniform(0.62, 0.76) if has_bar else rng.uniform(0.88, 0.98)),
         pad + h * rng.uniform(0.02, 0.10)),
    ]
    if has_bar:
        pts.append((pad + w * rng.uniform(0.92, 1.0), pad + h * rng.uniform(0.02, 0.12)))
    d.line(pts, fill=0, width=stroke, joint="curve")
    return crop_dark_ink(np.asarray(canvas, dtype=np.uint8), threshold=200)


class ExpressionRenderer:
    def __init__(
        self,
        source: SymbolSource,
        symbol_height: int = 48,
        augment: bool = True,
        sqrt_overbar_prob: float = 0.65,
    ):
        self.source = source
        self.symbol_height = symbol_height
        self.augment = augment
        self.sqrt_overbar_prob = float(np.clip(sqrt_overbar_prob, 0.0, 1.0))

    def _place_token(
        self,
        tok: str,
        H: float,
        cursor: float,
        superscript: bool,
        rng: np.random.Generator,
        pieces: list[tuple[np.ndarray, float, float]],
    ) -> float:
        aug = self.augment
        if tok == "sqrt" and aug and rng.random() < 0.45:
            sym = _draw_short_sqrt_glyph(H, rng)
        else:
            sym = self.source.sample(tok, rng)
        style = TOKEN_STYLES.get(tok, DEFAULT_STYLE)
        h, w = sym.shape
        scale = min(style.h * H / h, style.w * H / w)
        if superscript:
            scale *= 0.55
        if aug:
            sx = scale * rng.uniform(0.80, 1.22)
            sy = scale * rng.uniform(0.82, 1.20)
            # Mô phỏng người viết tay có ký tự cao/to bất đều nhau (ví dụ L, >, 7 cao hơn cos, pi)
            if rng.random() < 0.25:
                uneven = rng.uniform(0.72, 1.38)
                sx *= uneven
                sy *= uneven
            if tok in ("<", ">", "<=", ">="):
                rel_boost = rng.uniform(0.90, 1.45)
                sx *= rel_boost
                sy *= rel_boost
            if tok in ("(", ")"):
                # Cho phép ngoặc viết tay cao ngang chữ thường (0.78x) đến cao hẳn (1.25x) và hơi hẹp/thẳng hơn
                sy *= rng.uniform(0.78, 1.25)
                sx *= rng.uniform(0.65, 1.15)
            # Ảnh cụm 3 chữ trong Kaggle (đặc biệt 'log' với w/h ≈ 0.84) bị nén vuông hẹp hơn chữ viết tay tự nhiên
            if tok in ("sin", "cos", "tan", "log"):
                if (w / max(1, h)) < 1.3:
                    sx *= rng.uniform(1.15, 2.25)
                else:
                    sx *= rng.uniform(0.95, 1.45)
        else:
            sx = sy = scale
        nw, nh = max(1, int(round(w * sx))), max(1, int(round(h * sy)))
        img = Image.fromarray(sym).resize((nw, nh), Image.BILINEAR)
        if aug and rng.random() < 0.5 and tok not in ("-", "="):
            angle = float(rng.uniform(-7.0, 7.0))
            rot = img.rotate(angle, resample=Image.BILINEAR, expand=True, fillcolor=255)
            rot_arr = crop_dark_ink(np.asarray(rot, dtype=np.uint8), threshold=200)
            if rot_arr.size > 0:
                img = Image.fromarray(rot_arr)
                nw, nh = img.size
        if aug and min(nw, nh) > 6:
            r_thick = rng.random()
            if r_thick < 0.45:
                img = img.filter(ImageFilter.MinFilter(3))  # nét vừa (giống bút chuột / bút bi đậm)
            elif r_thick < 0.68 and min(nw, nh) > 10:
                img = img.filter(ImageFilter.MinFilter(5))  # nét đậm (giống phấn bảng đen / nét chuột to)
        arr = np.asarray(img, dtype=np.uint8)

        if superscript:
            cy = -0.05 * H + (rng.normal(0, 0.02 * H) if aug else 0.0)
            gap = rng.uniform(0.0, 0.08) * H if aug else 0.04 * H
            min_slot = 0.3 * H * 0.55
        else:
            cy = style.cy * H + (rng.normal(0, 0.045 * H) if aug else 0.0)
            gap = rng.uniform(0.0, 0.38) * H if aug else 0.15 * H
            min_slot = 0.3 * H
        cursor += gap
        slot = max(nw, min_slot)  # ký hiệu hẹp (1, -) vẫn chiếm đủ chỗ cho CTC
        pieces.append((arr, cursor + (slot - nw) / 2, cy - nh / 2))
        return cursor + slot

    def render(self, tokens: Sequence[str], rng: np.random.Generator) -> Image.Image:
        """Trả về ảnh PIL 'L' nền trắng, nét tối."""
        aug = self.augment
        H = self.symbol_height * (rng.uniform(0.85, 1.15) if aug else 1.0)
        pieces: list[tuple[np.ndarray, float, float]] = []      # (ảnh, x trái, y trên)
        overlays: list[tuple[list[tuple[float, float]], int]] = []  # (đường nét dấu căn trùm đầu, độ dày)
        cursor = 0.0
        superscript = False
        i = 0

        while i < len(tokens):
            tok = tokens[i]
            if tok == "^":
                superscript = True
                i += 1
                continue
            if superscript and not tok.isdigit():  # số mũ chỉ gồm các chữ số liền sau "^"
                superscript = False

            # Vẽ dấu căn có gạch ngang trùm lên biểu thức bên trong: √[x+1] với nhãn vẫn là sqrt ( x + 1 )
            if tok == "sqrt" and i + 1 < len(tokens) and tokens[i + 1] == "(":
                close_idx = _find_matching_paren(tokens, i + 1)
                if close_idx is not None and close_idx > i + 2 and rng.random() < self.sqrt_overbar_prob:
                    gap = rng.uniform(0.06, 0.28) * H if aug else 0.12 * H
                    hook_x = cursor + gap
                    hook_w = (rng.uniform(0.45, 0.72) if aug else 0.56) * H
                    cursor = hook_x + hook_w + (rng.uniform(0.02, 0.10) if aug else 0.05) * H

                    inner_start = len(pieces)
                    inner_sup = False
                    for inner_tok in tokens[i + 2: close_idx]:
                        if inner_tok == "^":
                            inner_sup = True
                            continue
                        if inner_sup and not inner_tok.isdigit():
                            inner_sup = False
                        cursor = self._place_token(inner_tok, H, cursor, inner_sup, rng, pieces)

                    inner_pieces = pieces[inner_start:]
                    if inner_pieces:
                        inner_right = max(x + a.shape[1] for a, x, _ in inner_pieces)
                        inner_top = min(y for _, _, y in inner_pieces)
                        inner_bottom = max(y + a.shape[0] for a, _, y in inner_pieces)
                        bar_y = inner_top - (rng.uniform(0.14, 0.26) if aug else 0.18) * H
                        bottom_y = max(inner_bottom, 0.85 * H) + (rng.uniform(0.0, 0.08) if aug else 0.03) * H
                        bar_end_x = inner_right + (rng.uniform(0.06, 0.22) if aug else 0.12) * H
                        span_y = bottom_y - bar_y
                        stroke_w = max(2, int(round(H * (rng.uniform(0.045, 0.115) if aug else 0.075))))
                        pts = [
                            (hook_x, bar_y + span_y * (rng.uniform(0.50, 0.68) if aug else 0.58)),
                            (hook_x + hook_w * (rng.uniform(0.20, 0.34) if aug else 0.26),
                             bar_y + span_y * (rng.uniform(0.42, 0.58) if aug else 0.50)),
                            (hook_x + hook_w * (rng.uniform(0.50, 0.66) if aug else 0.58), bottom_y),
                            (hook_x + hook_w, bar_y + (rng.uniform(-0.03, 0.03) if aug else 0.0) * H),
                            (0.5 * (hook_x + hook_w + bar_end_x),
                             bar_y + (rng.uniform(-0.03, 0.03) if aug else 0.0) * H),
                            (bar_end_x, bar_y + (rng.uniform(-0.04, 0.04) if aug else 0.0) * H),
                        ]
                        if aug and rng.random() < 0.22:  # móc nhỏ cuối gạch ngang như nhiều người hay viết
                            pts.append((bar_end_x, bar_y + rng.uniform(0.08, 0.18) * H))
                        overlays.append((pts, stroke_w))
                        cursor = max(cursor, bar_end_x + 0.06 * H)
                    i = close_idx + 1
                    continue

            cursor = self._place_token(tok, H, cursor, superscript, rng, pieces)
            i += 1

        margin = 0.2 * H
        tops = [y for _, _, y in pieces]
        bottoms = [y + a.shape[0] for a, _, y in pieces]
        rights = [cursor]
        for pts, sw in overlays:
            tops.extend(py - sw for _, py in pts)
            bottoms.extend(py + sw for _, py in pts)
            rights.extend(px + sw for px, _ in pts)
        top = min(tops)
        bottom = max(bottoms)
        width = int(np.ceil(max(rights) + 2 * margin))
        height = int(np.ceil(bottom - top + 2 * margin))
        canvas = np.full((height, width), 255, dtype=np.uint8)
        for arr, x, y in pieces:
            x0, y0 = int(round(x + margin)), int(round(y - top + margin))
            region = canvas[y0: y0 + arr.shape[0], x0: x0 + arr.shape[1]]
            canvas[y0: y0 + region.shape[0], x0: x0 + region.shape[1]] = np.minimum(
                region, arr[: region.shape[0], : region.shape[1]]
            )
        image = Image.fromarray(canvas)
        if overlays:
            draw = ImageDraw.Draw(image)
            for pts, sw in overlays:
                shifted = [(px + margin, py - top + margin) for px, py in pts]
                draw.line(shifted, fill=0, width=sw, joint="curve")
        return self._augment(image, rng) if aug else image

    @staticmethod
    def _augment(image: Image.Image, rng: np.random.Generator) -> Image.Image:
        if rng.random() < 0.35:  # độ nghiêng chữ viết tay (shear ngang)
            shear = float(rng.uniform(-0.14, 0.14))
            w, h = image.size
            pad_x = int(abs(shear) * h) + 2
            image = image.transform(
                (w + 2 * pad_x, h),
                Image.Transform.AFFINE,
                (1.0, shear, -pad_x - shear * h / 2.0, 0.0, 1.0, 0.0),
                resample=Image.BILINEAR,
                fillcolor=255,
            )
        if rng.random() < 0.5:
            image = image.rotate(float(rng.uniform(-3.0, 3.0)), resample=Image.BILINEAR,
                                 expand=True, fillcolor=255)
        if rng.random() < 0.25:
            image = image.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.9))))
        arr = np.asarray(image, dtype=np.float32)
        if rng.random() < 0.2:  # mực nhạt (bút chì / phấn mờ)
            arr = 255 - (255 - arr) * rng.uniform(0.55, 0.95)
        if rng.random() < 0.3:
            arr = arr + rng.normal(0, rng.uniform(3, 12), arr.shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ======================================================================================
# 4. Dataset
# ======================================================================================
class SyntheticExpressionDataset(Dataset):
    """Mỗi phần tử: (tensor (1,H,W), danh sách id nhãn, chuỗi nhãn "2 x + 3 = 7").

    deterministic=False : mỗi lần lấy mẫu sinh biểu thức mới (dữ liệu huấn luyện vô hạn).
    deterministic=True  : mẫu thứ i luôn giống nhau (dùng cho tập kiểm định).
    """

    def __init__(
        self,
        source: SymbolSource,
        vocab: Vocab,
        size: int,
        img_height: int = 64,
        generator: Optional[ExpressionGenerator] = None,
        augment: bool = True,
        deterministic: bool = False,
        seed: int = 0,
    ):
        self.vocab = vocab
        self.size = size
        self.img_height = img_height
        self.generator = generator or ExpressionGenerator(source.tokens)
        self.renderer = ExpressionRenderer(source, augment=augment)
        self.deterministic = deterministic
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def make_sample(self, rng: np.random.Generator) -> tuple[list[str], Image.Image]:
        tokens = self.generator.sample(rng)
        return tokens, self.renderer.render(tokens, rng)

    def __getitem__(self, idx: int):
        rng = (np.random.default_rng([self.seed, idx]) if self.deterministic
               else np.random.default_rng())
        tokens, image = self.make_sample(rng)
        x = pad_for_ctc(preprocess_image(image, self.img_height), tokens)
        return x, self.vocab.encode(tokens), " ".join(tokens)
