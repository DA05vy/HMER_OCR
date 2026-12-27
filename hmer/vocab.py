"""Bảng từ vựng ký hiệu toán học cho mô hình CTC.

Chỉ số 0 luôn dành cho nhãn trống (blank) của CTC.
Nhãn của một ảnh được biểu diễn bằng danh sách token, ví dụ:
    "2x^2+3=7"  ->  ["2", "x", "^", "2", "+", "3", "=", "7"]
Token "^" là token "ảo": không có ảnh ký hiệu riêng, nó báo hiệu các chữ số
phía sau được viết nhỏ và nâng lên (số mũ).
"""
from __future__ import annotations

from typing import Iterable, Sequence

BLANK_TOKEN = "<blank>"

DIGITS = [str(d) for d in range(10)]
VARIABLES = ["x", "y", "z"]
OPERATORS = ["+", "-", "*", "/", "="]
BRACKETS = ["(", ")"]
SPECIAL = ["^", ",", "!"]
FUNCTIONS = ["sqrt", "sin", "cos", "tan", "log"]
CONSTANTS = ["pi"]
RELATIONS = ["<", ">", "<=", ">=", "!="]

DEFAULT_TOKENS: list[str] = (
    DIGITS + VARIABLES + OPERATORS + BRACKETS + SPECIAL + FUNCTIONS + CONSTANTS + RELATIONS
)

# Token không có ảnh mẫu (được thể hiện bằng vị trí ký hiệu)
VIRTUAL_TOKENS = {"^"}


class Vocab:
    blank_id = 0

    def __init__(self, tokens: Sequence[str] = DEFAULT_TOKENS):
        tokens = list(tokens)
        if BLANK_TOKEN in tokens:
            raise ValueError(f"{BLANK_TOKEN} được thêm tự động, không đưa vào danh sách token")
        if len(set(tokens)) != len(tokens):
            raise ValueError("Danh sách token bị trùng lặp")
        self.tokens: list[str] = [BLANK_TOKEN] + tokens
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        # Dùng cho tách token tham lam (ưu tiên token dài như "sqrt", "<=")
        self._by_length = sorted(tokens, key=len, reverse=True)

    def __len__(self) -> int:
        return len(self.tokens)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi and token != BLANK_TOKEN

    @property
    def symbols(self) -> list[str]:
        """Danh sách token không gồm blank."""
        return self.tokens[1:]

    def tokenize(self, text: str) -> list[str]:
        """Tách chuỗi nhãn thành token.

        Chấp nhận cả dạng cách nhau bởi dấu cách ("2 x + 3 = 7")
        lẫn dạng viết liền ("2x+3=7") - dùng so khớp dài nhất.
        """
        result: list[str] = []
        for chunk in text.split():
            i = 0
            while i < len(chunk):
                for tok in self._by_length:
                    if chunk.startswith(tok, i):
                        result.append(tok)
                        i += len(tok)
                        break
                else:
                    raise ValueError(f"Ký hiệu {chunk[i]!r} không có trong từ vựng (nhãn: {text!r})")
        return result

    def encode(self, tokens: Iterable[str]) -> list[int]:
        ids = []
        for t in tokens:
            if t not in self:
                raise KeyError(f"Token {t!r} không có trong từ vựng")
            ids.append(self.stoi[t])
        return ids

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.tokens[int(i)] for i in ids if int(i) != self.blank_id]

    @staticmethod
    def to_text(tokens: Sequence[str]) -> str:
        return " ".join(tokens)
