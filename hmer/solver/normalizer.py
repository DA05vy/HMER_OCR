"""Chuẩn hóa chuỗi nhận dạng thành cú pháp SymPy có thể phân tích.

Đầu ra của mô hình có thể chứa lỗi nhỏ (dấu thừa, thiếu ngoặc...). Bộ chuẩn hóa:
  * đổi ký hiệu Unicode / token về cú pháp Python: × -> *, ÷ -> /, ^ -> **, √ -> sqrt ...
  * gộp chuỗi dấu liên tiếp: "+-" -> "-", "--" -> "+", "++" -> "+"
  * cân bằng ngoặc trong TỪNG vế (thêm ")" còn thiếu, bỏ ")" thừa)
  * bỏ toán tử treo ở đầu/cuối mỗi vế: "2x+=7" -> "2x=7"
Phép nhân ngầm định (2x, 3(x+1), x(x-1)) được SymPy xử lý khi parse.
"""
from __future__ import annotations

import re
from typing import Sequence

FUNCTION_TOKENS = {"sqrt", "sin", "cos", "tan", "log"}
WORD_TOKENS = FUNCTION_TOKENS | {"pi"}

UNICODE_REPLACEMENTS = [
    ("×", "*"), ("·", "*"), ("∙", "*"), ("÷", "/"), (":", "/"),
    ("−", "-"), ("–", "-"), ("—", "-"),
    ("²", "^2"), ("³", "^3"), ("√", " sqrt "), ("π", " pi "),
    ("≤", "<="), ("≥", ">="), ("≠", "!="), ("⩽", "<="), ("⩾", ">="),
    ("X", "x"), ("[", "("), ("]", ")"), ("{", "("), ("}", ")"), (",", "."),
]

RELATION_RE = re.compile(r"(<=|>=|!=|=|<|>)")


def split_relation(text: str) -> tuple[list[str], list[str]]:
    """'2x+3=7' -> (['2x+3', '7'], ['=']). Không có dấu quan hệ -> ([text], [])."""
    parts = RELATION_RE.split(text)
    return parts[0::2], parts[1::2]


def _fix_operator_runs(s: str) -> str:
    sign_pair = re.compile(r"([+\-])\s*([+\-])")
    while True:
        new = sign_pair.sub(lambda m: "+" if m.group(1) == m.group(2) else "-", s)
        new = re.sub(r"\*(\s*\*)+", "*", new)
        new = re.sub(r"/(\s*/)+", "/", new)
        new = re.sub(r"\^(\s*\^)+", "^", new)
        if new == s:
            return s
        s = new


def _balance_parentheses(s: str) -> str:
    out, depth = [], 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                continue  # bỏ ngoặc đóng thừa
            depth -= 1
        out.append(ch)
    return "".join(out) + ")" * depth


def _clean_operand(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = _fix_operator_runs(s)
    s = _balance_parentheses(s)
    prev = None
    while prev != s:  # "()" có thể lồng nhau: "(())"
        prev = s
        s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"^[\s*/^+.]+", "", s)       # toán tử treo ở đầu (giữ dấu "-")
    s = re.sub(r"[\s+\-*/^.(]+$", "", s)    # toán tử treo ở cuối
    return _balance_parentheses(s).strip()


def normalize_expression(text: str) -> str:
    s = str(text)
    for a, b in UNICODE_REPLACEMENTS:
        s = s.replace(a, b)
    # Tách hàm viết liền không ngoặc như "sqrtx", "sqrt9", "sinx" -> "sqrt x", "sqrt 9", "sin x"
    s = re.sub(r"\b(sqrt|sin|cos|tan|log)(?=[0-9xyz(])", r"\1 ", s)
    s = s.replace("**", "^").replace("==", "=").replace("=<", "<=").replace("=>", ">=")
    operands, ops = split_relation(s)
    operands = [_clean_operand(o) for o in operands]
    out = operands[0]
    for op, operand in zip(ops, operands[1:]):
        out += op + operand
    return out.replace("^", "**")


def tokens_to_expression(tokens: Sequence[str]) -> str:
    """Danh sách token của mô hình -> chuỗi biểu thức đã chuẩn hóa.

    Token chữ (sqrt, sin, pi...) được bao bởi dấu cách để SymPy hiểu "sqrt 4" là sqrt(4)
    và "2 pi" là 2*pi; các chữ số được nối liền để "1","2" thành 12.
    """
    parts = []
    for tok in tokens:
        tok = str(tok).strip()
        if not tok or tok == "<blank>":
            continue
        parts.append(f" {tok} " if tok in WORD_TOKENS else tok)
    return normalize_expression("".join(parts))
