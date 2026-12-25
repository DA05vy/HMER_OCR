from __future__ import annotations

from typing import Iterable, Optional

from .collate import ctc_collate
from .labeled import LabeledImageDataset
from .synthetic import (
    ExpressionGenerator,
    ExpressionRenderer,
    FontSymbolSource,
    KaggleSymbolSource,
    MixedSymbolSource,
    SymbolSource,
    SyntheticExpressionDataset,
)


def build_symbol_source(
    kind: str,
    kaggle_root: Optional[str] = None,
    max_per_class: Optional[int] = 2000,
    wanted_tokens: Optional[Iterable[str]] = None,
    split: str = "train",
    seed: int = 0,
    font_ratio: float = 0.15,
) -> SymbolSource:
    """kind = 'font' | 'kaggle' | 'mixed' (Kaggle viết tay thật + một phần font viết tay)."""
    if kind == "font":
        return FontSymbolSource()
    if kind == "kaggle":
        if not kaggle_root:
            raise ValueError("Cần chỉ định kaggle_root")
        return KaggleSymbolSource(kaggle_root, wanted_tokens, max_per_class, split=split, seed=seed)
    if kind == "mixed":
        if not kaggle_root:
            raise ValueError("Cần chỉ định kaggle_root")
        kaggle_src = KaggleSymbolSource(kaggle_root, wanted_tokens, max_per_class, split=split, seed=seed)
        return MixedSymbolSource(kaggle_src, FontSymbolSource(), secondary_prob=font_ratio)
    raise ValueError(f"Nguồn ký hiệu không hợp lệ: {kind}")


__all__ = [
    "ctc_collate",
    "LabeledImageDataset",
    "ExpressionGenerator",
    "ExpressionRenderer",
    "FontSymbolSource",
    "KaggleSymbolSource",
    "MixedSymbolSource",
    "SymbolSource",
    "SyntheticExpressionDataset",
    "build_symbol_source",
]
