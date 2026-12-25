"""Sinh bộ ảnh biểu thức tổng hợp ra đĩa (để xem trực quan hoặc huấn luyện với --source labels).

Ví dụ:
    python generate_dataset.py --source font --out data/synth_preview --num 50
    python generate_dataset.py --source kaggle --kaggle-root data/kaggle --out data/synth_train --num 50000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from hmer.data import ExpressionGenerator, ExpressionRenderer, build_symbol_source
from hmer.utils import use_utf8_console
from hmer.vocab import VIRTUAL_TOKENS, Vocab


def main():
    use_utf8_console()
    p = argparse.ArgumentParser(description="Sinh ảnh biểu thức toán viết tay tổng hợp")
    p.add_argument("--source", choices=["font", "kaggle"], default="font")
    p.add_argument("--kaggle-root", default="data/kaggle")
    p.add_argument("--split", choices=["train", "val", "all"], default="train")
    p.add_argument("--max-per-class", type=int, default=2000)
    p.add_argument("--out", default="data/synth_preview")
    p.add_argument("--num", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-augment", action="store_true")
    args = p.parse_args()

    vocab = Vocab()
    source = build_symbol_source(args.source, args.kaggle_root, args.max_per_class,
                                 set(vocab.symbols) - VIRTUAL_TOKENS, split=args.split)
    generator = ExpressionGenerator(source.tokens)
    renderer = ExpressionRenderer(source, augment=not args.no_augment)

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    with open(out / "labels.txt", "w", encoding="utf-8") as fh:
        for i in range(args.num):
            rng = np.random.default_rng([args.seed, i])
            tokens = generator.sample(rng)
            image = renderer.render(tokens, rng)
            rel = f"images/{i:06d}.png"
            image.save(out / rel)
            fh.write(f"{rel}\t{' '.join(tokens)}\n")
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{args.num}")
    print(f"Đã sinh {args.num} ảnh vào {out.resolve()}")


if __name__ == "__main__":
    main()
