"""Nhận dạng ảnh công thức viết tay rồi giải bằng SymPy.

Ví dụ:
    python predict.py data/synth_preview/images/000001.png --checkpoint checkpoints/best.pt
    python predict.py anh1.png anh2.jpg --beam-width 10
"""
from __future__ import annotations

import argparse

from hmer.inference import Recognizer
from hmer.solver import MathSolver
from hmer.utils import use_utf8_console


def main():
    use_utf8_console()
    p = argparse.ArgumentParser(description="Nhận dạng + giải công thức toán viết tay")
    p.add_argument("images", nargs="+", help="Đường dẫn ảnh")
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--beam-width", type=int, default=1, help="1 = greedy; >1 = beam search")
    p.add_argument("--device", default="auto")
    p.add_argument("--photo", action="store_true", help="Bật lọc nhiễu Gaussian + nhị phân hóa Otsu (cho ảnh chụp)")
    p.add_argument("--no-solve", action="store_true", help="Chỉ nhận dạng, không giải")
    args = p.parse_args()

    recognizer = Recognizer(args.checkpoint, args.device, args.beam_width)
    solver = MathSolver()
    for path in args.images:
        res = recognizer.recognize(path, denoise=args.photo, binarize=args.photo)
        print(f"\n=== {path} ===")
        print(f"Nhận dạng : {res.text}   (độ tin cậy ≈ {res.confidence:.1%}, {res.elapsed_ms:.1f} ms)")
        if not res.tokens:
            print("[!] Mô hình không nhận ra ký hiệu nào (có thể do huấn luyện chưa đủ lâu).")
            continue
        if not args.no_solve:
            print(solver.solve(res.tokens).to_text())


if __name__ == "__main__":
    main()
