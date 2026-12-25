"""Chạy riêng bộ giải SymPy (không cần mô hình).

Ví dụ:
    python solve.py "x^2-5x+6=0" "2x+3=7" "sqrt(x)=x-2"
    python solve.py --markdown "1/(x-1)=2"
    python solve.py            # chế độ nhập liên tục
"""
from __future__ import annotations

import argparse
import sys

from hmer.solver import MathSolver
from hmer.utils import use_utf8_console


def parse_solve_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gia sư ảo: giải toán từng bước bằng SymPy")
    p.add_argument("problems", nargs="*", help="Biểu thức / phương trình")
    p.add_argument("--markdown", action="store_true", help="In dạng Markdown + LaTeX")

    raw_args = list(sys.argv[1:] if argv is None else argv)
    markdown = False
    problems: list[str] = []
    after_sep = False
    for arg in raw_args:
        if after_sep:
            problems.append(arg)
        elif arg == "--":
            after_sep = True
        elif arg in ("-h", "--help"):
            p.print_help()
            raise SystemExit(0)
        elif arg == "--markdown":
            markdown = True
        elif arg.startswith("--") and len(arg) > 2 and arg[2].isalpha():
            p.error(f"unrecognized arguments: {arg}")
        else:
            # Cho phép biểu thức bắt đầu bằng dấu trừ âm như "-3x+3>=0", "-(x+1)=2"
            problems.append(arg)
    return argparse.Namespace(problems=problems, markdown=markdown)


def main():
    use_utf8_console()
    args = parse_solve_args()

    solver = MathSolver()

    def show(problem: str):
        res = solver.solve(problem)
        print(res.to_markdown() if args.markdown else res.to_text())
        print("-" * 60)

    if args.problems:
        for prob in args.problems:
            show(prob)
        return
    print("Nhập biểu thức (Enter trống để thoát):")
    while True:
        try:
            prob = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prob:
            break
        show(prob)


if __name__ == "__main__":
    main()
