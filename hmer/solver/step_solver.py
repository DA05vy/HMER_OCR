"""Gia sư ảo: giải toán từng bước bằng SymPy.

Các dạng được hỗ trợ (kèm các bước biến đổi trung gian chi tiết):
  * Biểu thức số          : (2+3)*4 - 6/2           -> tính giá trị
  * Biểu thức chứa biến   : (x+1)^2 - x^2           -> rút gọn / khai triển / phân tích nhân tử
  * Đẳng thức số          : 2+3=5                    -> kiểm tra đúng/sai
  * PT bậc nhất           : 2x + 3 = 7               -> chuyển vế, chia hệ số
  * PT bậc hai            : x^2 - 5x + 6 = 0         -> tính Δ, công thức nghiệm
  * PT bậc cao            : x^3 - 6x^2 + 11x - 6 = 0 -> phân tích nhân tử, giải từng nhân tử
  * PT chứa ẩn ở mẫu      : 1/(x-1) = 2              -> ĐKXĐ, quy đồng, giải tử thức từng bước, đối chiếu
  * PT chứa căn / log / mũ: sqrt(x) = x - 2          -> ĐKXĐ, cô lập, bình phương/mũ hóa, giải & thử lại
  * PT lượng giác         : 2*sin(x) - 1 = 0         -> cô lập, góc cơ bản α, công thức họ nghiệm
  * Bất phương trình      : x^2 - 5x + 6 < 0         -> chuyển vế, tìm nghiệm, xét dấu từng khoảng
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import sympy as sp
from sympy.core.relational import Relational
from sympy.parsing.sympy_parser import (
    convert_xor,
    factorial_notation,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from .normalizer import normalize_expression, split_relation, tokens_to_expression

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
    factorial_notation,
)

X, Y, Z = sp.symbols("x y z")
K_INT = sp.Symbol("k", integer=True)
LOCAL_DICT = {
    "x": X, "y": Y, "z": Z,
    "sqrt": sp.sqrt, "pi": sp.pi, "e": sp.E,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "log": sp.log,
}

PROBLEM_TYPE_NAMES = {
    "arithmetic": "Tính giá trị biểu thức số",
    "simplify": "Rút gọn biểu thức",
    "identity": "Kiểm tra đẳng thức",
    "linear": "Phương trình bậc nhất một ẩn",
    "quadratic": "Phương trình bậc hai một ẩn",
    "polynomial": "Phương trình đa thức bậc cao",
    "rational": "Phương trình chứa ẩn ở mẫu",
    "radical": "Phương trình chứa căn / logarit / mũ",
    "trigonometric": "Phương trình lượng giác",
    "equation": "Phương trình",
    "inequality": "Bất phương trình",
    "unknown": "Không xác định",
}

REL_CLASSES = {"<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge, "!=": sp.Ne}
REL_LATEX = {"=": "=", "<": "<", ">": ">", "<=": r"\le", ">=": r"\ge", "!=": r"\ne"}
REL_TEXT = {"=": "=", "<": "<", ">": ">", "<=": "≤", ">=": "≥", "!=": "≠"}
REL_FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "!=": "!="}
COND_OP_MAP = {sp.Ne: "!=", sp.Ge: ">=", sp.Gt: ">", sp.Le: "<=", sp.Lt: "<", sp.Eq: "="}


# ======================================================================================
# Kết quả
# ======================================================================================
@dataclass
class Step:
    title: str          # mô tả bước (tiếng Việt)
    latex: str = ""     # công thức minh họa dạng LaTeX (hiển thị trên web)
    text: str = ""      # công thức dạng văn bản (in ra console)


@dataclass
class SolveResult:
    input: str
    normalized: str
    problem_type: str = "unknown"
    steps: list[Step] = field(default_factory=list)
    solutions: list[Any] = field(default_factory=list)  # nghiệm / giá trị (đối tượng SymPy)
    answer_text: str = ""
    answer_latex: str = ""
    success: bool = True
    error: Optional[str] = None

    def add(self, title: str, latex: str = "", text: str = "") -> None:
        self.steps.append(Step(title, latex, text))

    def to_text(self) -> str:
        lines = [
            f"Đề bài    : {self.input}",
            f"Chuẩn hóa : {self.normalized}",
            f"Dạng bài  : {PROBLEM_TYPE_NAMES.get(self.problem_type, self.problem_type)}",
        ]
        for i, st in enumerate(self.steps, 1):
            lines.append(f"  Bước {i}. {st.title}")
            if st.text:
                lines.append(f"           {st.text}")
        if self.success:
            lines.append(f"=> Kết luận: {self.answer_text}")
        else:
            lines.append(f"[Lỗi] {self.error}")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        lines = [f"**Dạng bài:** {PROBLEM_TYPE_NAMES.get(self.problem_type, self.problem_type)}", ""]
        for i, st in enumerate(self.steps, 1):
            lines.append(f"**Bước {i}.** {st.title}")
            if st.latex:
                lines.append(f"$$ {st.latex} $$")
        if self.success:
            lines.append(f"**Kết luận:** {self.answer_text}")
            if self.answer_latex:
                lines.append(f"$$ {self.answer_latex} $$")
        else:
            lines.append(f"**Lỗi:** {self.error}")
        return "\n\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "input": self.input,
            "normalized": self.normalized,
            "problem_type": self.problem_type,
            "steps": [vars(s) for s in self.steps],
            "solutions": [str(s) for s in self.solutions],
            "answer_text": self.answer_text,
            "answer_latex": self.answer_latex,
            "success": self.success,
            "error": self.error,
        }


# ======================================================================================
# Hàm định dạng
# ======================================================================================
def _txt(obj) -> str:
    if isinstance(obj, Relational):
        op = COND_OP_MAP.get(type(obj), obj.rel_op)
        return f"{_txt(obj.lhs)} {REL_TEXT.get(op, op)} {_txt(obj.rhs)}"
    return sp.sstr(obj).replace("**", "^")


def _set_txt(obj) -> str:
    pretty = sp.pretty(obj, use_unicode=True)
    return pretty if "\n" not in pretty else _txt(obj)


def _lp(v) -> str:
    """LaTeX, thêm ngoặc nếu là số âm (dùng khi thay số vào công thức)."""
    s = sp.latex(v)
    return rf"\left({s}\right)" if (v.is_number and v.is_negative) else s


def _tp(v) -> str:
    s = _txt(v)
    return f"({s})" if (v.is_number and v.is_negative) else s


def _unique(values: Sequence) -> list:
    out = []
    for v in values:
        if not any(sp.simplify(v - u) == 0 for u in out):
            out.append(v)
    return out


def _sort_key(v):
    try:
        return (0, float(v))
    except TypeError:
        return (1, str(v))


def _format_condition(cond: sp.Basic, var: sp.Symbol) -> tuple[str, str]:
    """Định dạng điều kiện xác định kèm tương đương gọn nếu bậc nhất (vd: x - 1 ≠ 0 ⇔ x ≠ 1)."""
    ltx, txt = sp.latex(cond), _txt(cond)
    if isinstance(cond, Relational) and cond.rhs == 0 and cond.lhs != var:
        op = COND_OP_MAP.get(type(cond))
        if op and cond.lhs.is_polynomial(var):
            poly = sp.Poly(cond.lhs, var)
            if poly.degree() == 1 and all(c.is_number for c in poly.all_coeffs()):
                a, b = poly.all_coeffs()
                eff_op = REL_FLIP[op] if a.is_negative else op
                bound = sp.simplify(-b / a)
                ltx += rf" \Leftrightarrow {sp.latex(var)} {REL_LATEX[eff_op]} {sp.latex(bound)}"
                txt += f" ⇔ {var} {REL_TEXT[eff_op]} {_txt(bound)}"
    return ltx, txt


def _normalize_poly_sign(expr: sp.Expr, var: sp.Symbol) -> sp.Expr:
    """Đưa đa thức về hệ số bậc cao nhất dương (vd: -x^2 + 5x - 4 = 0 -> x^2 - 5x + 4 = 0)."""
    if expr.is_polynomial(var):
        lc = sp.Poly(expr, var).LC()
        if lc.is_number and lc.is_negative:
            return sp.expand(-expr)
    return expr


# ======================================================================================
# Bộ giải
# ======================================================================================
class MathSolver:
    def solve(self, problem: str | Sequence[str]) -> SolveResult:
        """problem: chuỗi biểu thức ("2x+3=7") hoặc danh sách token từ mô hình nhận dạng."""
        is_tokens = not isinstance(problem, str)
        raw = "".join(problem) if is_tokens else str(problem)
        result = SolveResult(input=raw, normalized="")
        try:
            result.normalized = tokens_to_expression(problem) if is_tokens else normalize_expression(problem)
            if not result.normalized:
                raise ValueError("Biểu thức rỗng")
            operands, ops = split_relation(result.normalized)
            if len(ops) == 0:
                self._solve_expression(operands[0], result)
            elif len(ops) == 1:
                lhs_d, lhs = self._parse(operands[0])
                rhs_d, rhs = self._parse(operands[1])
                if ops[0] == "=":
                    self._solve_equation(lhs_d, lhs, rhs_d, rhs, result)
                else:
                    self._solve_inequality(ops[0], lhs_d, lhs, rhs_d, rhs, result)
            else:
                raise ValueError("Biểu thức chứa nhiều hơn một dấu quan hệ (=, <, >, ...)")
        except Exception as exc:  # chuỗi nhận dạng sai có thể gây nhiều loại lỗi khác nhau
            result.success = False
            result.error = f"Không giải được biểu thức '{result.normalized or raw}': {exc}"
        return result

    # ---------------------------------------------------------------- phân tích cú pháp
    @staticmethod
    def _parse(text: str) -> tuple[sp.Expr, sp.Expr]:
        """Trả về (biểu thức giữ nguyên dạng để hiển thị, biểu thức đã tính toán)."""
        if not text.strip():
            raise ValueError("Thiếu một vế của biểu thức")
        value = parse_expr(text, local_dict=dict(LOCAL_DICT), transformations=TRANSFORMATIONS)
        try:
            display = parse_expr(text, local_dict=dict(LOCAL_DICT), transformations=TRANSFORMATIONS,
                                 evaluate=False)
        except Exception:
            display = value
        if isinstance(display, sp.Basic):
            # evaluate=False biểu diễn "x-2" thành x + (-1)*2 -> in ra "x - 1*2"; gộp lại thành -2
            display = display.replace(
                lambda e: e.is_Mul and len(e.args) == 2 and e.args[0] == -1 and e.args[1].is_Number,
                lambda e: -e.args[1],
            )
        if not isinstance(value, sp.Expr):
            raise ValueError(f"'{text}' không phải biểu thức toán học")
        return display, value

    @staticmethod
    def _domain_conditions(exprs: Sequence[sp.Expr], var: sp.Symbol) -> list[sp.Basic]:
        """Điều kiện xác định: mẫu ≠ 0, biểu thức dưới căn bậc chẵn ≥ 0, đối số log > 0, cos ≠ 0 (tan)."""
        found: dict[tuple, sp.Basic] = {}
        for e in exprs:
            for sub in sp.preorder_traversal(e):
                if not isinstance(sub, sp.Basic) or var not in sub.free_symbols:
                    continue
                cond, key = None, None
                if isinstance(sub, sp.Pow):
                    base, ex = sub.base, sub.exp
                    if var not in base.free_symbols or not ex.is_Rational:
                        continue
                    even_root = (not ex.is_Integer) and ex.q % 2 == 0
                    if ex.is_negative and even_root:
                        cond, key = sp.Gt(base, 0), ("gt", sp.expand(base))
                    elif ex.is_negative:
                        cond, key = sp.Ne(base, 0), ("ne", sp.expand(base))
                    elif even_root:
                        cond, key = sp.Ge(base, 0), ("ge", sp.expand(base))
                elif isinstance(sub, sp.log):
                    cond, key = sp.Gt(sub.args[0], 0), ("gt", sp.expand(sub.args[0]))
                elif isinstance(sub, sp.tan):
                    cond, key = sp.Ne(sp.cos(sub.args[0]), 0), ("ne", sp.cos(sub.args[0]))
                if cond is None or cond is sp.true or key in found:
                    continue
                # Điều kiện mạnh hơn (> 0) thay thế điều kiện yếu hơn (≥ 0, ≠ 0) trên cùng biểu thức
                if key[0] == "gt":
                    found.pop(("ge", key[1]), None)
                    found.pop(("ne", key[1]), None)
                elif ("gt", key[1]) in found:
                    continue
                found[key] = cond
        return list(found.values())

    def _add_domain_step(self, conditions: Sequence[sp.Basic], var: sp.Symbol, r: SolveResult) -> None:
        if not conditions:
            return
        pairs = [_format_condition(c, var) for c in conditions]
        r.add(
            "Điều kiện xác định (ĐKXĐ)",
            r",\quad ".join(ltx for ltx, _ in pairs),
            "; ".join(txt for _, txt in pairs),
        )

    @staticmethod
    def _satisfies(cond: sp.Basic, var: sp.Symbol, value) -> bool:
        try:
            res = cond.subs(var, value)
            if res in (sp.true, True):
                return True
            if res in (sp.false, False):
                return False
            return bool(sp.simplify(res))
        except TypeError:  # không so sánh được (ví dụ số phức)
            return False

    @staticmethod
    def _is_root(lhs, rhs, var, value) -> bool:
        try:
            diff = sp.simplify(lhs.subs(var, value) - rhs.subs(var, value))
            if diff == 0:
                return True
            num = complex(sp.N(diff))
            return abs(num) < 1e-9
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _choose_var(symbols: set) -> sp.Symbol:
        return X if X in symbols else sorted(symbols, key=lambda s: s.name)[0]

    # ---------------------------------------------------------------- biểu thức
    def _solve_expression(self, text: str, r: SolveResult) -> None:
        disp, val = self._parse(text)
        r.add("Biểu thức cần xử lý", sp.latex(disp), _txt(disp))
        if not val.free_symbols:
            r.problem_type = "arithmetic"
            exact = sp.simplify(val)
            if exact.has(sp.zoo, sp.nan) or exact.is_finite is False:
                raise ZeroDivisionError("Biểu thức chứa phép chia cho 0")
            r.add("Thực hiện phép tính theo thứ tự: ngoặc → lũy thừa/căn → nhân/chia → cộng/trừ",
                  f"{sp.latex(disp)} = {sp.latex(exact)}", f"{_txt(disp)} = {_txt(exact)}")
            r.solutions = [exact]
            r.answer_text = f"Giá trị biểu thức = {_txt(exact)}"
            r.answer_latex = sp.latex(exact)
            if not exact.is_Integer:
                approx = sp.N(exact, 8)
                r.add("Giá trị gần đúng", rf"\approx {sp.latex(approx)}", f"≈ {approx}")
                r.answer_text += f" ≈ {approx}"
            return

        r.problem_type = "simplify"
        simplified = sp.simplify(val)
        expanded = sp.expand(val)
        factored = sp.factor(val)
        r.add("Rút gọn", f"{sp.latex(disp)} = {sp.latex(simplified)}", f"= {_txt(simplified)}")
        if expanded != simplified:
            r.add("Khai triển", f"= {sp.latex(expanded)}", f"= {_txt(expanded)}")
        if factored != simplified and factored != expanded:
            r.add("Phân tích thành nhân tử", f"= {sp.latex(factored)}", f"= {_txt(factored)}")
        r.solutions = [simplified]
        r.answer_text = _txt(simplified)
        r.answer_latex = sp.latex(simplified)

    # ---------------------------------------------------------------- phương trình
    def _solve_equation(self, lhs_d, lhs, rhs_d, rhs, r: SolveResult) -> None:
        r.problem_type = "equation"
        r.add("Phương trình ban đầu", f"{sp.latex(lhs_d)} = {sp.latex(rhs_d)}", f"{_txt(lhs_d)} = {_txt(rhs_d)}")
        symbols = lhs.free_symbols | rhs.free_symbols

        if not symbols:  # đẳng thức số
            r.problem_type = "identity"
            lv, rv = sp.simplify(lhs), sp.simplify(rhs)
            ok = sp.simplify(lv - rv) == 0
            r.add("Tính giá trị hai vế", f"VT = {sp.latex(lv)},\\quad VP = {sp.latex(rv)}",
                  f"VT = {_txt(lv)}, VP = {_txt(rv)}")
            r.solutions = [ok]
            r.answer_text = "Đẳng thức ĐÚNG" if ok else "Đẳng thức SAI"
            r.answer_latex = r"\text{" + ("Đúng" if ok else "Sai") + "}"
            return

        var = self._choose_var(symbols)
        params = sorted(symbols - {var}, key=lambda s: s.name)
        if params:
            names = ", ".join(p.name for p in params)
            r.add(f"Giải theo ẩn {var}, xem {names} là tham số")

        conditions = self._domain_conditions([lhs_d, rhs_d], var)
        self._add_domain_step(conditions, var, r)

        expr = sp.expand(lhs - rhs)
        if sp.simplify(expr) == 0:
            r.add("Chuyển vế và rút gọn", "0 = 0", "0 = 0")
            r.answer_text = "Phương trình có vô số nghiệm" + (" (thỏa ĐKXĐ)" if conditions else "")
            r.answer_latex = r"S = \mathbb{R}" if not conditions else ""
            return

        if expr.has(sp.sin, sp.cos, sp.tan):
            self._solve_trig(lhs, rhs, var, r)
            return

        need_check = bool(conditions)
        if expr.is_polynomial(var):
            candidates = self._solve_polynomial(expr, var, r)
        else:
            together = sp.together(lhs - rhs)
            num, den = sp.fraction(together)
            num = sp.expand(num)
            if var in den.free_symbols and num.is_polynomial(var):
                r.problem_type = "rational"
                r.add("Chuyển vế, quy đồng mẫu thức", rf"\frac{{{sp.latex(num)}}}{{{sp.latex(den)}}} = 0",
                      f"({_txt(num)}) / ({_txt(den)}) = 0")
                r.add("Phân thức bằng 0 khi tử thức bằng 0", f"{sp.latex(num)} = 0", f"{_txt(num)} = 0")
                if sp.Poly(num, var).degree() <= 0:
                    r.add("Tử thức là hằng số khác 0 nên phương trình tử thức vô nghiệm",
                          rf"{sp.latex(num)} \neq 0", f"{_txt(num)} ≠ 0")
                    candidates = []
                else:
                    candidates = self._solve_polynomial(
                        num, var, r, preserve_problem_type=True, add_transpose_step=False
                    )
            else:
                r.problem_type = "radical"
                candidates = self._solve_radical_or_transcendental(lhs, rhs, var, r)
            need_check = True

        candidates = _unique([sp.simplify(c) for c in candidates])
        complex_roots = [c for c in candidates if c.is_real is False]
        real_roots = [c for c in candidates if c.is_real is not False]

        if need_check and real_roots:
            accepted, notes_l, notes_t = [], [], []
            for c in real_roots:
                ok_cond = all(self._satisfies(cond, var, c) for cond in conditions)
                ok_root = self._is_root(lhs, rhs, var, c)
                if ok_cond and ok_root:
                    accepted.append(c)
                    notes_l.append(rf"{sp.latex(var)} = {sp.latex(c)}\ (\text{{nhận}})")
                    notes_t.append(f"{var} = {_txt(c)} (nhận)")
                else:
                    reason = "không thỏa ĐKXĐ" if not ok_cond else "thử lại vào hai vế không thỏa"
                    notes_l.append(rf"{sp.latex(var)} = {sp.latex(c)}\ (\text{{loại - {reason}}})")
                    notes_t.append(f"{var} = {_txt(c)} (loại - {reason})")
            r.add("Đối chiếu ĐKXĐ và thử lại nghiệm vào phương trình đầu",
                  r",\quad ".join(notes_l), "; ".join(notes_t))
            real_roots = accepted

        real_roots.sort(key=_sort_key)
        r.solutions = real_roots
        self._conclude_roots(var, real_roots, complex_roots, r)

    # ---------------------------------------------------------------- đa thức (bậc 1, 2, cao)
    def _solve_polynomial(
        self,
        expr: sp.Expr,
        var: sp.Symbol,
        r: SolveResult,
        *,
        preserve_problem_type: bool = False,
        add_transpose_step: bool = True,
        prefix: str = "",
    ) -> list:
        if add_transpose_step:
            r.add(f"{prefix}Chuyển tất cả hạng tử sang vế trái và rút gọn",
                  f"{sp.latex(expr)} = 0", f"{_txt(expr)} = 0")
        poly = sp.Poly(expr, var)
        deg = poly.degree()
        coeffs = poly.all_coeffs()

        if deg <= 0:
            return []  # hằng số khác 0 = 0 -> vô nghiệm

        if deg == 1:
            if not preserve_problem_type:
                r.problem_type = "linear"
            a, b = coeffs
            r.add(f"{prefix}Phương trình bậc nhất dạng ax + b = 0",
                  f"a = {sp.latex(a)},\\; b = {sp.latex(b)}",
                  f"a = {_txt(a)}, b = {_txt(b)}")
            r.add(f"{prefix}Chuyển hằng số sang vế phải",
                  f"{sp.latex(a * var)} = {sp.latex(-b)}",
                  f"{_txt(a * var)} = {_txt(-b)}")
            sol = sp.simplify(-b / a)
            if a != 1:
                note = f" (với {_txt(a)} ≠ 0)" if a.free_symbols else ""
                r.add(f"{prefix}Chia hai vế cho {_txt(a)}{note}",
                      f"{sp.latex(var)} = {sp.latex(sol)}",
                      f"{var} = {_txt(sol)}")
            return [sol]

        if deg == 2 and all(c.is_number for c in coeffs):
            return self._solve_quadratic(
                coeffs, var, r, preserve_problem_type=preserve_problem_type, prefix=prefix
            )

        if not preserve_problem_type:
            r.problem_type = "polynomial" if deg > 2 else "quadratic"

        _, factor_pairs = sp.factor_list(expr)
        var_factors = [_normalize_poly_sign(f, var) for f, _ in factor_pairs if var in f.free_symbols]
        factored = sp.factor(expr)

        if factored != expr and (len(var_factors) > 1 or (len(var_factors) == 1 and factor_pairs[0][1] > 1)):
            r.add(f"{prefix}Phân tích đa thức thành nhân tử",
                  f"{sp.latex(factored)} = 0", f"{_txt(factored)} = 0")
            if len(var_factors) > 1:
                r.add(
                    f"{prefix}Tích bằng 0 khi từng nhân tử bằng 0",
                    r"\;\text{hoặc}\; ".join(f"{sp.latex(f)} = 0" for f in var_factors),
                    " hoặc ".join(f"{_txt(f)} = 0" for f in var_factors),
                )
            sols: list = []
            for idx, f in enumerate(var_factors, 1):
                sub_prefix = f"{prefix}Nhân tử {idx}: " if len(var_factors) > 1 else prefix
                f_poly = sp.Poly(f, var)
                f_deg = f_poly.degree()
                if f_deg == 1:
                    a, b = f_poly.all_coeffs()
                    sol = sp.simplify(-b / a)
                    if a == 1:
                        r.add(
                            f"{sub_prefix}Giải {_txt(f)} = 0",
                            rf"{sp.latex(f)} = 0 \Leftrightarrow {sp.latex(var)} = {sp.latex(sol)}",
                            f"{_txt(f)} = 0 ⇔ {var} = {_txt(sol)}",
                        )
                    else:
                        r.add(
                            f"{sub_prefix}Giải {_txt(f)} = 0 (chuyển vế rồi chia cho {_txt(a)})",
                            rf"{sp.latex(a * var)} = {sp.latex(-b)} \Leftrightarrow {sp.latex(var)} = {sp.latex(sol)}",
                            f"{_txt(a * var)} = {_txt(-b)} ⇔ {var} = {_txt(sol)}",
                        )
                    sols.append(sol)
                elif f_deg == 2 and all(c.is_number for c in f_poly.all_coeffs()):
                    sols.extend(
                        self._solve_quadratic(
                            f_poly.all_coeffs(), var, r, preserve_problem_type=True, prefix=sub_prefix
                        )
                    )
                else:
                    sub_sols = sp.solve(f, var)
                    if not sub_sols or any(s.has(sp.CRootOf) for s in sub_sols):
                        sub_sols = [sp.Float(v, 8) for v in f_poly.nroots(n=10)]
                        r.add(f"{sub_prefix}Nhân tử bậc {f_deg} không phân tích tiếp được, tính nghiệm số gần đúng",
                              ", ".join(f"{sp.latex(var)} \\approx {sp.latex(s)}" for s in sub_sols),
                              ", ".join(f"{var} ≈ {_txt(s)}" for s in sub_sols))
                    else:
                        r.add(f"{sub_prefix}Giải {_txt(f)} = 0",
                              ", ".join(f"{sp.latex(var)} = {sp.latex(s)}" for s in sub_sols),
                              ", ".join(f"{var} = {_txt(s)}" for s in sub_sols))
                    sols.extend(sub_sols)
            return sols

        sols = sp.solve(expr, var)
        if not sols or any(s.has(sp.CRootOf) for s in sols):
            sols = [sp.Float(v, 8) for v in poly.nroots(n=10)]
            r.add(f"{prefix}Đa thức bậc {deg} không phân tích được nhân tử hữu tỉ, tính nghiệm gần đúng bằng phương pháp số",
                  ", ".join(f"{sp.latex(var)} \\approx {sp.latex(s)}" for s in sols if s.is_real is not False),
                  ", ".join(f"{var} ≈ {_txt(s)}" for s in sols if s.is_real is not False))
        else:
            r.add(f"{prefix}Giải phương trình đa thức",
                  ", ".join(f"{sp.latex(var)} = {sp.latex(s)}" for s in sols),
                  ", ".join(f"{var} = {_txt(s)}" for s in sols))
        return sols

    def _solve_quadratic(
        self,
        coeffs,
        var,
        r: SolveResult,
        *,
        preserve_problem_type: bool = False,
        prefix: str = "",
    ) -> list:
        if not preserve_problem_type:
            r.problem_type = "quadratic"
        a, b, c = coeffs
        r.add(f"{prefix}Phương trình bậc hai dạng ax² + bx + c = 0",
              rf"a = {sp.latex(a)},\; b = {sp.latex(b)},\; c = {sp.latex(c)}",
              f"a = {_txt(a)}, b = {_txt(b)}, c = {_txt(c)}")
        delta = sp.simplify(b ** 2 - 4 * a * c)
        r.add(f"{prefix}Tính biệt thức Δ = b² - 4ac",
              rf"\Delta = b^2 - 4ac = {_lp(b)}^2 - 4 \cdot {_lp(a)} \cdot {_lp(c)} = {sp.latex(delta)}",
              f"Δ = {_tp(b)}² - 4·{_tp(a)}·{_tp(c)} = {_txt(delta)}")
        v = sp.latex(var)
        if delta.is_positive:
            sq = sp.sqrt(delta)
            x1 = sp.simplify((-b + sq) / (2 * a))
            x2 = sp.simplify((-b - sq) / (2 * a))
            r.add(f"{prefix}Δ > 0 nên phương trình có hai nghiệm phân biệt",
                  rf"{v}_{{1,2}} = \frac{{-b \pm \sqrt{{\Delta}}}}{{2a}} = "
                  rf"\frac{{{sp.latex(-b)} \pm {sp.latex(sq)}}}{{{sp.latex(2 * a)}}}",
                  f"{var}1,2 = (-b ± √Δ)/(2a) = ({_txt(-b)} ± {_txt(sq)})/{_txt(2 * a)}")
            r.add(f"{prefix}Tính từng nghiệm",
                  rf"{v}_1 = {sp.latex(x1)},\quad {v}_2 = {sp.latex(x2)}",
                  f"{var}1 = {_txt(x1)}, {var}2 = {_txt(x2)}")
            return [x1, x2]
        if delta.is_zero:
            x0 = sp.simplify(-b / (2 * a))
            r.add(f"{prefix}Δ = 0 nên phương trình có nghiệm kép",
                  rf"{v}_1 = {v}_2 = -\frac{{b}}{{2a}} = {sp.latex(x0)}",
                  f"{var}1 = {var}2 = -b/(2a) = {_txt(x0)}")
            return [x0]
        sq = sp.sqrt(-delta)
        z1 = sp.simplify((-b + sp.I * sq) / (2 * a))
        z2 = sp.simplify((-b - sp.I * sq) / (2 * a))
        r.add(f"{prefix}Δ < 0 nên phương trình vô nghiệm trong tập số thực",
              rf"\text{{(Nghiệm phức: }} {v} = {sp.latex(z1)},\ {v} = {sp.latex(z2)}\text{{)}}",
              f"(Nghiệm phức: {_txt(z1)}, {_txt(z2)})")
        return [z1, z2]

    # ---------------------------------------------------------------- căn / logarit / mũ
    def _solve_radical_or_transcendental(self, lhs: sp.Expr, rhs: sp.Expr, var: sp.Symbol, r: SolveResult) -> list:
        expr = lhs - rhs

        # 1. Dạng chứa căn bậc hai: sqrt(A) = B hoặc k1*sqrt(A) = k2*sqrt(B)
        radicals = sorted(
            [sub for sub in expr.atoms(sp.Pow) if sub.exp == sp.Rational(1, 2) and var in sub.base.free_symbols],
            key=str,
        )
        if len(radicals) == 1:
            rad = radicals[0]
            u = sp.Dummy("u")
            expr_u = expr.xreplace({rad: u})
            if expr_u.is_polynomial(u) and sp.Poly(expr_u, u).degree() == 1:
                c1, c0 = sp.Poly(expr_u, u).all_coeffs()
                if u not in (c1.free_symbols | c0.free_symbols) and not c1.free_symbols:
                    rhs_isolated = sp.simplify(-c0 / c1)
                    if not (lhs == rad and sp.simplify(rhs - rhs_isolated) == 0):
                        r.add("Cô lập căn thức về một vế",
                              f"{sp.latex(rad)} = {sp.latex(rhs_isolated)}",
                              f"{_txt(rad)} = {_txt(rhs_isolated)}")
                    if rhs_isolated.is_number and rhs_isolated.is_negative:
                        r.add("Vế trái là căn bậc hai (≥ 0) nhưng vế phải âm nên phương trình vô nghiệm",
                              rf"{sp.latex(rad)} \ge 0 > {sp.latex(rhs_isolated)}",
                              f"{_txt(rad)} ≥ 0 > {_txt(rhs_isolated)}")
                        return []
                    base = rad.base
                    sq_rhs = sp.expand(rhs_isolated ** 2)
                    sq_ltx = (f"{sp.latex(base)} = \\left({sp.latex(rhs_isolated)}\\right)^2 = {sp.latex(sq_rhs)}"
                              if rhs_isolated.is_Add
                              else f"{sp.latex(base)} = {sp.latex(sq_rhs)}")
                    sq_txt = (f"{_txt(base)} = ({_txt(rhs_isolated)})^2 = {_txt(sq_rhs)}"
                              if rhs_isolated.is_Add
                              else f"{_txt(base)} = {_txt(sq_rhs)}")
                    r.add("Bình phương hai vế để khử căn", sq_ltx, sq_txt)
                    poly_eq = _normalize_poly_sign(sp.expand(base - sq_rhs), var)
                    if poly_eq.is_polynomial(var):
                        return self._solve_polynomial(poly_eq, var, r, preserve_problem_type=True)

        if len(radicals) == 2:
            rad1, rad2 = radicals
            u1, u2 = sp.Dummy("u1"), sp.Dummy("u2")
            expr_u = sp.expand(expr.xreplace({rad1: u1, rad2: u2}))
            c1 = expr_u.coeff(u1)
            c2 = expr_u.coeff(u2)
            rest = sp.simplify(expr_u - c1 * u1 - c2 * u2)
            if rest == 0 and c1.is_number and c2.is_number and (c1 * c2).is_negative:
                if c1.is_negative:
                    c1, c2 = -c1, -c2
                k1, k2 = c1, -c2
                r.add("Chuyển hai căn thức về hai vế không âm",
                      f"{sp.latex(k1 * rad1)} = {sp.latex(k2 * rad2)}",
                      f"{_txt(k1 * rad1)} = {_txt(k2 * rad2)}")
                lhs_sq = sp.expand(k1 ** 2 * rad1.base)
                rhs_sq = sp.expand(k2 ** 2 * rad2.base)
                r.add("Bình phương hai vế",
                      f"{sp.latex(lhs_sq)} = {sp.latex(rhs_sq)}",
                      f"{_txt(lhs_sq)} = {_txt(rhs_sq)}")
                poly_eq = _normalize_poly_sign(sp.expand(lhs_sq - rhs_sq), var)
                if poly_eq.is_polynomial(var):
                    return self._solve_polynomial(poly_eq, var, r, preserve_problem_type=True)

        # 2. Dạng phương trình logarit: log(A) = M hoặc log(A) = log(B)
        logs = sorted([sub for sub in expr.atoms(sp.log) if var in sub.free_symbols], key=str)
        if len(logs) == 1:
            lg = logs[0]
            u = sp.Dummy("u")
            expr_u = expr.xreplace({lg: u})
            if expr_u.is_polynomial(u) and sp.Poly(expr_u, u).degree() == 1:
                c1, c0 = sp.Poly(expr_u, u).all_coeffs()
                if not (c1.free_symbols | c0.free_symbols):
                    m = sp.simplify(-c0 / c1)
                    if not (lhs == lg and sp.simplify(rhs - m) == 0):
                        r.add("Cô lập biểu thức logarit",
                              f"{sp.latex(lg)} = {sp.latex(m)}", f"{_txt(lg)} = {_txt(m)}")
                    exp_m = sp.simplify(sp.exp(m))
                    arg = lg.args[0]
                    r.add("Mũ hóa cơ số e hai vế (log là ln)",
                          f"{sp.latex(arg)} = {sp.latex(exp_m)}",
                          f"{_txt(arg)} = {_txt(exp_m)}")
                    poly_eq = _normalize_poly_sign(sp.expand(arg - exp_m), var)
                    if poly_eq.is_polynomial(var):
                        return self._solve_polynomial(poly_eq, var, r, preserve_problem_type=True)

        if len(logs) == 2:
            lg1, lg2 = logs
            if sp.simplify(expr - (lg1 - lg2)) == 0 or sp.simplify(expr + (lg1 - lg2)) == 0:
                a1, a2 = lg1.args[0], lg2.args[0]
                r.add("Đưa về hai logarit cùng cơ số bằng nhau",
                      rf"{sp.latex(lg1)} = {sp.latex(lg2)} \Rightarrow {sp.latex(a1)} = {sp.latex(a2)}",
                      f"{_txt(lg1)} = {_txt(lg2)} ⇒ {_txt(a1)} = {_txt(a2)}")
                poly_eq = _normalize_poly_sign(sp.expand(a1 - a2), var)
                if poly_eq.is_polynomial(var):
                    return self._solve_polynomial(poly_eq, var, r, preserve_problem_type=True)

        # 3. Dạng phương trình mũ cơ bản: b^A(x) = M
        exps = sorted(
            [sub for sub in expr.atoms(sp.Pow) if var in sub.exp.free_symbols and not sub.base.free_symbols],
            key=str,
        )
        if len(exps) == 1:
            pw = exps[0]
            base, exponent = pw.base, pw.exp
            u = sp.Dummy("u")
            expr_u = expr.xreplace({pw: u})
            if (base.is_positive and base != 1
                    and expr_u.is_polynomial(u) and sp.Poly(expr_u, u).degree() == 1):
                c1, c0 = sp.Poly(expr_u, u).all_coeffs()
                if not (c1.free_symbols | c0.free_symbols):
                    m = sp.simplify(-c0 / c1)
                    if not (lhs == pw and sp.simplify(rhs - m) == 0):
                        r.add("Cô lập lũy thừa chứa ẩn ở số mũ",
                              f"{sp.latex(pw)} = {sp.latex(m)}", f"{_txt(pw)} = {_txt(m)}")
                    if m.is_real and not m.is_positive:
                        r.add("Lũy thừa cơ số dương luôn > 0 nên phương trình vô nghiệm",
                              rf"{sp.latex(pw)} > 0 \ge {sp.latex(m)}",
                              f"{_txt(pw)} > 0 ≥ {_txt(m)}")
                        return []
                    rhs_exp = sp.simplify(sp.log(m) / sp.log(base))
                    r.add(f"Lấy logarit cơ số {_txt(base)} hai vế",
                          f"{sp.latex(exponent)} = {sp.latex(rhs_exp)}",
                          f"{_txt(exponent)} = {_txt(rhs_exp)}")
                    poly_eq = _normalize_poly_sign(sp.expand(exponent - rhs_exp), var)
                    if poly_eq.is_polynomial(var):
                        return self._solve_polynomial(poly_eq, var, r, preserve_problem_type=True)

        # Fallback tổng quát nếu phương trình quá phức tạp (nhiều căn lồng nhau, v.v.)
        candidates = sp.solve(sp.Eq(lhs, rhs), var)
        r.add("Biến đổi đại số tìm nghiệm ứng viên",
              ", ".join(f"{sp.latex(var)} = {sp.latex(c)}" for c in candidates) or r"\varnothing",
              ", ".join(f"{var} = {_txt(c)}" for c in candidates) or "không tìm được nghiệm")
        return candidates

    # ---------------------------------------------------------------- lượng giác
    def _solve_trig(self, lhs, rhs, var, r: SolveResult) -> None:
        r.problem_type = "trigonometric"
        expr = lhs - rhs
        trigs = sorted([sub for sub in expr.atoms(sp.sin, sp.cos, sp.tan) if var in sub.free_symbols], key=str)

        if len(trigs) == 1:
            trig = trigs[0]
            arg = trig.args[0]
            t = sp.Dummy("t")
            expr_t = expr.xreplace({trig: t})
            if (expr_t.is_polynomial(t) and sp.Poly(expr_t, t).degree() == 1
                    and arg.is_polynomial(var) and sp.Poly(arg, var).degree() == 1):
                c1, c0 = sp.Poly(expr_t, t).all_coeffs()
                if not (c1.free_symbols | c0.free_symbols) and all(
                    c.is_number for c in sp.Poly(arg, var).all_coeffs()
                ):
                    m = sp.simplify(-c0 / c1)
                    if not (lhs == trig and sp.simplify(rhs - m) == 0):
                        r.add("Cô lập hàm lượng giác",
                              f"{sp.latex(trig)} = {sp.latex(m)}", f"{_txt(trig)} = {_txt(m)}")

                    fn = trig.func
                    if fn in (sp.sin, sp.cos) and m.is_real and sp.Abs(m) > 1:
                        fn_name = "sin" if fn is sp.sin else "cos"
                        r.add(f"Vì |{_txt(m)}| > 1 mà -1 ≤ {fn_name} ≤ 1 nên phương trình vô nghiệm",
                              rf"\left|{sp.latex(m)}\right| > 1 \Rightarrow S = \varnothing",
                              f"|{_txt(m)}| > 1 ⇒ S = ∅")
                        r.solutions = [sp.EmptySet]
                        r.answer_text = "Phương trình vô nghiệm"
                        r.answer_latex = r"S = \varnothing"
                        return

                    if m.is_real:
                        branches = self._trig_branches(fn, arg, m, r)
                        p, q = sp.Poly(arg, var).all_coeffs()
                        x_branches = [sp.expand((br - q) / p) for br in branches]
                        if arg != var:
                            r.add(
                                f"Giải tìm {var} từ {_txt(arg)} (k ∈ ℤ)",
                                r"\;\text{hoặc}\; ".join(f"{sp.latex(var)} = {sp.latex(xb)}" for xb in x_branches)
                                + r"\quad (k \in \mathbb{Z})",
                                " hoặc ".join(f"{var} = {_txt(xb)}" for xb in x_branches) + "  (k ∈ ℤ)",
                            )
                        sol_set = sp.solveset(sp.Eq(lhs, rhs), var, domain=sp.S.Reals)
                        r.solutions = [sol_set]
                        ans_txt = " hoặc ".join(f"{var} = {_txt(xb)}" for xb in x_branches) + " (k ∈ ℤ)"
                        ans_ltx = (
                            r"\left\{ "
                            + r",\ ".join(f"{sp.latex(xb)}" for xb in x_branches)
                            + r" \;\middle|\; k \in \mathbb{Z} \right\}"
                        )
                        r.answer_text = f"Họ nghiệm: {ans_txt}"
                        r.answer_latex = f"S = {ans_ltx}"
                        return

        sol_set = sp.solveset(sp.Eq(lhs, rhs), var, domain=sp.S.Reals)
        r.add("Giải phương trình lượng giác trên ℝ (n ∈ ℤ)",
              f"S = {sp.latex(sol_set)}", f"S = {_set_txt(sol_set)}")
        r.solutions = [sol_set]
        r.answer_text = f"Tập nghiệm S = {_set_txt(sol_set)}"
        r.answer_latex = f"S = {sp.latex(sol_set)}"

    @staticmethod
    def _trig_branches(fn, arg: sp.Expr, m: sp.Expr, r: SolveResult) -> list[sp.Expr]:
        """Trả về các nhánh nghiệm của arg theo k ∈ ℤ cho sin/cos/tan(arg) = m."""
        if fn is sp.sin:
            if m == 0:
                brs = [K_INT * sp.pi]
                r.add("Áp dụng công thức nghiệm đặc biệt sin(u) = 0",
                      rf"{sp.latex(arg)} = k\pi \quad (k \in \mathbb{{Z}})",
                      f"{_txt(arg)} = k*pi  (k ∈ ℤ)")
                return brs
            if m == 1:
                brs = [sp.pi / 2 + 2 * K_INT * sp.pi]
                r.add("Áp dụng công thức nghiệm đặc biệt sin(u) = 1",
                      rf"{sp.latex(arg)} = \frac{{\pi}}{{2}} + k2\pi \quad (k \in \mathbb{{Z}})",
                      f"{_txt(arg)} = pi/2 + 2*k*pi  (k ∈ ℤ)")
                return brs
            if m == -1:
                brs = [-sp.pi / 2 + 2 * K_INT * sp.pi]
                r.add("Áp dụng công thức nghiệm đặc biệt sin(u) = -1",
                      rf"{sp.latex(arg)} = -\frac{{\pi}}{{2}} + k2\pi \quad (k \in \mathbb{{Z}})",
                      f"{_txt(arg)} = -pi/2 + 2*k*pi  (k ∈ ℤ)")
                return brs
            alpha = sp.simplify(sp.asin(m))
            r.add("Đưa về dạng cơ bản sin(u) = sin(α) với α = arcsin(m)",
                  rf"\alpha = \arcsin\left({sp.latex(m)}\right) = {sp.latex(alpha)}",
                  f"α = arcsin({_txt(m)}) = {_txt(alpha)}")
            brs = [alpha + 2 * K_INT * sp.pi, sp.simplify(sp.pi - alpha) + 2 * K_INT * sp.pi]
            r.add("Áp dụng công thức hai họ nghiệm của sin(u) = sin(α)",
                  rf"{sp.latex(arg)} = {sp.latex(brs[0])} \;\text{{hoặc}}\; "
                  rf"{sp.latex(arg)} = {sp.latex(brs[1])} \quad (k \in \mathbb{{Z}})",
                  f"{_txt(arg)} = {_txt(brs[0])} hoặc {_txt(arg)} = {_txt(brs[1])}  (k ∈ ℤ)")
            return brs

        if fn is sp.cos:
            if m == 0:
                brs = [sp.pi / 2 + K_INT * sp.pi]
                r.add("Áp dụng công thức nghiệm đặc biệt cos(u) = 0",
                      rf"{sp.latex(arg)} = \frac{{\pi}}{{2}} + k\pi \quad (k \in \mathbb{{Z}})",
                      f"{_txt(arg)} = pi/2 + k*pi  (k ∈ ℤ)")
                return brs
            if m == 1:
                brs = [2 * K_INT * sp.pi]
                r.add("Áp dụng công thức nghiệm đặc biệt cos(u) = 1",
                      rf"{sp.latex(arg)} = k2\pi \quad (k \in \mathbb{{Z}})",
                      f"{_txt(arg)} = 2*k*pi  (k ∈ ℤ)")
                return brs
            if m == -1:
                brs = [sp.pi + 2 * K_INT * sp.pi]
                r.add("Áp dụng công thức nghiệm đặc biệt cos(u) = -1",
                      rf"{sp.latex(arg)} = \pi + k2\pi \quad (k \in \mathbb{{Z}})",
                      f"{_txt(arg)} = pi + 2*k*pi  (k ∈ ℤ)")
                return brs
            alpha = sp.simplify(sp.acos(m))
            r.add("Đưa về dạng cơ bản cos(u) = cos(α) với α = arccos(m)",
                  rf"\alpha = \arccos\left({sp.latex(m)}\right) = {sp.latex(alpha)}",
                  f"α = arccos({_txt(m)}) = {_txt(alpha)}")
            brs = [alpha + 2 * K_INT * sp.pi, -alpha + 2 * K_INT * sp.pi]
            r.add("Áp dụng công thức hai họ nghiệm của cos(u) = cos(α)",
                  rf"{sp.latex(arg)} = \pm {sp.latex(alpha)} + k2\pi \quad (k \in \mathbb{{Z}})",
                  f"{_txt(arg)} = ±{_txt(alpha)} + 2*k*pi  (k ∈ ℤ)")
            return brs

        # fn is sp.tan
        alpha = sp.simplify(sp.atan(m))
        if m != 0:
            r.add("Đưa về dạng cơ bản tan(u) = tan(α) với α = arctan(m)",
                  rf"\alpha = \arctan\left({sp.latex(m)}\right) = {sp.latex(alpha)}",
                  f"α = arctan({_txt(m)}) = {_txt(alpha)}")
        brs = [sp.simplify(alpha + K_INT * sp.pi)]
        r.add("Áp dụng công thức họ nghiệm tan(u) = tan(α)",
              rf"{sp.latex(arg)} = {sp.latex(brs[0])} \quad (k \in \mathbb{{Z}})",
              f"{_txt(arg)} = {_txt(brs[0])}  (k ∈ ℤ)")
        return brs

    @staticmethod
    def _conclude_roots(var, real_roots, complex_roots, r: SolveResult) -> None:
        if not real_roots:
            r.answer_text = "Phương trình vô nghiệm (trong tập số thực)"
            r.answer_latex = r"S = \varnothing"
            if complex_roots:
                r.answer_text += "; nghiệm phức: " + ", ".join(_txt(z) for z in complex_roots)
        elif len(real_roots) == 1:
            s = real_roots[0]
            r.answer_text = f"Phương trình có nghiệm duy nhất {var} = {_txt(s)}"
            r.answer_latex = f"{sp.latex(var)} = {sp.latex(s)}"
        else:
            r.answer_text = f"Phương trình có {len(real_roots)} nghiệm: " + ", ".join(
                f"{var} = {_txt(s)}" for s in real_roots)
            r.answer_latex = r"S = \left\{" + ", ".join(sp.latex(s) for s in real_roots) + r"\right\}"

    # ---------------------------------------------------------------- bất phương trình
    def _solve_inequality(self, op, lhs_d, lhs, rhs_d, rhs, r: SolveResult) -> None:
        r.problem_type = "inequality"
        rel = REL_CLASSES[op]
        r.add("Bất phương trình ban đầu", f"{sp.latex(lhs_d)} {REL_LATEX[op]} {sp.latex(rhs_d)}",
              f"{_txt(lhs_d)} {REL_TEXT[op]} {_txt(rhs_d)}")
        symbols = lhs.free_symbols | rhs.free_symbols
        if not symbols:
            lv, rv = sp.simplify(lhs), sp.simplify(rhs)
            lv_num, rv_num = complex(lv.evalf(15)), complex(rv.evalf(15))

            def _side_fmt(val: sp.Expr, cnum: complex) -> tuple[str, str]:
                ltx, txt = sp.latex(val), _txt(val)
                if not (val.is_Integer or val.is_Rational or isinstance(val, sp.Float)) and abs(cnum.imag) < 1e-12:
                    approx = f"{cnum.real:.6g}"
                    return rf"{ltx} \approx {approx}", f"{txt} ≈ {approx}"
                return ltx, txt

            lv_ltx, lv_txt = _side_fmt(lv, lv_num)
            rv_ltx, rv_txt = _side_fmt(rv, rv_num)
            r.add(
                "Tính giá trị hai vế",
                rf"\text{{VT}} = {lv_ltx},\quad \text{{VP}} = {rv_ltx}",
                f"VT = {lv_txt}, VP = {rv_txt}",
            )

            try:
                ok = bool(rel(lv, rv))
            except TypeError:
                if abs(lv_num.imag) >= 1e-12 or abs(rv_num.imag) >= 1e-12:
                    raise ValueError("Không thể so sánh số phức trong bất đẳng thức")
                a, b = lv_num.real, rv_num.real
                cmp_map = {
                    "<": a < b,
                    ">": a > b,
                    "<=": a <= b + 1e-12,
                    ">=": a >= b - 1e-12,
                    "!=": abs(a - b) > 1e-12,
                }
                ok = cmp_map[op]

            lv_cmp = f"{lv_num.real:.6g}" if abs(lv_num.imag) < 1e-12 else _txt(lv)
            rv_cmp = f"{rv_num.real:.6g}" if abs(rv_num.imag) < 1e-12 else _txt(rv)
            verdict = "Đúng" if ok else "Sai"
            r.add(
                "So sánh hai vế",
                rf"{lv_cmp} {REL_LATEX[op]} {rv_cmp} \Rightarrow \text{{{verdict}}}",
                f"{lv_cmp} {REL_TEXT[op]} {rv_cmp} ⇒ {verdict}",
            )
            r.solutions = [ok]
            r.answer_text = "Bất đẳng thức ĐÚNG" if ok else "Bất đẳng thức SAI"
            r.answer_latex = rf"\text{{{verdict}}}"
            return
        if len(symbols) > 1:
            raise ValueError("Chỉ hỗ trợ bất phương trình một ẩn")
        var = next(iter(symbols))

        conditions = self._domain_conditions([lhs_d, rhs_d], var)
        self._add_domain_step(conditions, var, r)

        expr = sp.expand(lhs - rhs)
        if expr.is_polynomial(var):
            r.add("Chuyển vế đưa vế phải về 0",
                  f"{sp.latex(expr)} {REL_LATEX[op]} 0", f"{_txt(expr)} {REL_TEXT[op]} 0")
            poly = sp.Poly(expr, var)
            deg = poly.degree()
            if deg == 1:
                a, b = poly.all_coeffs()
                new_op = REL_FLIP[op] if a.is_negative else op
                title = f"Chuyển hằng số sang vế phải rồi chia hai vế cho {_txt(a)}"
                if a.is_negative and op != "!=":
                    title += " (hệ số âm nên đổi chiều bất đẳng thức)"
                bound = sp.simplify(-b / a)
                r.add(title, f"{sp.latex(var)} {REL_LATEX[new_op]} {sp.latex(bound)}",
                      f"{var} {REL_TEXT[new_op]} {_txt(bound)}")
            elif deg == 2 and all(c.is_number for c in poly.all_coeffs()):
                self._quadratic_inequality_steps(poly.all_coeffs(), op, var, r)
            elif deg >= 3:
                roots = self._solve_polynomial(
                    expr, var, r, preserve_problem_type=True, add_transpose_step=False,
                    prefix="Xét phương trình vế trái bằng 0: ",
                )
                real_pts = sorted(_unique([sp.simplify(c) for c in roots if c.is_real is not False]),
                                  key=_sort_key)
                self._add_sign_table_step(expr, real_pts, var, r)
        else:
            together = sp.together(lhs - rhs)
            num, den = sp.fraction(together)
            num, den = sp.expand(num), sp.expand(den)
            if var in den.free_symbols and num.is_polynomial(var) and den.is_polynomial(var):
                r.add("Chuyển vế và quy đồng mẫu thức (không khử mẫu vì chưa biết dấu mẫu)",
                      rf"\frac{{{sp.latex(num)}}}{{{sp.latex(den)}}} {REL_LATEX[op]} 0",
                      f"({_txt(num)}) / ({_txt(den)}) {REL_TEXT[op]} 0")
                num_roots = [c for c in sp.solve(num, var) if c.is_real is not False]
                den_roots = [c for c in sp.solve(den, var) if c.is_real is not False]
                num_ltx = ", ".join(sp.latex(c) for c in num_roots) or r"\varnothing"
                den_ltx = ", ".join(sp.latex(c) for c in den_roots) or r"\varnothing"
                num_txt = ", ".join(_txt(c) for c in num_roots) or "vô nghiệm"
                den_txt = ", ".join(_txt(c) for c in den_roots) or "vô nghiệm"
                r.add("Tìm nghiệm của tử thức và mẫu thức",
                      rf"\text{{Tử }} = 0 \Rightarrow {sp.latex(var)} \in \{{{num_ltx}\}};\quad "
                      rf"\text{{Mẫu }} = 0 \Rightarrow {sp.latex(var)} \in \{{{den_ltx}\}}",
                      f"Tử = 0 ⇒ {var}: {num_txt}; Mẫu = 0 ⇒ {var}: {den_txt}")
                crit = sorted(_unique([sp.simplify(c) for c in (num_roots + den_roots)]), key=_sort_key)
                self._add_sign_table_step(together, crit, var, r)
            else:
                r.add("Chuyển vế",
                      f"{sp.latex(expr)} {REL_LATEX[op]} 0", f"{_txt(expr)} {REL_TEXT[op]} 0")

        sol_set = sp.solveset(rel(lhs, rhs), var, domain=sp.S.Reals)
        r.add("Kết luận tập nghiệm", f"S = {sp.latex(sol_set)}", f"S = {_set_txt(sol_set)}")
        r.solutions = [sol_set]
        r.answer_text = f"Tập nghiệm S = {_set_txt(sol_set)}"
        r.answer_latex = f"S = {sp.latex(sol_set)}"

    def _quadratic_inequality_steps(self, coeffs, op: str, var: sp.Symbol, r: SolveResult) -> None:
        a, b, c = coeffs
        delta = sp.simplify(b ** 2 - 4 * a * c)
        a_sign = "> 0" if a.is_positive else "< 0"
        r.add("Xét tam thức bậc hai f(x) = ax² + bx + c ở vế trái",
              rf"a = {sp.latex(a)}\ ({a_sign}),\; b = {sp.latex(b)},\; c = {sp.latex(c)};\quad "
              rf"\Delta = {_lp(b)}^2 - 4 \cdot {_lp(a)} \cdot {_lp(c)} = {sp.latex(delta)}",
              f"a = {_txt(a)} ({a_sign}), b = {_txt(b)}, c = {_txt(c)}; Δ = {_txt(delta)}")
        v = sp.latex(var)
        if delta.is_positive:
            sq = sp.sqrt(delta)
            r1 = sp.simplify((-b - sq) / (2 * a))
            r2 = sp.simplify((-b + sq) / (2 * a))
            x1, x2 = sorted([r1, r2], key=_sort_key)
            r.add("Δ > 0 nên f(x) = 0 có hai nghiệm phân biệt (sắp theo thứ tự tăng dần)",
                  rf"{v}_1 = {sp.latex(x1)} < {v}_2 = {sp.latex(x2)}",
                  f"{var}1 = {_txt(x1)} < {var}2 = {_txt(x2)}")
            in_sign = "-" if a.is_positive else "+"
            out_sign = "+" if a.is_positive else "-"
            r.add(
                "Xét dấu f(x) theo quy tắc 'trong trái, ngoài cùng' so với hệ số a",
                rf"\left(-\infty;\, {sp.latex(x1)}\right): {out_sign} \;\Big|\; "
                rf"\left({sp.latex(x1)};\, {sp.latex(x2)}\right): {in_sign} \;\Big|\; "
                rf"\left({sp.latex(x2)};\, +\infty\right): {out_sign}",
                f"(-∞; {_txt(x1)}): {out_sign} | ({_txt(x1)}; {_txt(x2)}): {in_sign} | ({_txt(x2)}; +∞): {out_sign}",
            )
        elif delta.is_zero:
            x0 = sp.simplify(-b / (2 * a))
            sign_word = "dương (> 0)" if a.is_positive else "âm (< 0)"
            r.add(f"Δ = 0 nên f(x) có nghiệm kép {var} = {_txt(x0)} và luôn {sign_word} với mọi {var} ≠ {_txt(x0)}",
                  rf"f({v}) = {sp.latex(a)}\left({v} - {sp.latex(x0)}\right)^2,\quad {v}_0 = {sp.latex(x0)}",
                  f"f({var}) = {_txt(a)}*({var} - {_txt(x0)})^2, nghiệm kép {var}0 = {_txt(x0)}")
        else:
            sign_word = "dương (> 0)" if a.is_positive else "âm (< 0)"
            sign_sym = "> 0" if a.is_positive else "< 0"
            r.add(f"Δ < 0 nên f(x) vô nghiệm thực và luôn cùng dấu với a ({sign_word}) với mọi {var} ∈ ℝ",
                  rf"f({v}) {sign_sym},\ \forall {v} \in \mathbb{{R}}",
                  f"f({var}) {sign_sym} với mọi {var} ∈ ℝ")

    @staticmethod
    def _add_sign_table_step(expr: sp.Expr, critical_points: Sequence, var: sp.Symbol, r: SolveResult) -> None:
        """Lập bảng xét dấu vế trái trên từng khoảng giữa các điểm tới hạn thực."""
        try:
            pts = [(p, float(sp.N(p))) for p in critical_points]
        except (TypeError, ValueError):
            return
        if not pts:
            val = complex(sp.N(expr.subs(var, 0)))
            if abs(val.imag) < 1e-9 and abs(val.real) > 1e-12:
                sg = "> 0" if val.real > 0 else "< 0"
                r.add("Vế trái không đổi dấu trên toàn bộ ℝ",
                      rf"\text{{VT }} {sg},\ \forall {sp.latex(var)} \in \mathbb{{R}}",
                      f"VT {sg} với mọi {var} ∈ ℝ")
            return

        test_points = [pts[0][1] - 1.0]
        for i in range(len(pts) - 1):
            test_points.append(0.5 * (pts[i][1] + pts[i + 1][1]))
        test_points.append(pts[-1][1] + 1.0)

        bounds_ltx = [r"-\infty"] + [sp.latex(p) for p, _ in pts] + [r"+\infty"]
        bounds_txt = ["-∞"] + [_txt(p) for p, _ in pts] + ["+∞"]
        seg_ltx, seg_txt = [], []
        for idx, tp in enumerate(test_points):
            val = complex(sp.N(expr.subs(var, tp)))
            sg = "+" if val.real > 0 else "-"
            seg_ltx.append(rf"\left({bounds_ltx[idx]};\, {bounds_ltx[idx + 1]}\right): {sg}")
            seg_txt.append(f"({bounds_txt[idx]}; {bounds_txt[idx + 1]}): {sg}")
        r.add("Xét dấu vế trái trên từng khoảng trục số",
              r" \;\Big|\; ".join(seg_ltx), " | ".join(seg_txt))
