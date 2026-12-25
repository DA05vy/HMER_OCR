import sympy as sp
import pytest

from hmer.solver import MathSolver, normalize_expression, tokens_to_expression

solver = MathSolver()


def ok(problem):
    res = solver.solve(problem)
    assert res.success, res.error
    assert res.steps
    return res


# ------------------------------------------------------------------ chuẩn hóa
@pytest.mark.parametrize("raw, expected", [
    ("2×x²+3=7", "2*x**2+3=7"),
    ("2x++3=7", "2x+3=7"),
    ("2x+-3=7", "2x-3=7"),
    ("(2x+3=7", "(2x+3)=7"),
    ("2x+=7", "2x=7"),
    ("x^2 ÷ 4", "x**2 / 4"),
    ("3x)+1=4", "3x+1=4"),
])
def test_normalize(raw, expected):
    assert normalize_expression(raw) == expected


def test_tokens_to_expression():
    assert tokens_to_expression(["2", "x", "^", "2", "-", "8", "=", "0"]) == "2x**2-8=0"
    assert tokens_to_expression(["sqrt", "(", "x", ")", "=", "3"]).replace(" ", "") == "sqrt(x)=3"


# ------------------------------------------------------------------ biểu thức
def test_arithmetic():
    res = ok("(2+3)*4-6/2")
    assert res.problem_type == "arithmetic"
    assert res.solutions == [17]


def test_arithmetic_fraction():
    res = ok("1/3+1/6")
    assert res.solutions == [sp.Rational(1, 2)]


def test_division_by_zero_is_reported():
    res = solver.solve("5/0")
    assert not res.success


def test_simplify_expression():
    res = ok("(x+1)^2-x^2")
    assert res.problem_type == "simplify"
    assert sp.simplify(res.solutions[0] - (2 * sp.Symbol("x") + 1)) == 0


def test_identity():
    assert ok("2+3=5").solutions == [True]
    assert ok("2*3=5").solutions == [False]


# ------------------------------------------------------------------ phương trình
def test_linear():
    res = ok("2x+3=7")
    assert res.problem_type == "linear"
    assert res.solutions == [2]


def test_linear_both_sides():
    assert ok("3x-5=x+7").solutions == [6]


def test_quadratic_two_roots():
    res = ok("x^2-5x+6=0")
    assert res.problem_type == "quadratic"
    assert res.solutions == [2, 3]


def test_quadratic_double_root():
    assert ok("x^2-4x+4=0").solutions == [2]


def test_quadratic_no_real_root():
    res = ok("x^2+1=0")
    assert res.problem_type == "quadratic"
    assert res.solutions == []
    assert "vô nghiệm" in res.answer_text


def test_quadratic_irrational():
    res = ok("x^2-2=0")
    assert set(res.solutions) == {sp.sqrt(2), -sp.sqrt(2)}


def test_tokens_input():
    res = ok(["2", "x", "^", "2", "-", "8", "=", "0"])
    assert res.solutions == [-2, 2]


def test_cubic():
    res = ok("x^3-6x^2+11x-6=0")
    assert res.problem_type == "polynomial"
    assert res.solutions == [1, 2, 3]


def test_rational_equation():
    res = ok("1/(x-1)=2")
    assert res.problem_type == "rational"
    assert res.solutions == [sp.Rational(3, 2)]


def test_rational_rejects_root():
    res = ok("x^2/(x-1)=1/(x-1)")
    assert res.solutions == [-1]  # x = 1 bị loại do ĐKXĐ


def test_sqrt_equation():
    res = ok("sqrt(x)=x-2")
    assert res.solutions == [4]
    assert ok("sqrtx=3").solutions == [9]
    assert ok(["sqrt", "x", "+", "1", "=", "4"]).solutions == [9]


def test_two_variables():
    res = ok("2x+4y=8")
    y = sp.Symbol("y")
    assert sp.simplify(res.solutions[0] - (4 - 2 * y)) == 0


def test_trig():
    res = ok("sin(x)=0")
    assert res.problem_type == "trigonometric"


# ------------------------------------------------------------------ bất phương trình
def test_inequality():
    res = ok("2x+1<5")
    assert res.problem_type == "inequality"
    assert res.solutions[0] == sp.Interval.open(-sp.oo, 2)


def test_inequality_negative_coefficient():
    res = ok("-3x+3>=0")
    assert res.solutions[0] == sp.Interval(-sp.oo, 1)


# ------------------------------------------------------------------ đầu vào lỗi
@pytest.mark.parametrize("bad", ["", "=+=", "2x=3=4", "((("])
def test_bad_input_does_not_crash(bad):
    res = solver.solve(bad)
    assert not res.success and res.error


def test_display_has_no_minus_one_artifact():
    res = ok("sqrt(x)=x-2")
    assert "1*2" not in res.steps[0].text and "x - 2" in res.steps[0].text


def test_output_formats():
    res = ok("x^2-5x+6=0")
    assert "Δ" in res.to_text()
    assert "$$" in res.to_markdown()
    assert res.to_dict()["solutions"] == ["2", "3"]


def test_solve_cli_accepts_leading_minus():
    from solve import parse_solve_args
    args = parse_solve_args(["--markdown", "-3x+3>=0", "-(x+1)=2"])
    assert args.markdown is True
    assert args.problems == ["-3x+3>=0", "-(x+1)=2"]


# ------------------------------------------------------------------ kiểm tra giải chi tiết từng bước (nâng cấp)
def test_rational_shows_numerator_solving_steps():
    res = ok("1/(x-1)=2")
    assert res.problem_type == "rational"
    assert res.solutions == [sp.Rational(3, 2)]
    full_txt = res.to_text()
    # Phải có ĐKXĐ tương đương x ≠ 1 và bước chia hệ số khi giải tử thức
    assert "x ≠ 1" in full_txt
    assert "Chia hai vế" in full_txt


def test_sqrt_shows_squaring_and_extraneous_rejection():
    res = ok("sqrt(x)=x-2")
    assert res.problem_type == "radical"
    assert res.solutions == [4]
    full_txt = res.to_text()
    # Phải có bước bình phương hai vế, lập Δ giải PT bậc hai, và loại nghiệm x = 1
    assert "Bình phương hai vế" in full_txt
    assert "Δ" in full_txt
    assert "x = 1 (loại" in full_txt
    assert "x = 4 (nhận)" in full_txt


def test_log_and_exponential_step_by_step():
    res_log = ok("log(2x-1)=0")
    assert res_log.solutions == [1]
    assert "Mũ hóa" in res_log.to_text()

    res_exp = ok("2^(x+1)=8")
    assert res_exp.solutions == [2]
    assert "logarit cơ số 2" in res_exp.to_text()


def test_cubic_solves_each_factor_including_quadratic_factor():
    # (x - 1)(x^2 + 2x - 1) = x^3 + x^2 - 3x + 1 = 0
    res = ok("x^3 + x^2 - 3x + 1 = 0")
    assert res.problem_type == "polynomial"
    assert len(res.solutions) == 3
    full_txt = res.to_text()
    assert "Phân tích đa thức thành nhân tử" in full_txt
    assert "Nhân tử 1" in full_txt or "Nhân tử 2" in full_txt
    assert "Δ" in full_txt


def test_trig_shows_basic_angle_and_branches():
    res = ok("2*sin(x)-1=0")
    assert res.problem_type == "trigonometric"
    full_txt = res.to_text()
    assert "Cô lập hàm lượng giác" in full_txt
    assert "arcsin" in full_txt
    assert "pi/6" in full_txt

    res_no = ok("sin(x)=2")
    assert res_no.solutions == [sp.EmptySet]
    assert "vô nghiệm" in res_no.answer_text


def test_quadratic_and_rational_inequalities_show_sign_analysis():
    res_q = ok("x^2-5x+6<0")
    assert res_q.problem_type == "inequality"
    assert res_q.solutions[0] == sp.Interval.open(2, 3)
    txt_q = res_q.to_text()
    assert "Δ" in txt_q
    assert "trong trái, ngoài cùng" in txt_q

    res_r = ok("(x-3)/(x-1)<=0")
    assert res_r.solutions[0] == sp.Interval.Lopen(1, 3)
    txt_r = res_r.to_text()
    assert "quy đồng mẫu thức" in txt_r
    assert "Xét dấu vế trái" in txt_r
