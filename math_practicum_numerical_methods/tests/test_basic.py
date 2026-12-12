"""Тесты численных методов из src/algorithms.py.

Запуск из папки модуля ``math_practicum_numerical_methods``::

    pytest tests/

Идея проверок одна и та же: метод запускается там, где ответ известен заранее
(корень или интеграл вычисляется точно), и результат сравнивается с эталоном.
"""

import math

import pytest
from scipy import integrate, optimize

from src.algorithms import (
    integrate_simpson,
    integrate_trapezoid,
    solve_bisection,
    solve_newton,
)

SQRT2 = math.sqrt(2)
EXP_MINUS_1 = math.e - 1                   # интеграл от e^x по отрезку [0, 1]


def parabola(x):                           # уравнение parabola(x) = 0 имеет корень sqrt(2)
    return x ** 2 - 2


def parabola_derivative(x):
    return 2 * x


class TestBisection:
    def test_finds_known_root(self):
        root = solve_bisection(parabola, 1, 2, tol=1e-10)
        assert root == pytest.approx(SQRT2, abs=1e-10)

    @pytest.mark.parametrize("limits", [(1, 2), (2, 1)])
    def test_order_of_limits_does_not_matter(self, limits):
        assert solve_bisection(parabola, *limits, tol=1e-12) == pytest.approx(SQRT2, abs=1e-12)

    def test_root_at_endpoint_is_returned(self):
        assert solve_bisection(lambda x: x - 2, 2, 5) == 2

    def test_no_sign_change_raises(self):
        # parabola(x) > 0 на всём отрезке [2, 3]: корня там нет, метод неприменим.
        with pytest.raises(ValueError):
            solve_bisection(parabola, 2, 3)

    def test_nonpositive_tolerance_raises(self):
        with pytest.raises(ValueError):
            solve_bisection(parabola, 1, 2, tol=0)

    def test_unreachable_tolerance_raises(self):
        with pytest.raises(RuntimeError):
            solve_bisection(parabola, 1, 2, tol=1e-300, max_iter=10)

    def test_number_of_iterations_matches_formula(self):
        # Априорная оценка: n >= log2((b - a) / tol). Для отрезка длины 1 и tol = 1e-3 это 10.
        history = []
        solve_bisection(parabola, 1, 2, tol=1e-3, history=history)
        assert len(history) == math.ceil(math.log2(1.0 / 1e-3)) == 10

    def test_history_ends_with_returned_root(self):
        history = []
        root = solve_bisection(parabola, 1, 2, history=history)
        assert history[-1]["x"] == root
        assert all(row["f"] == parabola(row["x"]) for row in history)

    def test_error_estimate_is_guaranteed(self):
        # В каждой итерации истинная погрешность середины отрезка не больше заявленной оценки.
        history = []
        solve_bisection(parabola, 1, 2, tol=1e-8, history=history)
        assert all(abs(row["x"] - SQRT2) <= row["err_est"] for row in history)


class TestNewton:
    def test_finds_known_root(self):
        root = solve_newton(parabola, parabola_derivative, x0=1.0, tol=1e-12)
        assert root == pytest.approx(SQRT2, abs=1e-12)

    def test_needs_far_fewer_iterations_than_bisection(self):
        newton_history = []
        solve_newton(parabola, parabola_derivative, x0=1.0, tol=1e-12, history=newton_history)
        bisection_history = []
        solve_bisection(parabola, 1, 2, tol=1e-12, history=bisection_history)
        assert len(newton_history) - 1 <= 6            # нулевая строка истории — само x0
        assert len(bisection_history) == 40

    def test_convergence_is_quadratic(self):
        # Пока погрешность велика по сравнению с машинной точностью, каждое следующее
        # приближение точнее квадрата предыдущей погрешности: e_{k+1} < e_k ** 2.
        history = []
        solve_newton(parabola, parabola_derivative, x0=1.0, tol=1e-12, history=history)
        errors = [abs(row["x"] - SQRT2) for row in history]
        large = [e for e in errors if e > 1e-8]
        assert len(large) == 4
        for prev, cur in zip(large, large[1:]):
            assert cur < prev ** 2

    def test_history_step_is_distance_between_approximations(self):
        history = []
        tol = 1e-10
        solve_newton(parabola, parabola_derivative, x0=1.0, tol=tol, history=history)
        xs = [row["x"] for row in history]
        assert math.isnan(history[0]["err_est"])           # для x0 оценка погрешности неизвестна
        assert [row["err_est"] for row in history[1:]] == [
            abs(cur - prev) for prev, cur in zip(xs, xs[1:])
        ]
        assert all(row["f"] == parabola(row["x"]) for row in history)
        # Останов срабатывает на первом же шаге не длиннее tol.
        assert history[-1]["err_est"] <= tol < history[-2]["err_est"]

    def test_exact_root_at_start_returns_immediately(self):
        # x0 = 1 — корень тройной кратности: производная там нулевая, но метод уже у цели.
        history = []
        f = lambda x: (x - 1) ** 3
        df = lambda x: 3 * (x - 1) ** 2
        assert solve_newton(f, df, x0=1.0, history=history) == 1.0
        assert len(history) == 1

    def test_zero_derivative_raises(self):
        # x0 = 0 — точка минимума parabola: касательная горизонтальна, шаг невозможен.
        with pytest.raises(ValueError):
            solve_newton(parabola, parabola_derivative, x0=0.0)

    def test_cycle_is_reported_as_divergence(self):
        # Классический пример: для x^3 - 2x + 2 метод из x0 = 0 зацикливается
        # на последовательности 0 -> 1 -> 0 -> 1 -> ...
        f = lambda x: x ** 3 - 2 * x + 2
        df = lambda x: 3 * x ** 2 - 2
        history = []
        with pytest.raises(RuntimeError):
            solve_newton(f, df, x0=0.0, max_iter=20, history=history)
        assert [row["x"] for row in history[:5]] == [0.0, 1.0, 0.0, 1.0, 0.0]


class TestTrapezoid:
    def test_exact_for_linear_function(self):
        # Интеграл от 3x + 1 по [0, 2] равен 8; уже одна трапеция даёт точный ответ.
        assert integrate_trapezoid(lambda x: 3 * x + 1, 0, 2, 1) == pytest.approx(8.0)

    def test_error_falls_four_times_when_n_doubles(self):
        # Погрешность O(h^2): при удвоении числа отрезков она уменьшается примерно в 4 раза.
        errors = [abs(integrate_trapezoid(math.exp, 0, 1, n) - EXP_MINUS_1) for n in (10, 20, 40)]
        assert errors[0] / errors[1] == pytest.approx(4, rel=0.01)
        assert errors[1] / errors[2] == pytest.approx(4, rel=0.01)

    def test_reversed_limits_change_sign(self):
        value = integrate_trapezoid(math.exp, 1, 0, 50)
        assert value == pytest.approx(-EXP_MINUS_1, abs=1e-4)

    @pytest.mark.parametrize("n", [0, -2, 4.5])
    def test_invalid_n_raises(self, n):
        with pytest.raises(ValueError):
            integrate_trapezoid(math.exp, 0, 1, n)


class TestSimpson:
    def test_exact_for_cubic_polynomial(self):
        # Метод Симпсона точен для многочленов степени не выше 3 — хватает n = 2.
        f = lambda x: x ** 3 - 6 * x ** 2 + 4 * x - 1
        assert integrate_simpson(f, 0, 1, 2) == pytest.approx(-0.75)

    def test_error_falls_sixteen_times_when_n_doubles(self):
        # Погрешность O(h^4): при удвоении числа отрезков она уменьшается примерно в 16 раз.
        errors = [abs(integrate_simpson(math.exp, 0, 1, n) - EXP_MINUS_1) for n in (10, 20, 40)]
        assert errors[0] / errors[1] == pytest.approx(16, rel=0.05)
        assert errors[1] / errors[2] == pytest.approx(16, rel=0.05)

    @pytest.mark.parametrize("n", [1, 11])
    def test_odd_n_raises(self, n):
        with pytest.raises(ValueError):
            integrate_simpson(math.exp, 0, 1, n)


class TestAgainstScipy:
    """Эталон — библиотечные реализации из SciPy."""

    def test_roots_match_brentq(self):
        # Уравнение cos(x) = x имеет корень ≈ 0.739085.
        f = lambda x: math.cos(x) - x
        reference = optimize.brentq(f, 0, 1, xtol=1e-14)
        assert solve_bisection(f, 0, 1, tol=1e-12) == pytest.approx(reference, abs=1e-12)
        assert solve_newton(f, lambda x: -math.sin(x) - 1, x0=0.5, tol=1e-12) == pytest.approx(
            reference, abs=1e-12
        )

    def test_integrals_match_quad(self):
        # Интеграл Гаусса от e^(-x^2) по [0, 1] ≈ 0.746824.
        f = lambda x: math.exp(-x ** 2)
        reference, _ = integrate.quad(f, 0, 1)
        assert abs(integrate_trapezoid(f, 0, 1, 1000) - reference) < 1e-6
        assert abs(integrate_simpson(f, 0, 1, 100) - reference) < 1e-9
