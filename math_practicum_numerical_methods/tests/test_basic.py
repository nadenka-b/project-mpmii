"""Тесты кода из src/: численных методов (algorithms.py), генератора заданий и
проверки ответов (tasks.py).

Запуск из папки модуля ``math_practicum_numerical_methods``::

    pytest tests/

Идея проверок одна и та же: метод запускается там, где ответ известен заранее
(корень или интеграл вычисляется точно), и результат сравнивается с эталоном.
"""

import math

import pytest
import sympy as sp
from scipy import integrate, optimize

from src import tasks
from src.algorithms import (
    bisection_iterations,
    integrate_simpson,
    integrate_trapezoid,
    solve_bisection,
    solve_newton,
)
from src.tasks import TASK_TYPES, check_answer, feedback, generate_task, generate_variants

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

    @pytest.mark.parametrize(
        "a, b, tol, expected",
        [
            (1, 2, 1e-3, 10),           # log2(1000) ≈ 9.97
            (0, 1, 2 ** -10, 10),       # отношение длины к точности — точная степень двойки
            (2, 5, 1e-6, 22),           # log2(3 000 000) ≈ 21.5
            (0, 0.05, 0.1, 1),          # отрезок уже короче точности
            (1, 1, 0.1, 1),             # вырожденный отрезок
        ],
    )
    def test_iteration_count_formula(self, a, b, tol, expected):
        assert bisection_iterations(a, b, tol) == expected
        assert bisection_iterations(b, a, tol) == expected

    @pytest.mark.parametrize("tol", [0.1, 0.01, 1e-3, 1e-6, 2 ** -20])
    def test_iteration_count_matches_actual_run(self, tol):
        # Корень sqrt(2) иррациональный, поэтому середины отрезков в него не попадают
        # и метод останавливается ровно там, где предсказывает формула.
        for lo, hi in [(0, 2), (1, 2), (1.2, 1.8), (1.4, 1.5)]:
            history = []
            solve_bisection(parabola, lo, hi, tol=tol, history=history)
            assert len(history) == bisection_iterations(lo, hi, tol)

    def test_iteration_count_rejects_bad_tolerance(self):
        with pytest.raises(ValueError):
            bisection_iterations(1, 2, 0)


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

    def test_overflow_inside_iterations_is_reported_as_divergence(self):
        # e^x - 1000: из далёкого начала x0 = -8 метод прыгает в точку x ≈ 2972,
        # где exp(x) переполняется; наружу должно выходить сообщение метода, а не OverflowError
        f = lambda x: math.exp(x) - 1000
        with pytest.raises(RuntimeError, match="разошёлся"):
            solve_newton(f, math.exp, x0=-8.0)

    def test_leaving_the_domain_is_reported_as_divergence(self):
        # sqrt(1 - x^2): из x0 = 0.5 первый шаг выводит в точку x = 2 за область определения
        f = lambda x: math.sqrt(1 - x * x)
        df = lambda x: -x / math.sqrt(1 - x * x)
        with pytest.raises(RuntimeError, match="разошёлся"):
            solve_newton(f, df, x0=0.5)

    def test_undefined_derivative_stops_the_method(self):
        # sqrt(x) - 0.5: из x0 = 1 метод попадает точно в x = 0, где производная бесконечна
        f = lambda x: math.sqrt(x) - 0.5
        df = lambda x: 1 / (2 * math.sqrt(x))
        with pytest.raises(ValueError, match="производная"):
            solve_newton(f, df, x0=1.0)

    def test_error_at_the_start_point_is_not_hidden(self):
        # ошибка в самой начальной точке — ошибка аргументов: тип исключения сохраняется
        with pytest.raises(OverflowError):
            solve_newton(math.exp, math.exp, x0=2000.0)
        with pytest.raises(ValueError):
            solve_newton(math.log, lambda x: 1 / x, x0=-1.0)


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


def _as_function(polynomial):
    return sp.lambdify(tasks.X, polynomial, "numpy")


NEWTON_G = tasks.X - (tasks.X ** 3 - 2 * tasks.X - 5) / (3 * tasks.X ** 2 - 2)


class TestTaskGenerator:
    """Генератор заданий: воспроизводимость по семени и корректность ответов."""

    REQUIRED_KEYS = {"type", "condition", "answer", "tol", "hint", "solution", "params"}

    @pytest.mark.parametrize("task_type", TASK_TYPES)
    def test_same_seed_gives_same_task(self, task_type):
        assert generate_task(42, task_type) == generate_task(42, task_type)

    @pytest.mark.parametrize("task_type", TASK_TYPES)
    def test_task_has_all_fields_filled(self, task_type):
        for seed in range(10):
            task = generate_task(seed, task_type)
            assert set(task) == self.REQUIRED_KEYS
            assert task["type"] == task_type
            assert task["condition"].strip() and task["hint"].strip() and task["solution"].strip()
            assert task["tol"] >= 0

    @pytest.mark.parametrize(
        "task_type", [task_type for task_type in TASK_TYPES if task_type != "theory"]
    )
    def test_different_seeds_give_different_tasks(self, task_type):
        conditions = {generate_task(seed, task_type)["condition"] for seed in range(50)}
        assert len(conditions) == 50

    @pytest.mark.parametrize("task_type", ["root_bisection", "root_newton"])
    def test_root_task_is_solvable_by_its_method(self, task_type):
        # Студент, решивший задачу названным в ней методом с указанной точностью,
        # должен пройти проверку.
        for seed in range(15):
            task = generate_task(seed, task_type)
            p = task["params"]
            f = _as_function(p["polynomial"])
            if task_type == "root_bisection":
                found = solve_bisection(f, p["a"], p["b"], tol=p["eps"])
            else:
                df = _as_function(sp.diff(p["polynomial"], tasks.X))
                found = solve_newton(f, df, p["x0"], tol=p["eps"])
            assert check_answer(found, task["answer"], task["tol"])
            assert task["answer"] == pytest.approx(optimize.brentq(f, p["a"], p["b"]), abs=1e-12)
            assert p["a"] < task["answer"] < p["b"]

    @pytest.mark.parametrize("task_type", ["root_bisection", "root_newton"])
    def test_root_task_says_how_many_decimals_to_write(self, task_type):
        # Студент, округливший ответ до числа знаков, указанного в условии, должен пройти проверку.
        for seed in range(30):
            task = generate_task(seed, task_type)
            decimals = task["params"]["decimals"]
            assert f"не меньше чем с {decimals} знаками после запятой" in task["condition"]
            assert check_answer(f"{task['answer']:.{decimals}f}", task["answer"], task["tol"])

    @pytest.mark.parametrize(
        "eps, decimals", [(0.1, 2), (0.05, 3), (0.001, 4), (1e-4, 5), (1e-6, 7), (1e-8, 9)]
    )
    def test_answer_decimals_is_one_more_than_in_eps(self, eps, decimals):
        assert tasks._answer_decimals(eps) == decimals

    def test_iteration_count_matches_actual_iterations(self):
        for seed in range(20):
            task = generate_task(seed, "bisection_iterations")
            p = task["params"]
            history = []
            f = _as_function(p["polynomial"])
            solve_bisection(f, p["a"], p["b"], tol=p["eps"], history=history)
            assert isinstance(task["answer"], int)
            assert len(history) == task["answer"]

    @pytest.mark.parametrize("task_type", ["integral_trapezoid", "integral_simpson"])
    def test_integral_answer_is_the_value_of_the_formula(self, task_type):
        formula = {
            "integral_trapezoid": integrate_trapezoid,
            "integral_simpson": integrate_simpson,
        }
        for seed in range(10):
            task = generate_task(seed, task_type)
            p = task["params"]
            f = _as_function(p["polynomial"])
            assert isinstance(task["answer"], float)
            value = formula[task_type](f, p["a"], p["b"], p["n"])
            assert check_answer(value, task["answer"], task["tol"])

    @pytest.mark.parametrize("round_nodes", [False, True], ids=["exact nodes", "nodes rounded"])
    @pytest.mark.parametrize("task_type", ["integral_trapezoid", "integral_simpson"])
    def test_hand_computation_with_rounding_passes(self, task_type, round_nodes):
        # Ручной счёт по таблице значений, округлённой до четырёх знаков, с итогом
        # до трёх знаков должен засчитываться — допуск задачи это предусматривает.
        # Во втором случае студент округляет до четырёх знаков и сами узлы.
        for seed in range(15):
            task = generate_task(seed, task_type)
            p = task["params"]
            f = _as_function(p["polynomial"])
            a, b, n = p["a"], p["b"], p["n"]
            h = (b - a) / n
            nodes = [a + i * h for i in range(n + 1)]
            if round_nodes:
                nodes = [round(x, 4) for x in nodes]
            y = [round(float(f(x)), 4) for x in nodes]
            if task_type == "integral_trapezoid":
                value = h / 2 * (y[0] + y[-1] + 2 * sum(y[1:-1]))
            else:
                value = h / 3 * (y[0] + y[-1] + 4 * sum(y[1:-1:2]) + 2 * sum(y[2:-1:2]))
            assert check_answer(round(value, 3), task["answer"], task["tol"])

    @pytest.mark.parametrize("task_type", ["integral_trapezoid", "integral_simpson"])
    def test_exact_integral_is_not_accepted_instead_of_the_formula(self, task_type):
        # Первообразная не заменяет расчёт по формуле: точный интеграл не засчитывается как ответ.
        for seed in range(40):
            task = generate_task(seed, task_type)
            p = task["params"]
            exact = float(sp.integrate(p["polynomial"], (tasks.X, p["a"], p["b"])))
            assert abs(task["answer"] - exact) > 2 * task["tol"]
            assert not check_answer(f"{exact:.3f}", task["answer"], task["tol"])

    def test_integral_nodes_are_short_decimals(self):
        # Узлы вроде 0.375 удобно считать вручную; бесконечные дроби вроде 1/6 не возникают.
        for task_type in ("integral_trapezoid", "integral_simpson"):
            for seed in range(40):
                p = generate_task(seed, task_type)["params"]
                step = (p["b"] - p["a"]) / p["n"]
                for i in range(p["n"] + 1):
                    node = p["a"] + i * step
                    assert abs(node - round(node, 3)) < 1e-9

    def test_simpson_task_uses_a_quartic_polynomial(self):
        # На кубических многочленах формула Симпсона точна, и задача теряет смысл.
        for seed in range(20):
            polynomial = generate_task(seed, "integral_simpson")["params"]["polynomial"]
            assert sp.degree(polynomial) == 4

    def test_newton_formula_answer_is_the_newton_function(self):
        for seed in range(10):
            task = generate_task(seed, "newton_formula")
            polynomial = task["params"]["polynomial"]
            expected = tasks.X - polynomial / sp.diff(polynomial, tasks.X)
            assert task["answer"].free_symbols == {tasks.X}
            assert sp.simplify(task["answer"] - expected) == 0

    def test_theory_answer_points_to_the_correct_option(self):
        for seed in range(40):
            task = generate_task(seed, "theory")
            options = task["params"]["options"]
            assert len(set(options)) == 4
            assert 1 <= int(task["answer"]) <= 4
            chosen = options[int(task["answer"]) - 1]
            # в списке вопросов верный ответ всегда записан первым
            assert any(chosen == question["options"][0] for question in tasks._THEORY_QUESTIONS)

    def test_variants_are_distinct_and_reproducible(self):
        for task_type in TASK_TYPES:
            variants = generate_variants(6, 2026, task_type)
            assert len({variant["condition"] for variant in variants}) == 6
            assert variants == generate_variants(6, 2026, task_type)
            for variant in variants:      # каждый вариант воспроизводится по своему семени
                single = generate_task(variant["seed"], task_type)
                assert single == {key: variant[key] for key in single}

    def test_variants_skip_repeated_conditions(self, monkeypatch):
        # Искусственный генератор с всего тремя разными условиями.
        def few_tasks(seed, task_type="root_bisection"):
            condition = f"Задача {seed % 3}"
            return {"type": task_type, "condition": condition}

        monkeypatch.setattr(tasks, "generate_task", few_tasks)
        variants = tasks.generate_variants(3, 1, "root_bisection")
        conditions = sorted(variant["condition"] for variant in variants)
        assert conditions == ["Задача 0", "Задача 1", "Задача 2"]
        with pytest.raises(ValueError):               # четырёх разных условий не существует
            tasks.generate_variants(4, 1, "root_bisection")

    def test_unknown_task_type_raises(self):
        with pytest.raises(ValueError, match="Неизвестный тип задания"):
            generate_task(1, "quadratic_formula")
        with pytest.raises(ValueError, match="Неизвестный тип задания"):
            generate_variants(3, 1, "quadratic_formula")

    @pytest.mark.parametrize("n", [0, -2, 2.5])
    def test_number_of_variants_must_be_natural(self, n):
        with pytest.raises(ValueError, match="натуральным"):
            generate_variants(n, 1)


class TestCheckAnswer:
    """Проверка ответов: числа с допуском, символьные выражения, выбор варианта."""

    def test_numbers_are_compared_with_tolerance(self):
        assert check_answer(1.32472, 1.3247179, tol=1e-3)
        assert not check_answer(1.326, 1.3247179, tol=1e-3)
        assert check_answer(10, 10.0000001)             # допуск по умолчанию — 1e-6
        assert not check_answer(10, 10.01, tol=1e-6)

    def test_comma_is_accepted_as_decimal_separator(self):
        assert check_answer("1,3247", 1.32472, tol=1e-3)

    @pytest.mark.parametrize("answer", ["−1.3247", "−1,3247"])
    def test_typographic_minus_is_accepted_as_number(self, answer):
        # минус «−» получается, если скопировать число из формулы в ноутбуке
        assert check_answer(answer, -1.32472, tol=1e-3)

    def test_typographic_minus_is_accepted_in_formula(self):
        assert check_answer("x − (x^3 − 2x − 5)/(3x^2 − 2)", NEWTON_G)

    @pytest.mark.parametrize("wrong", ["abc", "", None, [1.5], True, "nan", "inf", float("nan")])
    def test_non_numeric_answer_is_wrong_but_not_an_error(self, wrong):
        assert not check_answer(wrong, 1.5)

    def test_boolean_is_not_a_number(self):
        assert not check_answer(True, 1.0)
        assert not check_answer(False, 0.0)

    def test_integer_answer_requires_exact_match(self):
        assert check_answer("12", 12, tol=0)
        assert check_answer(12.0, 12, tol=0)
        assert not check_answer(13, 12, tol=0)
        assert not check_answer(12.5, 12, tol=0)

    @pytest.mark.parametrize(
        "expression",
        [
            "x - (x**3 - 2*x - 5)/(3*x**2 - 2)",       # запись по формуле
            "x - (x^3 - 2x - 5)/(3x^2 - 2)",           # знак ^ и опущенный знак умножения
            "(2*x**3 + 5)/(3*x**2 - 2)",               # приведено к общему знаменателю
            "х - (х**3 - 2*х - 5)/(3*х**2 - 2)",       # русская «х» вместо латинской
        ],
    )
    def test_symbolic_answer_accepts_equivalent_expressions(self, expression):
        assert check_answer(expression, NEWTON_G)

    @pytest.mark.parametrize(
        "wrong",
        [
            "x",
            "x - (x**3 - 2*x - 5)/(3*x**2 + 2)",       # ошибка в производной
            "x - (x**3 - 2*x - 5)/(",                  # выражение не разбирается
            "2",
            "x, y",                                     # несколько выражений через запятую
            "(x, 1)",
            "[1, 2]",
            "'abc'",                                    # текстовая константа — не формула
        ],
    )
    def test_symbolic_answer_rejects_wrong_expressions(self, wrong):
        assert not check_answer(wrong, NEWTON_G)

    def test_choice_answer_ignores_spaces_and_punctuation(self):
        assert check_answer("2", "2")
        assert check_answer(2, "2")
        assert check_answer(" 2) ", "2")
        assert not check_answer("3", "2")

    def test_unsupported_reference_answer_raises(self):
        with pytest.raises(TypeError):
            check_answer(1, [1, 2])


class TestFeedback:
    """Комментарий к проверке объясняет вероятную ошибку."""

    def test_correct_answer_is_approved(self):
        task = generate_task(0, "root_bisection")
        assert feedback(round(task["answer"], 6), task) == "Верно!"

    def test_messages_point_to_the_likely_mistake(self):
        task = generate_task(0, "root_bisection")
        # близко к верному, но за пределами допуска
        assert "допуск" in feedback(task["answer"] + 5 * task["tol"], task)
        assert "Пересчитайте" in feedback(task["answer"] + 100, task)           # явная ошибка
        assert "числом" in feedback("корень", task)                              # ответ не число
        assert "номер варианта" in feedback("9", generate_task(0, "theory"))
        assert "разобрать" in feedback("x - (", generate_task(0, "newton_formula"))
        assert "разобрать" in feedback("x, y", generate_task(0, "newton_formula"))
        assert "производную" in feedback("x", generate_task(0, "newton_formula"))

    def test_formula_with_wrong_variable_is_explained(self):
        task = generate_task(0, "newton_formula")
        message = feedback(str(task["answer"]).replace("x", "t"), task)
        assert "переменную x" in message
        assert "производную" not in message

    def test_number_with_comma_without_quotes_is_explained(self):
        # В ноутбуке ответ вписывают в код: выражение 3,7785 без кавычек — это кортеж.
        task = generate_task(0, "root_bisection")
        message = feedback((3, 7785), task)
        assert "кавычках" in message
        assert not check_answer((3, 7785), task["answer"], task["tol"])
        assert "числом" in feedback([1.5, 2], task)             # список чисел — не такая запись
