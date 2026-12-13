"""Тесты визуализаций из src/plots.py.

Проверяется не внешний вид, а соответствие картинки математике: нарисованные
отрезки и касательные совпадают с итерациями методов, закрашенная площадь
равна значению формулы, виджеты перестраивают график при изменении параметров.
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ipywidgets import FloatSlider, IntSlider, ToggleButtons, VBox
from matplotlib.figure import Figure
from matplotlib.patches import Polygon

from src import plots
from src.algorithms import integrate_simpson, integrate_trapezoid, solve_bisection, solve_newton


def cubic(x):                          # уравнение cubic(x) = 0, корень на отрезке [1, 2]
    return x ** 3 - x - 2


def cubic_derivative(x):
    return 3 * x ** 2 - 1


def cycling(x):                        # классический пример: метод Ньютона зацикливается
    return x ** 3 - 2 * x + 2


def cycling_derivative(x):
    return 3 * x ** 2 - 2


ROOT = 1.5213797068045676


def _tangents(ax):
    return [line for line in ax.lines if line.get_label().startswith("касательная")]


def _solid_lines(ax):
    return [line for line in ax.lines if line.get_linestyle() == "-"]


def _dashed_lines(ax):
    return [line for line in ax.lines if line.get_linestyle() == "--"]


def _area(polygon):
    """Площадь многоугольника по формуле шнурков (со знаком: учитывает части под осью)."""
    xs, ys = polygon.get_xy()[:, 0], polygon.get_xy()[:, 1]
    return 0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))


class TestStaticPlots:
    @pytest.mark.parametrize(
        "build",
        [
            lambda: plots.plot_function_and_root(cubic, 1, 2),
            lambda: plots.plot_bisection_steps(cubic, 1, 2),
            lambda: plots.plot_newton_steps(cubic, cubic_derivative, 1.0),
            lambda: plots.plot_convergence({"бисекция": [{"k": 1, "x": 1.5}]}, ROOT),
            lambda: plots.plot_integral_approximation(math.exp, 0, 1, 4),
            lambda: plots.plot_integral_approximation(math.exp, 0, 1, 4, "simpson"),
            lambda: plots.plot_integration_convergence(math.exp, 0, 1, math.e - 1),
        ],
    )
    def test_returns_figure_with_finite_limits(self, build):
        fig = build()
        assert isinstance(fig, Figure)
        for ax in fig.axes:
            assert all(math.isfinite(limit) for limit in ax.get_xlim() + ax.get_ylim())

    def test_function_and_root_is_marked(self):
        fig = plots.plot_function_and_root(cubic, 2, 1)          # порядок концов не важен
        ax = fig.axes[0]
        (star,) = [line for line in ax.lines if line.get_marker() == "*"]
        assert star.get_xdata()[0] == pytest.approx(ROOT, abs=1e-10)
        assert ax.get_xlim() == (1.0, 2.0)

    def test_function_without_sign_change_is_drawn_without_root(self):
        fig = plots.plot_function_and_root(lambda x: x * x + 1, -1, 1)
        assert not [line for line in fig.axes[0].lines if line.get_marker() == "*"]

    def test_bisection_picture_shows_halving_intervals(self):
        fig = plots.plot_bisection_steps(cubic, 1, 2, max_steps=5)
        ax_function, ax_intervals = fig.axes
        bars = [line for line in ax_intervals.lines if line.get_linewidth() == 7]
        dots = [line for line in ax_intervals.lines if line.get_marker() == "o"]
        assert len(bars) == len(dots) == 5
        assert list(bars[0].get_xdata()) == [1.0, 2.0]
        for number, (bar, dot) in enumerate(zip(bars, dots), start=1):
            left, right = bar.get_xdata()
            assert list(bar.get_ydata()) == [number, number]       # своя линия на каждой итерации
            if number > 1:
                previous = bars[number - 2].get_xdata()
                # каждый следующий отрезок вложен в предыдущий
                assert previous[0] <= left <= right <= previous[1]
                assert right - left == pytest.approx((previous[1] - previous[0]) / 2)
            assert dot.get_xdata()[0] == pytest.approx((left + right) / 2)   # его середина
            assert dot.get_ydata()[0] == number
        (midpoints_line,) = [line for line in ax_function.lines if line.get_marker() == "o"]
        assert list(midpoints_line.get_xdata()) == pytest.approx(
            [dot.get_xdata()[0] for dot in dots]
        )

    @pytest.mark.parametrize(
        "steps, words",
        [(1, "1 шаг"), (2, "2 шага"), (5, "5 шагов"), (11, "11 шагов"), (21, "21 шаг")],
    )
    def test_russian_plural_forms_in_titles(self, steps, words):
        fig = plots.plot_bisection_steps(cubic, 1, 2, max_steps=steps)
        assert words in fig.axes[0].get_title()

    @pytest.mark.parametrize("method, name", [("trapezoid", "трапеций"), ("simpson", "Симпсона")])
    def test_integral_title_keeps_the_method_name(self, method, name):
        # имя собственное не должно превращаться в «симпсона» из-за capitalize()
        fig = plots.plot_integral_approximation(math.exp, 0, 1, n=4, method=method)
        assert fig.axes[0].get_title().startswith(f"Метод {name} при $n = 4$")

    def test_bisection_picture_requires_applicable_data(self):
        with pytest.raises(ValueError, match="одного знака"):
            plots.plot_bisection_steps(lambda x: x * x + 1, -1, 1)      # нет смены знака
        with pytest.raises(ValueError, match="натуральным"):
            plots.plot_bisection_steps(cubic, 1, 2, max_steps=0)

    def test_newton_picture_draws_real_tangents(self):
        fig = plots.plot_newton_steps(cubic, cubic_derivative, 1.0, n_steps=5)
        tangents = _tangents(fig.axes[0])
        assert len(tangents) == 5
        x_k = 1.0
        for tangent in tangents:
            (x_start, x_end), (y_start, y_end) = tangent.get_xdata(), tangent.get_ydata()
            # касательная начинается в точке касания на графике и доведена до оси абсцисс
            assert (x_start, y_start) == pytest.approx((x_k, cubic(x_k)))
            assert y_end == 0
            assert x_end == pytest.approx(x_k - cubic(x_k) / cubic_derivative(x_k))
            x_k = x_end
        assert x_k == pytest.approx(ROOT, abs=1e-6)       # приближения сходятся к корню

    def test_newton_picture_survives_failure(self):
        # Зацикливание: четыре касательные, но метод не сходится — рисунок строится без ошибок.
        fig = plots.plot_newton_steps(cycling, cycling_derivative, 0.0, n_steps=4, x_range=(-3, 3))
        assert len(_tangents(fig.axes[0])) == 4
        # Масштаб по y выбран по значениям в точках итераций, а не по всему графику
        # (на отрезке [-3, 3] значения функции доходят до 24 — касательные сжались бы к оси).
        assert fig.axes[0].get_ylim()[1] < 4
        # Нулевая производная в стартовой точке: ни одного шага, но рисунок есть.
        fig = plots.plot_newton_steps(lambda x: x * x - 2, lambda x: 2 * x, 0.0, n_steps=3)
        assert _tangents(fig.axes[0]) == []
        assert "0 шагов" in fig.axes[0].get_title()

    def test_convergence_picture_shows_true_errors(self):
        history_bisection, history_newton = [], []
        solve_bisection(cubic, 1, 2, tol=1e-8, history=history_bisection)
        root = solve_newton(cubic, cubic_derivative, 1.0, tol=1e-8, history=history_newton)
        histories = {"бисекция": history_bisection, "Ньютон": history_newton}
        fig = plots.plot_convergence(histories, root)

        line_bisection, line_newton = fig.axes[0].lines
        assert list(line_bisection.get_xdata()) == [row["k"] for row in history_bisection]
        expected = [abs(row["x"] - root) for row in history_newton]
        assert np.isnan(line_newton.get_ydata()[-1])       # точное совпадение с корнем: нуль → NaN
        np.testing.assert_allclose(line_newton.get_ydata()[:-1], expected[:-1])

    @pytest.mark.parametrize(
        "f, a, b, n",
        [
            (math.exp, 0, 1, 4),                           # график над осью
            (lambda x: x ** 3 - 6 * x ** 2 + 4 * x - 1, -1, 3, 6),   # график пересекает ось
        ],
    )
    @pytest.mark.parametrize("method", ["trapezoid", "simpson"])
    def test_integral_picture_area_equals_formula(self, f, a, b, n, method):
        formula = {"trapezoid": integrate_trapezoid, "simpson": integrate_simpson}[method]
        fig = plots.plot_integral_approximation(f, a, b, n, method)
        drawn = sum(_area(patch) for patch in fig.axes[0].patches if isinstance(patch, Polygon))
        value = formula(f, a, b, n)
        assert drawn == pytest.approx(abs(value), rel=1e-3)
        assert f"= {value:.6f}" in fig.axes[0].get_title()

    def test_integral_picture_rejects_bad_input(self):
        with pytest.raises(ValueError, match="Неизвестный метод"):
            plots.plot_integral_approximation(math.exp, 0, 1, 4, "rectangles")
        with pytest.raises(ValueError, match="чётным"):
            plots.plot_integral_approximation(math.exp, 0, 1, 5, "simpson")

    def test_integration_convergence_slopes(self):
        fig = plots.plot_integration_convergence(math.exp, 0, 1, math.e - 1, n_values=(4, 8, 16))
        ax = fig.axes[0]
        expected = [abs(integrate_trapezoid(math.exp, 0, 1, n) - (math.e - 1)) for n in (4, 8, 16)]
        np.testing.assert_allclose(_solid_lines(ax)[0].get_ydata(), expected)
        for line, slope in zip(_dashed_lines(ax), (-2, -4)):
            fitted = np.polyfit(np.log(line.get_xdata()), np.log(line.get_ydata()), 1)[0]
            assert fitted == pytest.approx(slope)
        assert [label.get_text() for label in ax.get_xticklabels()] == ["4", "8", "16"]

    def test_integration_convergence_tolerates_exact_formula(self):
        # Для кубического многочлена формула Симпсона точна: нулевую погрешность заменяем на NaN.
        fig = plots.plot_integration_convergence(lambda x: x ** 3, 0, 1, 0.25, n_values=(2, 4, 8))
        assert np.all(np.isnan(_solid_lines(fig.axes[0])[1].get_ydata()))


class TestInteractivePlots:
    # Виджет Output перехватывает сообщения только при работающем ядре Jupyter, поэтому
    # тексты проверяются через функции, которые их составляют, а виджеты — по поведению.

    def test_messages_explain_the_result(self):
        value = integrate_simpson(math.exp, 0, 1, 10)
        message = plots._integral_message(math.exp, 0, 1, 10, "simpson", math.e - 1)
        assert message.startswith(f"S_10 = {value:.6f}") and "погрешность" in message
        assert plots._integral_message(math.exp, 0, 1, 4, "trapezoid", None) == "T_4 = 1.727222"
        assert "не сошёлся" in plots._newton_outcome(cycling, cycling_derivative, 0.0)
        outcome = plots._newton_outcome(cycling, cycling_derivative, -1.5)
        assert "Сошёлся за" in outcome and "x ≈ -1.76929" in outcome
        assert "Производная" in plots._newton_outcome(lambda x: x * x - 2, lambda x: 2 * x, 0.0)
        # производную нельзя вычислить в точке, куда пришёл метод, — сообщение то же
        root_of = lambda x: math.sqrt(x) - 0.5
        outcome = plots._newton_outcome(root_of, lambda x: 1 / (2 * math.sqrt(x)), 1.0)
        assert "Производная" in outcome and "не определена" in outcome

    def test_bisection_messages_match_iterations(self):
        square = lambda x: x * x - 2  # noqa: E731    # корень на [1; 2]
        # шаг 3 делит отрезок [1.25; 1.5]: середина 1.375, гарантия точности — половина его длины
        assert plots._bisection_message(square, 1, 2, 3) == (
            "Шаг 3: отрезок [1.250000; 1.500000] длиной 2.50e-01; приближение x = 1.375000, "
            "гарантированная погрешность не больше 1.25e-01."
        )
        assert plots._bisection_message(square, 2, 1, 1).endswith("длиной 1.00e+00; приближение "
                                                                  "x = 1.500000, гарантированная "
                                                                  "погрешность не больше 5.00e-01.")
        endpoint = plots._bisection_message(lambda x: x - 1, 1, 2, 3)   # корень — конец отрезка
        assert endpoint == "Корень совпал с концом отрезка — итераций не потребовалось."
        with pytest.raises(ValueError, match="одного знака"):        # метод неприменим — это не «ноль шагов»
            plots._bisection_message(lambda x: x * x + 1, -1, 1, 3)

    def test_integral_widget_rebuilds_picture_on_changes(self):
        widget = plots.interactive_integral(math.exp, 0, 1, n_max=10, exact=math.e - 1)
        assert isinstance(widget, VBox)
        n_slider, method_toggle = widget.children[0].children
        assert isinstance(n_slider, IntSlider) and isinstance(method_toggle, ToggleButtons)
        # шаг 2: предлагаются только чётные n, они годятся для обеих формул
        assert (n_slider.min, n_slider.max, n_slider.step) == (2, 10, 2)
        assert plt.get_fignums() == []                # показанный график сразу закрывается

        n_slider.value = 10
        method_toggle.value = "simpson"
        # и после перестроения показанные графики не накапливаются
        assert plt.get_fignums() == []

    def test_newton_widget_rebuilds_picture_on_changes(self):
        widget = plots.interactive_newton(
            cycling, cycling_derivative, x_range=(-3, 3), step=0.5, x0=0.0
        )
        x_slider, steps_slider = widget.children[0].children
        assert isinstance(x_slider, FloatSlider)
        assert (x_slider.min, x_slider.max, x_slider.step, x_slider.value) == (-3.0, 3.0, 0.5, 0.0)

        x_slider.value = -1.5
        steps_slider.value = 2
        assert plt.get_fignums() == []

    def test_bisection_widget_rebuilds_picture_on_changes(self, monkeypatch):
        requested, explained = [], []

        def fake_plot(f, a, b, max_steps=6):         # запоминает, сколько шагов попросил виджет
            requested.append(max_steps)
            return plt.figure()

        def fake_message(f, a, b, steps):
            explained.append(steps)
            return ""

        monkeypatch.setattr(plots, "plot_bisection_steps", fake_plot)
        monkeypatch.setattr(plots, "_bisection_message", fake_message)
        widget = plots.interactive_bisection(cubic, 1, 2, n_max=6)
        (steps_slider,) = widget.children[0].children
        assert isinstance(steps_slider, IntSlider)
        assert (steps_slider.min, steps_slider.max, steps_slider.value) == (1, 6, 2)
        assert requested == [2] and explained == [2]   # картинка и пояснение построены сразу
        assert plt.get_fignums() == []                 # показанный график сразу закрывается

        steps_slider.value = 6
        assert requested == [2, 6] and explained == [2, 6]   # после движения ползунка — перестроены
        assert plt.get_fignums() == []                 # и не накапливаются

        (only_step,) = plots.interactive_bisection(cubic, 1, 2, n_max=1).children[0].children
        assert (only_step.min, only_step.max, only_step.value) == (1, 1, 1)

    @pytest.mark.parametrize(
        "function, a, b, n_max, message",
        [
            (lambda x: x * x + 1, -1, 1, 5, "одного знака"),      # нет смены знака
            (lambda x: x - 1, 1, 2, 5, "ни одной итерации"),      # корень — конец отрезка
            (cubic, 1, 2, 0, "натуральным"),                     # недопустимое число шагов
            (cubic, 1, 2, 2.5, "натуральным"),
        ],
    )
    def test_bisection_widget_rejects_bad_input(self, function, a, b, n_max, message):
        with pytest.raises(ValueError, match=message):
            plots.interactive_bisection(function, a, b, n_max=n_max)
