"""Визуализации учебного модуля «Численные методы в Jupyter: от теории к эксперименту».

Функции модуля показывают математическую суть методов:

* :func:`plot_function_and_root` — график функции и найденный корень;
* :func:`plot_bisection_steps` — как метод бисекции сужает отрезок;
* :func:`plot_newton_steps` — касательные метода Ньютона;
* :func:`plot_convergence` — погрешность методов по итерациям;
* :func:`plot_integral_approximation` — трапеции и параболы, заменяющие график;
* :func:`plot_integration_convergence` — погрешность интегрирования
  в зависимости от числа отрезков;
* :func:`interactive_bisection`, :func:`interactive_integral`,
  :func:`interactive_newton` — те же картины с ползунками (ipywidgets; нужны
  Jupyter Notebook или JupyterLab).

Статические функции возвращают объект ``matplotlib.figure.Figure``. В ноутбуке
покажите его функцией ``display`` и сразу закройте функцией ``plt.close``:
рисунок, оставленный открытым до конца ячейки, Jupyter напечатает второй раз.
Интерактивные функции возвращают виджет: оставьте его последним выражением
ячейки или передайте в ``display``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from ipywidgets import FloatSlider, HBox, IntSlider, Output, ToggleButtons, VBox
from IPython.display import display
from matplotlib.figure import Figure

from src.algorithms import (
    integrate_simpson,
    integrate_trapezoid,
    solve_bisection,
    solve_newton,
)

__all__ = [
    "plot_function_and_root",
    "plot_bisection_steps",
    "plot_newton_steps",
    "plot_convergence",
    "plot_integral_approximation",
    "plot_integration_convergence",
    "interactive_bisection",
    "interactive_integral",
    "interactive_newton",
]

_UNREACHABLE_TOL = 1e-300    # «недостижимая» точность: метод делает ровно заданное число шагов
_GRID = {"linestyle": "--", "alpha": 0.5}
_WIDGET_STYLE = {"description_width": "190px"}
_WIDGET_LAYOUT = {"width": "460px"}

_INTEGRALS = {
    # метод: название для заголовка, обозначение, формула из src.algorithms, порядок точности
    "trapezoid": ("метод трапеций", "T", integrate_trapezoid, 2),
    "simpson": ("метод Симпсона", "S", integrate_simpson, 4),
}


def _plural(number, one, few, many):
    """Выбирает форму слова по числу: 1 шаг, 2 шага, 5 шагов."""
    if number % 10 == 1 and number % 100 != 11:
        return one
    if 2 <= number % 10 <= 4 and not 12 <= number % 100 <= 14:
        return few
    return many


def _sample(f, left, right, n_points):
    """Точки для графика функции ``f`` на отрезке ``[left, right]``."""
    x = np.linspace(left, right, n_points)
    return x, np.array([f(t) for t in x], dtype=float)


def _decorate(ax, title, xlabel="x", ylabel=None, grid_axis="both", grid_which="major"):
    """Приводит оси к единому виду: сетка, подписи, заголовок и легенда."""
    ax.grid(False)
    ax.grid(axis=grid_axis, which=grid_which, **_GRID)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()


def _trace(solver, args, steps, expected_errors):
    """Возвращает данные первых ``steps`` шагов итерационного метода.

    Метод запускается с недостижимой точностью и не более чем ``steps``
    итерациями, поэтому в ``history`` попадают ровно первые шаги — даже если
    метод в итоге не сходится (например, зацикливается).

    Args:
        solver: :func:`src.algorithms.solve_bisection` или :func:`src.algorithms.solve_newton`.
        args: аргументы ``solver`` до ``tol``.
        steps: сколько шагов нужно.
        expected_errors: исключения, которые означают «метод остановился раньше»,
            а не ошибку в данных; в этом случае возвращается то, что успело накопиться.
    """
    history = []
    try:
        solver(*args, tol=_UNREACHABLE_TOL, max_iter=steps, history=history)
    except expected_errors:
        pass
    return history


def _check_method(method):
    if method not in _INTEGRALS:
        raise ValueError(
            f"Неизвестный метод интегрирования {method!r}. Допустимые: {', '.join(_INTEGRALS)}."
        )


def plot_function_and_root(
    f, a, b, root=None, n_points=500, title="График функции и корень уравнения"
):
    """Строит график функции на ``[a, b]`` и отмечает корень уравнения ``f(x) = 0``.

    Если ``root`` не задан, корень ищется методом бисекции на этом же отрезке;
    когда смены знака нет, график строится без корня.

    Args:
        f: функция одного аргумента.
        a, b: концы отрезка (порядок не важен).
        root: известное приближение корня или ``None``.
        n_points: число точек графика.
        title: заголовок.

    Returns:
        Объект ``Figure``.
    """
    a, b = sorted((float(a), float(b)))
    if root is None:
        try:
            root = solve_bisection(f, a, b, tol=1e-12)
        except (ValueError, RuntimeError):
            root = None
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    x, y = _sample(f, a, b, n_points)
    ax.plot(x, y, color="steelblue", linewidth=2, label="$y = f(x)$")
    ax.axhline(0, color="black", linewidth=1)
    if root is not None:
        root = float(root)
        ax.axvline(root, color="crimson", linestyle=":", linewidth=1.5)
        ax.plot([root], [0], marker="*", markersize=16, color="crimson", linestyle="none",
                label=f"корень $x^* \\approx {root:.6f}$")
    _decorate(ax, title, ylabel="$y$")
    ax.set_xlim(a, b)
    return fig


def plot_bisection_steps(f, a, b, max_steps=6, n_points=500):
    """Показывает первые шаги метода бисекции.

    Слева — график функции и середины отрезков, справа — сами отрезки
    на каждой итерации: они вложены друг в друга и вдвое короче предыдущего.

    Args:
        f: функция одного аргумента.
        a, b: концы исходного отрезка (порядок не важен).
        max_steps: сколько итераций показать.
        n_points: число точек графика функции.

    Returns:
        Объект ``Figure`` с двумя осями.

    Raises:
        ValueError: если на концах отрезка нет смены знака (метод неприменим).
    """
    if not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError(f"Число шагов должно быть натуральным числом, получено {max_steps!r}.")
    a, b = sorted((float(a), float(b)))
    rows = _trace(solve_bisection, (f, a, b), int(max_steps), (RuntimeError,))
    if not rows:                       # корень совпал с концом отрезка — итераций не было
        raise ValueError(
            "Метод бисекции не выполнил ни одной итерации: корень совпал с концом отрезка."
        )
    left, right = rows[0]["a"], rows[0]["b"]
    midpoints = np.array([row["x"] for row in rows])

    fig, (ax_f, ax_i) = plt.subplots(
        1, 2, figsize=(12, 5), sharex=True, layout="constrained",
        gridspec_kw={"width_ratios": [1.6, 1]},
    )
    x, y = _sample(f, left, right, n_points)
    ax_f.plot(x, y, color="steelblue", linewidth=2, label="$y = f(x)$")
    ax_f.axhline(0, color="black", linewidth=1)
    ax_f.plot(midpoints, np.zeros_like(midpoints), "o", color="darkorange",
              label="середины отрезков $c_k$")
    ax_f.plot([midpoints[-1]], [0], marker="*", markersize=16, color="crimson", linestyle="none",
              label=f"последнее приближение $c_{{{len(rows)}}}$")
    _decorate(ax_f, f"Метод бисекции: {len(rows)} {_plural(len(rows), 'шаг', 'шага', 'шагов')}",
              ylabel="$y$")

    for row in rows:
        color = plt.cm.viridis((row["k"] - 1) / max(len(rows) - 1, 1))
        ax_i.plot([row["a"], row["b"]], [row["k"], row["k"]], color=color, linewidth=7,
                  solid_capstyle="butt")
        ax_i.plot([row["x"]], [row["k"]], "o", color="darkorange", markersize=5)
    ax_i.axvline(midpoints[-1], color="crimson", linestyle=":", linewidth=1.5)
    ax_i.set_yticks([row["k"] for row in rows])
    ax_i.set_ylim(0, len(rows) + 0.8)
    ax_i.set_xlim(left, right)
    _decorate(ax_i, "Отрезки $[a_k;\\ b_k]$ по итерациям", ylabel="итерация $k$", grid_axis="x")
    return fig


def plot_newton_steps(f, df, x0, n_steps=3, x_range=None, n_points=500):
    """Показывает первые шаги метода Ньютона.

    Для каждого приближения ``x_k`` строится касательная к графику в точке
    ``(x_k, f(x_k))``; точка её пересечения с осью абсцисс — следующее
    приближение ``x_{k+1}``.

    Args:
        f: функция одного аргумента.
        df: её производная.
        x0: начальное приближение.
        n_steps: сколько шагов показать (если метод остановился раньше — меньше).
        x_range: границы по оси ``x`` в виде ``(left, right)``; по умолчанию
            охватывают все приближения с запасом.
        n_points: число точек графика функции.

    Returns:
        Объект ``Figure``.
    """
    if not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError(f"Число шагов должно быть натуральным числом, получено {n_steps!r}.")
    rows = _trace(solve_newton, (f, df, x0), int(n_steps), (ValueError, RuntimeError))
    xs = [float(row["x"]) for row in rows if np.isfinite(row["x"])]
    if x_range is None:
        span = max(max(xs) - min(xs), 1.0)
        x_range = (min(xs) - 0.1 * span, max(xs) + 0.1 * span)
    left, right = (float(v) for v in x_range)
    steps = len(xs) - 1

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    x, y = _sample(f, left, right, n_points)
    ax.plot(x, y, color="steelblue", linewidth=2, label="$y = f(x)$")
    ax.axhline(0, color="black", linewidth=1)
    for k, (x_k, x_next) in enumerate(zip(xs, xs[1:]), start=1):
        color = plt.cm.viridis((k - 1) / max(steps - 1, 1))
        y_k = f(x_k)
        ax.plot([x_k, x_next], [y_k, 0], color=color, linewidth=1.5,
                label=f"касательная в $x_{{{k - 1}}}$")
        ax.plot([x_next, x_next], [0, f(x_next)], color=color, linestyle="--", linewidth=1)
        ax.plot([x_k], [y_k], "o", color=color, markersize=6)
    ax.plot([xs[-1]], [f(xs[-1])], "o", color=plt.cm.viridis(1.0 if steps > 1 else 0.0),
            markersize=6)
    placed = []                         # (уровень, x) уже подписанных точек
    gap = 0.04 * (right - left)         # ближе этого расстояния подписи наезжают друг на друга
    for index, x_k in enumerate(xs):
        level = 0
        while any(other_level == level and abs(other_x - x_k) < gap
                  for other_level, other_x in placed):
            level += 1
        placed.append((level, x_k))
        ax.annotate(f"$x_{{{index}}}$", (x_k, 0), xytext=(0, -16 - 14 * level),
                    textcoords="offset points", ha="center", va="top")
    _decorate(ax, f"Метод Ньютона: {steps} {_plural(steps, 'шаг', 'шага', 'шагов')} "
                  f"из $x_0 = {xs[0]:g}$", ylabel="$y$")
    ax.set_xlim(left, right)
    # Масштаб по y — по значениям в видимых приближениях, а не по всему графику:
    # иначе на широком интервале касательные сжимаются к оси.
    ys_at = [f(x_k) for x_k in xs if left <= x_k <= right]
    if not ys_at:                        # все приближения ушли за границы рисунка
        ys_at = [float(np.nanmin(y)), float(np.nanmax(y))]
    low, high = min(ys_at + [0.0]), max(ys_at + [0.0])
    pad = 0.15 * max(high - low, 1.0)
    ax.set_ylim(low - pad, high + pad)
    return fig


def plot_convergence(histories, root, title="Сходимость методов решения уравнения"):
    """Строит погрешность ``|x_k - x*|`` по итерациям в полулогарифмической шкале.

    Прямая линия на таком графике означает сходимость с постоянной скоростью
    (у бисекции погрешность делится на 2 на каждом шаге), а резко падающая
    вниз кривая — быструю сходимость (у метода Ньютона она квадратичная).

    Args:
        histories: словарь «название метода → история приближений»; историю даёт
            параметр ``history`` функций :func:`src.algorithms.solve_bisection` и
            :func:`src.algorithms.solve_newton`.
        root: точное значение корня.
        title: заголовок.

    Returns:
        Объект ``Figure``.
    """
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for label, history in histories.items():
        k = np.array([row["k"] for row in history], dtype=float)
        error = np.array([abs(row["x"] - root) for row in history], dtype=float)
        error[error <= 0] = np.nan        # нуль нельзя показать на логарифмической шкале
        ax.semilogy(k, error, marker="o", markersize=5, linewidth=2, label=label)
    _decorate(ax, title, xlabel="номер итерации $k$", ylabel="погрешность $|x_k - x^*|$",
              grid_which="both")
    return fig


def _fill_to_axis(ax, xs, ys, **style):
    """Закрашивает фигуру между линией ``(xs, ys)`` и осью абсцисс."""
    ax.fill(np.r_[xs, xs[::-1]], np.r_[ys, np.zeros_like(ys)], linewidth=0, **style)


def _parabola(nodes, values, xs):
    """Значения параболы, проходящей через три точки ``(nodes, values)``, в точках ``xs``."""
    return np.polyval(np.polyfit(nodes, values, 2), xs)


def plot_integral_approximation(f, a, b, n, method="trapezoid", n_points=500):
    """Показывает, чем формула численного интегрирования заменяет график функции.

    Для метода трапеций — ломаную из хорд, для метода Симпсона — дуги парабол
    по трём соседним узлам. Закрашенная площадь равна значению формулы.

    Args:
        f: подынтегральная функция одного аргумента.
        a, b: пределы интегрирования.
        n: число отрезков (для метода Симпсона — чётное).
        method: ``"trapezoid"`` или ``"simpson"``.
        n_points: число точек графика функции.

    Returns:
        Объект ``Figure``.

    Raises:
        ValueError: при неизвестном методе или недопустимом ``n``.
    """
    _check_method(method)
    name, letter, formula, _ = _INTEGRALS[method]
    value = float(formula(f, a, b, n))       # попутно проверяет n (для Симпсона — чётность)
    left, right = sorted((float(a), float(b)))
    nodes = np.linspace(left, right, n + 1)
    values = np.array([f(t) for t in nodes], dtype=float)

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    if method == "trapezoid":
        area_style = {"color": "steelblue", "alpha": 0.3}
        _fill_to_axis(ax, nodes, values, **area_style)
        ax.plot(nodes, values, color="steelblue", linewidth=1.5, label="ломаная из хорд")
    else:
        area_style = {"color": "seagreen", "alpha": 0.3}
        for start in range(0, n, 2):
            xs = np.linspace(nodes[start], nodes[start + 2], 40)
            ys = _parabola(nodes[start:start + 3], values[start:start + 3], xs)
            _fill_to_axis(ax, xs, ys, **area_style)
            label = "дуги парабол" if start == 0 else None
            ax.plot(xs, ys, color="seagreen", linewidth=1.5, label=label)
    x, y = _sample(f, left, right, n_points)
    ax.plot(x, y, color="crimson", linewidth=2, label="$y = f(x)$")
    ax.plot(nodes, values, "o", color="black", markersize=4, label="узлы $x_i$")
    ax.axhline(0, color="black", linewidth=1)
    # name[0].upper(), а не capitalize(): иначе имя собственное превратится в «симпсона»
    _decorate(ax, f"{name[0].upper()}{name[1:]} при $n = {n}$: ${letter}_{{{n}}} = {value:.6f}$",
              ylabel="$y$")
    ax.set_xlim(left, right)
    return fig


def plot_integration_convergence(f, a, b, exact, n_values=(4, 8, 16, 32, 64, 128),
                                 title="Погрешность численного интегрирования"):
    """Сравнивает погрешность методов трапеций и Симпсона в зависимости от числа отрезков.

    График строится в двойном логарифмическом масштабе: наклон прямой
    соответствует порядку точности (−2 у трапеций, −4 у Симпсона).

    Args:
        f: подынтегральная функция одного аргумента.
        a, b: пределы интегрирования.
        exact: точное значение интеграла.
        n_values: числа отрезков (чётные).
        title: заголовок.

    Returns:
        Объект ``Figure``.

    Raises:
        ValueError: при недопустимом ``n_values``.
    """
    n_values = np.asarray(n_values)
    if n_values.ndim != 1 or n_values.size < 2 or np.any(n_values <= 0):
        raise ValueError("n_values должно содержать не менее двух положительных чисел.")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for method, (name, _, formula, order) in _INTEGRALS.items():
        errors = np.array([abs(float(formula(f, a, b, int(n))) - exact) for n in n_values])
        errors[errors <= 0] = np.nan
        color = "steelblue" if method == "trapezoid" else "seagreen"
        ax.loglog(n_values, errors, marker="o", color=color, linewidth=2, label=name)
        ax.loglog(n_values, errors[0] * (n_values / n_values[0]) ** (-order), linestyle="--",
                  color=color, alpha=0.7, label=f"наклон −{order}")
    ax.set_xticks(n_values)
    ax.set_xticklabels([f"{int(n)}" for n in n_values])
    _decorate(ax, title, xlabel="число отрезков $n$", ylabel="погрешность $|I - I_n|$",
              grid_which="both")
    return fig


def _show_in_widget(fig):
    """Показывает фигуру в поле вывода виджета и сразу закрывает её.

    Без закрытия Jupyter в конце ячейки напечатает фигуру ещё раз — уже под
    самим виджетом; кроме того, при долгой работе с ползунками накопились бы
    десятки открытых графиков.
    """
    display(fig)
    plt.close(fig)


def _live(controls, draw):
    """Собирает интерактивный виджет: панель управления и поле вывода под ней.

    ``draw`` вызывается при создании виджета и при изменении любого элемента
    управления; она печатает пояснение и показывает график через
    :func:`_show_in_widget`.
    """
    output = Output()

    def redraw(_change=None):
        output.clear_output(wait=True)
        with output:
            draw()

    for control in controls:
        control.observe(redraw, names="value")
    redraw()
    return VBox([HBox(controls), output])


def _bisection_message(f, a, b, steps):
    """Строка с итогом первых ``steps`` шагов бисекции: отрезок, приближение и гарантия точности."""
    rows = _trace(solve_bisection, (f, a, b), steps, (RuntimeError,))
    if not rows:
        return "Корень совпал с концом отрезка — итераций не потребовалось."
    last = rows[-1]
    return (
        f"Шаг {last['k']}: отрезок [{last['a']:.6f}; {last['b']:.6f}] длиной "
        f"{last['b'] - last['a']:.2e}; приближение x = {last['x']:.6f}, "
        f"гарантированная погрешность не больше {last['err_est']:.2e}."
    )


def interactive_bisection(f, a, b, n_max=10):
    """Интерактивная версия :func:`plot_bisection_steps`.

    Число шагов выбирается ползунком; рисунок и пояснение обновляются сразу.
    Видно главное свойство метода: какой бы ни была функция, каждая итерация
    вдвое укорачивает отрезок, а с ним и гарантированную погрешность.

    Args:
        f: функция одного аргумента.
        a, b: концы исходного отрезка (порядок не важен).
        n_max: наибольшее доступное число шагов.

    Returns:
        Виджет ``ipywidgets.VBox``; оставьте его последним выражением ячейки.

    Raises:
        ValueError: если на концах отрезка нет смены знака, корень совпал
            с концом отрезка или ``n_max`` не натуральное число.
    """
    if not isinstance(n_max, (int, np.integer)) or n_max < 1:
        raise ValueError(f"Число шагов должно быть натуральным числом, получено {n_max!r}.")
    steps_slider = IntSlider(value=2, min=1, max=n_max, description="Число шагов",
                             style=_WIDGET_STYLE, layout=_WIDGET_LAYOUT, continuous_update=False)

    def draw():
        steps = steps_slider.value
        _show_in_widget(plot_bisection_steps(f, a, b, max_steps=steps))
        print(_bisection_message(f, a, b, steps))

    return _live([steps_slider], draw)


def _integral_message(f, a, b, n, method, exact):
    """Строка с результатом формулы и, если известно точное значение интеграла, с погрешностью."""
    _, letter, formula, _ = _INTEGRALS[method]
    value = float(formula(f, a, b, n))
    message = f"{letter}_{n} = {value:.6f}"
    if exact is not None:
        message += f";  точное значение {exact:.6f};  погрешность {abs(value - exact):.2e}"
    return message


def interactive_integral(f, a, b, n_max=40, exact=None):
    """Интерактивная версия :func:`plot_integral_approximation`.

    Число отрезков и формула интегрирования выбираются ползунком и кнопками;
    график и пояснение обновляются сразу.

    Args:
        f: подынтегральная функция одного аргумента.
        a, b: пределы интегрирования.
        n_max: наибольшее доступное число отрезков.
        exact: точное значение интеграла (если известно — показывается погрешность).

    Returns:
        Виджет ``ipywidgets.VBox``; оставьте его последним выражением ячейки.
    """
    n_slider = IntSlider(value=4, min=2, max=n_max, step=2, description="Число отрезков $n$",
                         style=_WIDGET_STYLE, layout=_WIDGET_LAYOUT, continuous_update=False)
    method_toggle = ToggleButtons(
        options=[("Трапеции", "trapezoid"), ("Симпсон", "simpson")],
        description="Формула", style=_WIDGET_STYLE,
    )

    def draw():
        n, method = n_slider.value, method_toggle.value
        _show_in_widget(plot_integral_approximation(f, a, b, n, method))
        print(_integral_message(f, a, b, n, method, exact))

    return _live([n_slider, method_toggle], draw)


def _newton_outcome(f, df, x0):
    """Запускает метод Ньютона до сходимости и описывает итог одним предложением."""
    history = []
    try:
        root = solve_newton(f, df, x0, history=history)
    except ValueError:
        return "Производная обратилась в ноль или не определена — метод Ньютона остановлен."
    except RuntimeError as error:
        return f"Метод не сошёлся: {error}"
    steps = len(history) - 1
    return f"Сошёлся за {steps} {_plural(steps, 'шаг', 'шага', 'шагов')}: x ≈ {root:.8f}"


def interactive_newton(f, df, x_range=(-3.0, 3.0), step=0.1, n_steps=4, x0=None):
    """Интерактивная версия :func:`plot_newton_steps`.

    Начальное приближение и число шагов выбираются ползунками. Наглядно видно,
    что сходимость метода Ньютона зависит от стартовой точки: из разных точек
    метод приходит к разным корням, а иногда зацикливается или уходит в сторону.

    Args:
        f: функция одного аргумента.
        df: её производная.
        x_range: диапазон начального приближения в виде ``(left, right)``.
        step: шаг ползунка.
        n_steps: начальное значение числа шагов.
        x0: начальное значение приближения; по умолчанию — середина диапазона.

    Returns:
        Виджет ``ipywidgets.VBox``; оставьте его последним выражением ячейки.
    """
    left, right = (float(v) for v in x_range)
    step = float(step)
    if x0 is None:
        x0 = (left + right) / 2
    x0 = min(max(round(x0 / step) * step, left), right)
    x_slider = FloatSlider(value=x0, min=left, max=right, step=step,
                           description="Начальное приближение $x_0$", readout_format=".1f",
                           style=_WIDGET_STYLE, layout=_WIDGET_LAYOUT, continuous_update=False)
    steps_slider = IntSlider(value=n_steps, min=1, max=8, description="Число шагов",
                             style=_WIDGET_STYLE, layout=_WIDGET_LAYOUT, continuous_update=False)

    def draw():
        x0 = x_slider.value
        fig = plot_newton_steps(f, df, x0, n_steps=steps_slider.value, x_range=(left, right))
        _show_in_widget(fig)
        print(_newton_outcome(f, df, x0))

    return _live([x_slider, steps_slider], draw)
