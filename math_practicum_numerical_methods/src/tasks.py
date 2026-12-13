"""Генератор учебных заданий и проверка ответов.

Модуль создаёт индивидуальные варианты задач по численным методам и проверяет
ответы студентов:

* :func:`generate_task` и :func:`generate_variants` составляют задания по
  числу-семени (seed): одно и то же семя всегда даёт тот же вариант;
* :func:`check_answer` сравнивает ответ с эталоном: числа — с допуском,
  формулы — символьно через SymPy, номер варианта — как строку;
* :func:`feedback` формулирует понятный комментарий к проверке.

Словарь задания содержит ключи:

    ``type``      — тип задания, одно из :data:`TASK_TYPES`;
    ``condition`` — условие (Markdown с формулами LaTeX);
    ``answer``    — эталонный ответ: число, выражение SymPy или строка;
    ``tol``       — допуск для числового ответа (для остальных ответов равен 0);
    ``hint``      — подсказка;
    ``solution``  — краткое эталонное решение;
    ``params``    — параметры, из которых составлено задание (для тестов и отладки).

Допуск в числовых заданиях учитывает точность самого метода и округление при
записи ответа.
"""

from __future__ import annotations

import math
import numbers
import re

import numpy as np
import sympy as sp
from scipy import optimize
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from src.algorithms import (
    bisection_iterations,
    integrate_simpson,
    integrate_trapezoid,
    solve_newton,
)

__all__ = ["TASK_TYPES", "check_answer", "feedback", "generate_task", "generate_variants"]

X = sp.Symbol("x")

_MAX_ATTEMPTS = 500        # сколько случайных наборов параметров проверяем, прежде чем отказаться
_INTEGRAL_TOL = 0.001      # допуск в задачах на вычисление интеграла: три знака после запятой
_N_SPLITS = (4, 8, 10)     # числа отрезков в задачах на интеграл: узлы — короткие десятичные дроби

# Точности в задачах: значение и его запись для условия.
_EPS_BISECTION = (0.1, 0.05, 0.01, 0.005, 0.001)
_EPS_NEWTON = ((1e-3, "10^{-3}"), (1e-4, "10^{-4}"), (1e-6, "10^{-6}"), (1e-8, "10^{-8}"))

_HINT_BISECTION = (
    r"Отрезок делится пополам, и остаётся та половина, на концах которой функция меняет знак. "
    r"Метод останавливается, когда $\dfrac{b - a}{2} \leqslant \varepsilon$. Число итераций "
    r"можно оценить заранее: $n \geqslant \log_2 \dfrac{b - a}{\varepsilon}$."
)
_HINT_NEWTON = (
    r"$x_{k+1} = x_k - \dfrac{f(x_k)}{f'(x_k)}$: найдите производную многочлена и повторяйте "
    r"шаги, пока длина шага $|x_{k+1} - x_k|$ не станет меньше $\varepsilon$."
)
_HINT_ITERATIONS = (
    r"После $n$ итераций погрешность не превосходит $\dfrac{b - a}{2^{n}}$. "
    r"Найдите наименьшее $n$, при котором эта величина не превышает $\varepsilon$."
)

# Формулы численного интегрирования: название для условия, обозначение, функция из src.algorithms
# и степени многочленов. Для формулы трапеций хватает второй и третьей степени, а для формулы
# Симпсона нужна четвёртая: на кубических многочленах формула точна, и точное значение интеграла
# нельзя было бы отличить от расчёта по формуле.
_INTEGRAL_METHODS = {
    "trapezoid": {
        "name": "трапеций",
        "letter": "T",
        "formula": integrate_trapezoid,
        "degrees": (2, 3),
        "hint": (
            r"$T_n = \dfrac{h}{2}\left(y_0 + y_n + 2\,(y_1 + \dots + y_{n-1})\right)$, "
            r"где $h = \dfrac{b - a}{n}$, $y_i = f(x_i)$."
        ),
    },
    "simpson": {
        "name": "Симпсона",
        "letter": "S",
        "formula": integrate_simpson,
        "degrees": (4,),
        "hint": (
            r"$S_n = \dfrac{h}{3}\left(y_0 + y_n + 4\,(y_1 + y_3 + \dots + y_{n-1}) "
            r"+ 2\,(y_2 + y_4 + \dots + y_{n-2})\right)$, "
            r"где $h = \dfrac{b - a}{n}$, $y_i = f(x_i)$."
        ),
    },
}

# Вопросы с выбором варианта. В списке options верный ответ всегда идёт первым;
# порядок вариантов перемешивается при генерации.
_THEORY_QUESTIONS = [
    {
        "question": (
            "Какое условие достаточно для того, чтобы метод бисекции был применим "
            "на отрезке $[a; b]$?"
        ),
        "options": [
            "функция непрерывна на $[a; b]$ и принимает на его концах значения разных знаков",
            "функция дифференцируема на $[a; b]$, причём $f'(a) \\cdot f'(b) < 0$",
            "функция монотонна на $[a; b]$",
            "функция имеет на $[a; b]$ единственный корень",
        ],
        "hint": (
            "Метод бисекции опирается на теорему о промежуточном значении "
            "непрерывной функции."
        ),
        "solution": (
            "Непрерывность и смена знака гарантируют корень внутри отрезка, а при делении пополам "
            "подотрезок с корнем всегда находится по смене знака. Дифференцируемость, "
            "монотонность и единственность корня для этого не нужны: например, "
            "$f(x) = x^2$ на $[-1;\\ 1]$ имеет "
            "единственный корень, но знака не меняет."
        ),
    },
    {
        "question": (
            "От чего зависит число итераций метода бисекции, нужное для достижения "
            "точности $\\varepsilon$?"
        ),
        "options": [
            "только от длины отрезка $b - a$ и от точности $\\varepsilon$",
            "от длины отрезка, от точности $\\varepsilon$ и от значений производной в корне",
            "от выбора начального приближения $x_0$",
            "от значений функции в серединах отрезков",
        ],
        "hint": "Посмотрите, что происходит с длиной отрезка после каждой итерации.",
        "solution": (
            "После $n$ итераций погрешность не превышает $\\dfrac{b - a}{2^{n}}$, поэтому "
            "$n \\geqslant \\log_2 \\dfrac{b - a}{\\varepsilon}$. Значения функции влияют лишь "
            "на то, какую половину отрезка оставить."
        ),
    },
    {
        "question": "Как ведёт себя погрешность метода Ньютона вблизи простого корня?",
        "options": [
            "на каждом шаге примерно возводится в квадрат",
            "на каждом шаге уменьшается вдвое",
            "на каждом шаге уменьшается в 10 раз",
            "от шага к шагу не меняется",
        ],
        "hint": "Вспомните скорость сходимости метода Ньютона.",
        "solution": (
            "Метод Ньютона сходится с квадратичной скоростью: "
            "$|e_{k+1}| \\approx C |e_k|^{2}$, где "
            "$C = \\dfrac{|f''(x^*)|}{2\\,|f'(x^*)|}$. Число верных цифр примерно удваивается "
            "на каждой итерации."
        ),
    },
    {
        "question": "В каком случае метод Ньютона не может выполнить очередной шаг?",
        "options": [
            "когда производная в текущей точке равна нулю",
            "когда функция в текущей точке отрицательна",
            "когда начальное приближение совпадает с концом отрезка",
            "когда функция является многочленом второй степени",
        ],
        "hint": "Посмотрите на формулу $x_{k+1} = x_k - f(x_k) / f'(x_k)$.",
        "solution": (
            "В формуле шага есть деление на $f'(x_k)$: если производная равна нулю, шаг "
            "невыполним. Остальные перечисленные условия работе метода не мешают."
        ),
    },
    {
        "question": "Как зависит погрешность формулы трапеций от шага $h$?",
        "options": [
            "пропорциональна $h^2$",
            "пропорциональна $h$",
            "пропорциональна $h^3$",
            "пропорциональна $h^4$",
        ],
        "hint": "Формула трапеций точна для линейных функций, а для квадратичных — уже нет.",
        "solution": (
            "$R = -\\dfrac{(b - a)\\, h^{2}}{12}\\, f''(\\xi)$: "
            "погрешность пропорциональна $h^2$."
        ),
    },
    {
        "question": "Как зависит погрешность формулы Симпсона от шага $h$?",
        "options": [
            "пропорциональна $h^4$",
            "пропорциональна $h^2$",
            "пропорциональна $h^3$",
            "пропорциональна $h^5$",
        ],
        "hint": "Формула Симпсона точна для многочленов степени не выше 3.",
        "solution": (
            "$R = -\\dfrac{(b - a)\\, h^{4}}{180}\\, f^{(4)}(\\xi)$: "
            "погрешность пропорциональна $h^4$."
        ),
    },
    {
        "question": (
            "Шаг сетки уменьшили в 2 раза. Во сколько раз примерно уменьшится "
            "погрешность метода трапеций?"
        ),
        "options": ["в 4 раза", "в 2 раза", "в 8 раз", "в 16 раз"],
        "hint": "Вспомните, какой степени шага пропорциональна погрешность метода трапеций.",
        "solution": (
            "Погрешность пропорциональна $h^2$, а $\\left(\\dfrac{h}{2}\\right)^{2} "
            "= \\dfrac{h^2}{4}$."
        ),
    },
    {
        "question": (
            "Для каких функций метод Симпсона даёт точное значение интеграла "
            "при любом чётном числе отрезков?"
        ),
        "options": [
            "для многочленов степени не выше 3",
            "только для линейных функций",
            "для многочленов степени не выше 4",
            "только для постоянных функций",
        ],
        "hint": "Посмотрите, какая производная входит в формулу погрешности метода Симпсона.",
        "solution": (
            "В погрешности стоит множитель $f^{(4)}(\\xi)$, а он равен нулю для многочленов "
            "степени не выше 3."
        ),
    },
    {
        "question": (
            "Функция непрерывна на $[a; b]$, причём $f(a) \\cdot f(b) > 0$. "
            "Что отсюда следует?"
        ),
        "options": [
            "корней на отрезке может не быть, а может быть два или больше",
            "на отрезке нет корней",
            "на отрезке ровно один корень",
            "метод бисекции неприменим, а метод Ньютона сойдётся всегда",
        ],
        "hint": "Смена знака на концах — достаточное условие корня, но не необходимое.",
        "solution": (
            "Отсутствие смены знака ничего не гарантирует: $f(x) = x^2 - 1$ на $[-2;\\ 2]$ имеет "
            "два корня, а $f(x) = x^2 + 1$ — ни одного."
        ),
    },
    {
        "question": (
            "Функция непрерывна и меняет знак на концах отрезка. "
            "Какой из методов сходится всегда?"
        ),
        "options": ["метод бисекции", "метод Ньютона", "оба метода", "ни один из них"],
        "hint": "Какой из методов на каждом шаге сохраняет отрезок, содержащий корень?",
        "solution": (
            "В методе бисекции отрезок с корнем лишь сужается, поэтому метод сходится при любых "
            "допустимых данных. Сходимость метода Ньютона зависит от начального приближения."
        ),
    },
    {
        "question": (
            "Интеграл вычисляют методами трапеций и Симпсона при одном и том же "
            "числе отрезков $n$. Что верно?"
        ),
        "options": [
            "метод Симпсона, как правило, точнее",
            "метод трапеций, как правило, точнее",
            "результаты совпадают",
            "точность зависит только от $n$, а от метода не зависит",
        ],
        "hint": "Сравните порядок погрешности двух методов.",
        "solution": (
            "Погрешность метода трапеций — $O(h^2)$, метода Симпсона — $O(h^4)$: при том же шаге "
            "метод Симпсона обычно значительно точнее."
        ),
    },
    {
        "question": (
            "Метод бисекции достиг точности $\\varepsilon$ за $n$ итераций. "
            "Сколько итераций нужно для точности $\\varepsilon / 4$?"
        ),
        "options": ["$n + 2$", "$2n$", "$4n$", "$n + 4$"],
        "hint": "Каждая итерация вдвое уменьшает гарантированную погрешность.",
        "solution": (
            "После $n$ итераций погрешность не превышает $\\dfrac{b - a}{2^{n}}$; чтобы уменьшить "
            "её ещё в 4 раза, нужны ещё две итерации."
        ),
    },
]


def _random_polynomial(rng, degree):
    """Многочлен степени от 2 до 4 со старшим коэффициентом 1 и целыми коэффициентами."""
    spans = {
        2: ((-6, 6), (-8, 8)),
        3: ((-3, 3), (-5, 5), (-5, 5)),
        4: ((-3, 3), (-4, 4), (-5, 5), (-5, 5)),
    }
    coefficients = [1] + [int(rng.integers(low, high + 1)) for low, high in spans[degree]]
    return sp.Poly(coefficients, X).as_expr()


def _bracket_root(polynomial, rng):
    """Подбирает для многочлена корень и отрезок ``[a, b]`` с целыми концами.

    Внутри отрезка должен лежать ровно один корень, причём не целый: тогда
    метод бисекции не может «случайно» попасть в корень, число итераций
    определяется формулой, а задача остаётся численной, а не устной.

    Returns:
        Кортеж ``(root, a, b)`` либо ``None``, если подходящей комбинации нет.
    """
    coefficients = [float(c) for c in sp.Poly(polynomial, X).all_coeffs()]
    roots = sorted(float(r.real) for r in np.roots(coefficients) if abs(r.imag) < 1e-8)
    suitable = [
        root
        for i, root in enumerate(roots)
        if abs(root - round(root)) > 0.01                          # не целый
        and all(abs(root - other) > 0.5 for j, other in enumerate(roots) if j != i)
    ]
    if not suitable:
        return None
    root = suitable[int(rng.integers(len(suitable)))]
    a = math.floor(root) - int(rng.integers(0, 3))
    b = math.ceil(root) + int(rng.integers(0, 3))
    others = [other for other in roots if abs(other - root) > 0.1]
    if not a + 0.1 < root < b - 0.1 or any(a - 0.2 <= other <= b + 0.2 for other in others):
        return None
    return root, a, b


def _newton_result(f, df, x0, eps):
    """Применяет метод Ньютона из src.algorithms.

    Возвращает корень или ``None``, если метод не сошёлся.
    """
    try:
        return solve_newton(f, df, x0, tol=eps)
    except (ValueError, RuntimeError):
        return None


def _answer_decimals(eps):
    """Сколько знаков после запятой оставить в ответе: на один больше, чем в точности ``eps``.

    При таком округлении ответ, найденный с точностью ``eps``, укладывается в допуск ``2 * eps``.
    """
    decimals = 1
    while decimals < 15 and round(eps, decimals) != eps:
        decimals += 1
    return decimals + 1


def _make_task(task_type, condition, answer, hint, solution, tol=0.0, **params):
    """Собирает словарь задания в едином формате."""
    return {
        "type": task_type,
        "condition": condition,
        "answer": answer,
        "tol": tol,
        "hint": hint,
        "solution": solution,
        "params": params,
    }


def _generate_root_bisection(rng):
    """Задача: найти корень методом бисекции с заданной точностью."""
    for _ in range(_MAX_ATTEMPTS):
        polynomial = _random_polynomial(rng, degree=int(rng.integers(2, 4)))
        bracket = _bracket_root(polynomial, rng)
        if bracket is None:
            continue
        _, a, b = bracket
        f = sp.lambdify(X, polynomial, "numpy")
        reference = float(optimize.brentq(f, a, b, xtol=1e-14))
        eps = _EPS_BISECTION[int(rng.integers(len(_EPS_BISECTION)))]
        decimals = _answer_decimals(eps)
        condition = (
            f"Найдите корень уравнения ${sp.latex(polynomial)} = 0$ на отрезке $[{a};\\ {b}]$ "
            f"методом бисекции с точностью $\\varepsilon = {eps:g}$ (метод останавливается, когда "
            "половина длины текущего отрезка не превышает $\\varepsilon$). В ответ запишите "
            f"найденное приближение корня не меньше чем с {decimals} знаками после запятой."
        )
        solution = f"Метод бисекции даёт $x \\approx {reference:.{decimals}f}$."
        return _make_task(
            "root_bisection", condition, reference, _HINT_BISECTION, solution, tol=2 * eps,
            polynomial=polynomial, a=a, b=b, eps=eps, decimals=decimals,
        )
    raise RuntimeError("Не удалось подобрать уравнение для задачи на метод бисекции.")


def _generate_root_newton(rng):
    """Задача: найти корень методом Ньютона из заданной стартовой точки."""
    for _ in range(_MAX_ATTEMPTS):
        polynomial = _random_polynomial(rng, degree=int(rng.integers(2, 4)))
        bracket = _bracket_root(polynomial, rng)
        if bracket is None:
            continue
        _, a, b = bracket
        f = sp.lambdify(X, polynomial, "numpy")
        df = sp.lambdify(X, sp.diff(polynomial, X), "numpy")
        reference = float(optimize.brentq(f, a, b, xtol=1e-14))
        eps, eps_latex = _EPS_NEWTON[int(rng.integers(len(_EPS_NEWTON)))]
        for x0 in (a, b):           # стартуем из конца отрезка, из которого метод сходится
            found = _newton_result(f, df, x0, eps)
            if found is not None and abs(found - reference) <= eps:
                break
        else:
            continue
        decimals = _answer_decimals(eps)
        condition = (
            f"Найдите корень уравнения ${sp.latex(polynomial)} = 0$ на отрезке $[{a};\\ {b}]$ "
            f"методом Ньютона, взяв $x_0 = {x0}$ и критерий останова "
            f"$|x_{{k+1}} - x_k| < \\varepsilon$, где $\\varepsilon = {eps_latex}$. "
            "В ответ запишите найденное приближение корня не меньше чем "
            f"с {decimals} знаками после запятой."
        )
        solution = f"Метод Ньютона даёт $x \\approx {reference:.{decimals}f}$."
        return _make_task(
            "root_newton", condition, reference, _HINT_NEWTON, solution, tol=2 * eps,
            polynomial=polynomial, a=a, b=b, x0=x0, eps=eps, decimals=decimals,
        )
    raise RuntimeError("Не удалось подобрать уравнение для задачи на метод Ньютона.")


def _generate_bisection_iterations(rng):
    """Задача: оценить число итераций метода бисекции по формуле."""
    for _ in range(_MAX_ATTEMPTS):
        polynomial = _random_polynomial(rng, degree=int(rng.integers(2, 4)))
        bracket = _bracket_root(polynomial, rng)
        if bracket is None:
            continue
        _, a, b = bracket
        eps = _EPS_BISECTION[int(rng.integers(len(_EPS_BISECTION)))]
        count = bisection_iterations(a, b, eps)
        ratio = int(round((b - a) / eps))      # во сколько раз нужно уменьшить погрешность
        condition = (
            f"Скольких итераций достаточно методу бисекции, чтобы найти корень уравнения "
            f"${sp.latex(polynomial)} = 0$ на отрезке $[{a};\\ {b}]$ с точностью "
            f"$\\varepsilon = {eps:g}$? В ответ запишите целое число."
        )
        solution = (
            f"$n = \\lceil \\log_2 \\dfrac{{b - a}}{{\\varepsilon}} \\rceil "
            f"= \\lceil \\log_2 {ratio} \\rceil = {count}$, так как $b - a = {b - a}$."
        )
        return _make_task(
            "bisection_iterations", condition, count, _HINT_ITERATIONS, solution,
            polynomial=polynomial, a=a, b=b, eps=eps,
        )
    raise RuntimeError("Не удалось подобрать уравнение для задачи на число итераций.")


def _generate_integral(rng, method):
    """Задача: вычислить интеграл по формуле трапеций или Симпсона с заданным числом отрезков.

    Вариант отбрасывается, если значение формулы почти совпадает с точным интегралом:
    тогда вычисление первообразной проходило бы проверку вместо расчёта по формуле.
    """
    spec = _INTEGRAL_METHODS[method]
    for _ in range(_MAX_ATTEMPTS):
        polynomial = _random_polynomial(rng, degree=int(rng.choice(spec["degrees"])))
        a = int(rng.integers(-3, 3))
        b = a + int(rng.integers(1, 4))
        n = int(rng.choice(_N_SPLITS))
        f = sp.lambdify(X, polynomial, "numpy")
        value = float(spec["formula"](f, a, b, n))
        exact = float(sp.integrate(polynomial, (X, a, b)))
        if abs(value - exact) <= 2 * _INTEGRAL_TOL:
            continue
        condition = (
            f"Вычислите интеграл $\\int_{{{a}}}^{{{b}}} \\left({sp.latex(polynomial)}\\right) dx$ "
            f"по формуле {spec['name']} при $n = {n}$. Значения функции в узлах округляйте "
            "до четырёх знаков после запятой, ответ запишите с тремя знаками после запятой."
        )
        solution = (
            f"${spec['letter']}_{{{n}}} = {value:.3f}$. Точное значение интеграла равно "
            f"${exact:.3f}$, погрешность формулы — ${abs(value - exact):.3f}$."
        )
        return _make_task(
            f"integral_{method}", condition, value, spec["hint"], solution, tol=_INTEGRAL_TOL,
            polynomial=polynomial, a=a, b=b, n=n,
        )
    raise RuntimeError(
        f"Не удалось составить задачу на вычисление интеграла по формуле {spec['name']}."
    )


def _generate_integral_trapezoid(rng):
    """Задача: вычислить интеграл методом трапеций."""
    return _generate_integral(rng, "trapezoid")


def _generate_integral_simpson(rng):
    """Задача: вычислить интеграл методом Симпсона."""
    return _generate_integral(rng, "simpson")


def _generate_newton_formula(rng):
    """Задача: записать итерационную функцию метода Ньютона (символьный ответ)."""
    polynomial = _random_polynomial(rng, degree=int(rng.integers(2, 4)))
    g = X - polynomial / sp.diff(polynomial, X)
    condition = (
        f"Уравнение ${sp.latex(polynomial)} = 0$ решается методом Ньютона. Запишите его "
        "итерационную формулу в виде $x_{k+1} = g(x_k)$ и введите функцию $g(x)$."
    )
    hint = (
        r"$g(x) = x - \dfrac{f(x)}{f'(x)}$: подставьте многочлен и его производную. В ответе "
        "используйте переменную `x`; допустимы записи `2*x**3` и `2x^3`."
    )
    solution = f"$g(x) = {sp.latex(g)}$"
    return _make_task("newton_formula", condition, g, hint, solution, polynomial=polynomial)


def _generate_theory(rng):
    """Задача: вопрос с выбором варианта; порядок вариантов перемешивается."""
    item = _THEORY_QUESTIONS[int(rng.integers(len(_THEORY_QUESTIONS)))]
    order = rng.permutation(len(item["options"]))
    options = [item["options"][i] for i in order]
    correct = int(np.flatnonzero(order == 0)[0]) + 1
    listing = "  \n".join(f"{number}) {text}" for number, text in enumerate(options, start=1))
    condition = (
        f"{item['question']}\n\n{listing}\n\n"
        f"В ответ запишите номер варианта (1–{len(options)})."
    )
    return _make_task(
        "theory", condition, str(correct), item["hint"], item["solution"], options=options
    )


# Тип задания (значение ключа "type") — функция, составляющая задание по генератору rng.
_GENERATORS = {
    "root_bisection": _generate_root_bisection,
    "root_newton": _generate_root_newton,
    "bisection_iterations": _generate_bisection_iterations,
    "integral_trapezoid": _generate_integral_trapezoid,
    "integral_simpson": _generate_integral_simpson,
    "newton_formula": _generate_newton_formula,
    "theory": _generate_theory,
}

#: Типы заданий, которые умеет составлять :func:`generate_task`.
TASK_TYPES = tuple(_GENERATORS)


def _check_task_type(task_type):
    if task_type not in _GENERATORS:
        raise ValueError(
            f"Неизвестный тип задания {task_type!r}. Допустимые типы: {', '.join(TASK_TYPES)}."
        )


def generate_task(seed: int, task_type: str = "root_bisection") -> dict:
    """Составляет одно задание по семени.

    Args:
        seed: целое неотрицательное число — номер варианта, номер студента в списке и т. п.
        task_type: тип задания из :data:`TASK_TYPES`.

    Returns:
        Словарь задания; формат описан в документации модуля.
    """
    _check_task_type(task_type)
    # У каждого типа заданий — свой поток случайных чисел: при одном и том же семени
    # разные типы задач получают разные уравнения.
    rng = np.random.default_rng([seed, TASK_TYPES.index(task_type)])
    return _GENERATORS[task_type](rng)


def generate_variants(n: int, seed: int, task_type: str = "root_bisection") -> list[dict]:
    """Составляет ``n`` различных вариантов заданий одного типа.

    Семя ``seed`` задаёт всю серию целиком: повторный вызов с теми же аргументами
    возвращает те же варианты в том же порядке.

    Args:
        n: число вариантов.
        seed: целое неотрицательное число.
        task_type: тип задания из :data:`TASK_TYPES`.

    Returns:
        Список словарей заданий; в каждом дополнительно есть ключ ``seed`` —
        семя, по которому этот вариант можно получить вызовом :func:`generate_task`.

    Raises:
        ValueError: если тип задания неизвестен, ``n`` не является натуральным
            числом или ``n`` различных вариантов составить не удалось.
    """
    _check_task_type(task_type)
    if not isinstance(n, numbers.Integral) or n < 1:
        raise ValueError(f"Число вариантов n должно быть натуральным числом, получено n = {n!r}.")
    rng = np.random.default_rng(seed)
    variants, seen = [], set()
    for _ in range(50 * n):
        task_seed = int(rng.integers(0, 2**31 - 1))
        task = generate_task(task_seed, task_type)
        if task["condition"] in seen:
            continue
        seen.add(task["condition"])
        variants.append({**task, "seed": task_seed})
        if len(variants) == n:
            return variants
    raise ValueError(f"Не удалось составить {n} различных вариантов типа {task_type!r}.")


def _to_float(value):
    """Возвращает ответ как число либо ``None``, если ответ числом не является.

    Кроме ``int`` и ``float`` понимает строки (``"1.3247"``, ``"1,3247"``, ``"−1.3247"``)
    и числа SymPy.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, sp.Basic):
        if value.free_symbols:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, str):
        try:
            # запятая как разделитель дробной части и типографский минус (−), например
            # скопированный из формулы в ноутбуке
            return float(value.strip().replace(",", ".").replace("\u2212", "-"))
        except ValueError:
            return None
    return None


# Что разрешаем в записи формулы: x^3 как степень, 2x как 2*x.
_INPUT_TRANSFORMATIONS = standard_transformations + (
    convert_xor,
    implicit_multiplication_application,
)


def _parse_expression(user_answer):
    """Переводит строку в выражение SymPy; при любой ошибке возвращает ``None``.

    Допускаются записи студентов: ``x^3`` вместо ``x**3``, опущенный знак
    умножения (``2x``), латинская ``x``, набранная как русская «х», типографский
    минус «−» вместо дефиса.
    """
    try:
        text = str(user_answer).replace("х", "x").replace("\u2212", "-")
        expression = parse_expr(text, transformations=_INPUT_TRANSFORMATIONS)
    except Exception:      # ответ студента может быть каким угодно — проверка не должна падать
        return None
    # несколько выражений через запятую («x, y») разбираются в кортеж — это не формула
    return expression if isinstance(expression, sp.Basic) else None


def _symbolically_equal(candidate, reference):
    """Символьное равенство двух выражений: ``simplify(a - b) == 0``."""
    difference = sp.simplify(candidate - reference)
    if difference == 0:
        return True
    # запасной путь для выражений, которые simplify не смог упростить
    return difference.equals(0) is True


def _choice_key(value):
    """Нормализует номер варианта: убирает пробелы и знаки препинания."""
    return re.sub(r"[\s.)]", "", str(value))


def _looks_like_comma_decimal(value):
    """Узнаёт запись ``3,7785`` без кавычек: в Python это кортеж из целых чисел."""
    return (
        isinstance(value, (tuple, list))
        and 2 <= len(value) <= 4
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    )


def check_answer(user_answer, correct_answer, tol: float = 1e-6) -> bool:
    """Сравнивает ответ студента с эталоном.

    Способ сравнения выбирается по типу эталонного ответа:

    * строка — выбор варианта: ответы сравниваются как нормализованные строки;
    * выражение SymPy с переменными — формула: ответ студента разбирается
      и сравнивается символьно (``sympy.simplify(a - b) == 0``);
    * число — сравнение модуля разности с допуском ``tol``.

    Args:
        user_answer: ответ студента: число, строка или выражение SymPy.
        correct_answer: эталонный ответ.
        tol: допустимое отклонение для числового ответа.

    Returns:
        ``True``, если ответ засчитывается как верный. Ответ, который не удалось
        интерпретировать, считается неверным — исключений не возникает.

    Raises:
        TypeError: если эталонный ответ имеет неподдерживаемый тип.
    """
    if isinstance(correct_answer, str):
        return _choice_key(user_answer) == _choice_key(correct_answer)
    if isinstance(correct_answer, sp.Basic) and correct_answer.free_symbols:
        if isinstance(user_answer, sp.Basic):
            candidate = user_answer
        else:
            candidate = _parse_expression(user_answer)
        return candidate is not None and _symbolically_equal(candidate, correct_answer)
    reference = _to_float(correct_answer)
    if reference is None:
        raise TypeError(
            "Эталонный ответ должен быть числом, строкой или выражением SymPy, "
            f"получено {correct_answer!r}."
        )
    value = _to_float(user_answer)
    return value is not None and abs(value - reference) <= tol


def feedback(user_answer, task: dict) -> str:
    """Формулирует комментарий к ответу студента на задание.

    Args:
        user_answer: ответ студента.
        task: словарь задания, полученный от :func:`generate_task`.

    Returns:
        Строка с вердиктом: «Верно» или описание вероятной ошибки.
    """
    answer, tol = task["answer"], task["tol"]
    if check_answer(user_answer, answer, tol):
        return "Верно!"
    if isinstance(answer, str):
        count = len(task["params"]["options"])
        return f"Неверно. В ответе должен быть номер варианта — целое число от 1 до {count}."
    if isinstance(answer, sp.Basic) and answer.free_symbols:
        candidate = _parse_expression(user_answer)
        if candidate is None:
            return (
                "Неверно: не удалось разобрать выражение. Используйте переменную x, степень "
                "записывайте как x**3 или x^3, умножение — как 2*x или 2x."
            )
        if candidate.free_symbols != {X}:
            return "Неверно: функция g(x) должна быть записана только через переменную x."
        return "Неверно: функция не совпадает с формулой метода Ньютона. Проверьте производную."
    if _looks_like_comma_decimal(user_answer):
        return (
            "Неверно: без кавычек запятая превращает число в кортеж. Запишите ответ "
            'строкой в кавычках — "3,7785" — или с точкой: 3.7785.'
        )
    if _to_float(user_answer) is None:
        return "Неверно: ответ должен быть числом, например 1.3247."
    if tol > 0 and abs(_to_float(user_answer) - float(answer)) <= 10 * tol:
        return (
            f"Ответ близок к верному, но выходит за допуск {tol:.3g}. "
            "Проверьте точность метода и округление."
        )
    return "Неверно. Пересчитайте ещё раз или воспользуйтесь подсказкой."
