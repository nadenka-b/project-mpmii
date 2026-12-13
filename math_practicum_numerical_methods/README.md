# Численные методы в Jupyter: от теории к эксперименту

Учебный модуль по численным методам, реализованный на Python.
Командный проект по дисциплине «Методика преподавания математики и информатики».

## О модуле

**Тема:** решение нелинейных уравнений (метод бисекции, метод Ньютона)
и численное интегрирование (метод трапеций, метод Симпсона) — от теории
к эксперименту: исследование сходимости методов, автоматическая генерация
вариантов заданий, сравнение собственных реализаций с SciPy.

**Целевая аудитория:** студенты бакалавриата, изучающие численные методы
(1–2 курс, направления «Прикладная математика и информатика»,
«Информатика и вычислительная техника»); модуль также подходит для курсов ДПО.

**Состав:** учебный ноутбук `practicum.ipynb` — краткая теория, четыре примера
с графиками и интерактивными виджетами, семь заданий с автоматической проверкой
по номеру варианта и мини-исследование; методы, генератор заданий
и визуализации в `src/`; теория и методические пояснения в `docs/`.

## Структура проекта

```
math_practicum_numerical_methods/
├── practicum.ipynb      # учебный ноутбук — главный файл модуля
├── README.md            # этот файл
├── requirements.txt     # зависимости
├── pytest.ini           # настройки pytest
├── conftest.py          # общие настройки тестов (графики строятся без окон)
├── docs/
│   ├── theory.md        # краткая теория по методам модуля
│   └── teacher_guide.md # методические пояснения для преподавателя
├── src/
│   ├── __init__.py
│   ├── algorithms.py    # методы бисекции, Ньютона, трапеций и Симпсона
│   ├── tasks.py         # генератор заданий и проверка ответов
│   └── plots.py         # статические графики и интерактивные виджеты
└── tests/
    ├── test_basic.py    # тесты методов, генератора и проверки ответов
    ├── test_plots.py    # тесты визуализаций
    └── test_notebook.py # проверки учебного ноутбука
```

## Установка

Нужен Python 3.10 или новее (проверено на Python 3.12 и 3.13). В папке
`math_practicum_numerical_methods` выполните:

```
pip install -r requirements.txt
```

## Запуск ноутбука

Из той же папки запустите Jupyter:

```
jupyter notebook practicum.ipynb
```

Выберите меню Kernel → Restart Kernel and Run All Cells… и подтвердите
перезапуск ядра: все ячейки выполнятся сверху вниз за несколько секунд.
Интерактивные графики рассчитаны на Jupyter Notebook 7 или JupyterLab 4.

## Запуск тестов

Из папки `math_practicum_numerical_methods`:

```
pytest tests/
```

Тесты проверяют методы, генератор заданий, графики и сам ноутбук: сохранённый
файл должен содержать выводы всех ячеек, а при запуске в только что
запущенном ядре ноутбук должен выполняться сверху вниз без ошибок.

## Документация

* [`docs/theory.md`](docs/theory.md) — краткая теория: постановка задач,
  формулы методов, оценки погрешности.
* [`docs/teacher_guide.md`](docs/teacher_guide.md) — методические пояснения
  для преподавателя: цель и планируемые результаты, план занятия на 90 минут,
  типичные ошибки студентов, критерии оценивания, варианты использования модуля,
  настройка генератора заданий.

## Автоматическая генерация заданий

Каждое задание составляется по числу-семени (seed): одно и то же семя всегда
даёт один и тот же вариант, поэтому seed можно брать равным номеру студента
в списке группы.

```python
from src.tasks import TASK_TYPES, feedback, generate_task

task = generate_task(seed=17, task_type="root_bisection")
print(task["condition"])         # условие
print(task["hint"])              # подсказка
print(feedback(1.3247, task))    # комментарий к ответу студента
```

Типы заданий (`TASK_TYPES`): `root_bisection`, `root_newton`,
`bisection_iterations`, `integral_trapezoid`, `integral_simpson`,
`newton_formula`, `theory`.

`generate_variants(n, seed, task_type)` возвращает `n` различных вариантов.
Функция `check_answer` сравнивает числа с допуском, формулы — символьно
через SymPy, номер варианта — как строку.

## Визуализация

Перед использованием выполните в ноутбуке магическую команду `%matplotlib inline`.
Функции `src/plots.py` возвращают объект `Figure`. Покажите его функцией
`display` и сразу закройте: рисунок, оставленный открытым до конца ячейки,
Jupyter напечатает второй раз.

```python
import math

import matplotlib.pyplot as plt
from IPython.display import display

from src.algorithms import solve_bisection, solve_newton
from src.plots import plot_convergence

def f(x):                                          # уравнение f(x) = 0
    return x ** 3 - x - 2


def df(x):                                         # его производная
    return 3 * x ** 2 - 1


history_bisection, history_newton = [], []
root = solve_newton(f, df, 1.0, tol=1e-8, history=history_newton)
solve_bisection(f, 1, 2, tol=1e-8, history=history_bisection)
figure = plot_convergence(
    {"Метод бисекции": history_bisection, "Метод Ньютона": history_newton}, root
)
display(figure)
plt.close(figure)                                  # иначе Jupyter покажет рисунок ещё раз
```

Интерактивные функции `interactive_bisection`, `interactive_integral`
и `interactive_newton` возвращают виджет `ipywidgets`: ползунками и кнопками
задают число шагов бисекции, число отрезков и формулу интегрирования, начальное
приближение метода Ньютона — рисунок обновляется сразу. Оставьте вызов
последним выражением ячейки.

```python
import math

from src.plots import interactive_integral

interactive_integral(math.exp, 0, 1, n_max=40, exact=math.e - 1)
```
