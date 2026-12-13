"""Проверки учебного ноутбука practicum.ipynb.

Ноутбук — главная часть модуля, поэтому он проверяется наравне с остальным кодом:
сохранённый файл должен содержать выводы всех ячеек, выполненных по порядку
и без ошибок, а сам ноутбук — выполняться сверху вниз в только что запущенном ядре.
"""

import json
import warnings
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parent.parent
NOTEBOOK = MODULE / "practicum.ipynb"


def notebook_problems(cells):
    """Возвращает список проблем кодовых ячеек; пустой список — всё в порядке.

    Ячейки должны быть выполнены по порядку (номера выполнения 1, 2, 3, …), без
    ошибок и предупреждений в выводе, и ни один рисунок не должен быть напечатан
    дважды. Функция читает ячейки как словари, поэтому годится и для файла,
    и для ноутбука, только что выполненного в памяти.
    """
    problems, expected = [], 1
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        number, expected = expected, expected + 1
        if cell.get("execution_count") != number:
            problems.append(
                f"ячейка {number}: номер выполнения {cell.get('execution_count')!r}, ожидался {number}"
            )
        pictures = set()
        for output in cell.get("outputs", []):
            if output["output_type"] == "error":
                problems.append(f"ячейка {number}: ошибка {output.get('ename')}")
            text = output.get("text", "")
            text = "".join(text) if isinstance(text, list) else text
            if output["output_type"] == "stream" and output.get("name") == "stderr" and text.strip():
                problems.append(f"ячейка {number}: предупреждение или трассировка в потоке ошибок")
            picture = output.get("data", {}).get("image/png")
            if picture is not None:
                picture = "".join(picture) if isinstance(picture, list) else picture
                if picture in pictures:
                    problems.append(f"ячейка {number}: рисунок напечатан дважды")
                pictures.add(picture)
    return problems


def code_cell(execution_count, outputs):
    return {"cell_type": "code", "execution_count": execution_count, "outputs": outputs}


def picture(data):
    return {"output_type": "display_data", "data": {"image/png": data}}


STDOUT = {"output_type": "stream", "name": "stdout", "text": ["результат\n"]}
STDERR = {"output_type": "stream", "name": "stderr", "text": ["UserWarning: что-то не так\n"]}


@pytest.mark.parametrize(
    "cells, fragment",
    [
        ([code_cell(1, [STDOUT])], None),                               # выполнен по порядку
        ([code_cell(1, [picture("a"), picture("b")])], None),           # два разных рисунка — норма
        ([code_cell(1, []), {"cell_type": "markdown", "source": "текст"}], None),  # разметка не считается
        ([code_cell(None, [])], "номер выполнения None"),               # ячейка не выполнена
        ([code_cell(2, [])], "номер выполнения 2"),                     # начало не с единицы
        ([code_cell(1, []), code_cell(3, [])], "номер выполнения 3"),   # пропуск или сброс ядра
        ([code_cell(1, [{"output_type": "error", "ename": "NameError"}])], "ошибка NameError"),
        ([code_cell(1, [STDOUT, STDERR])], "предупреждение или трассировка"),
        ([code_cell(1, [picture("a"), picture("a")])], "рисунок напечатан дважды"),
    ],
)
def test_problem_finder(tmp_path, cells, fragment):
    path = tmp_path / "notebook.ipynb"
    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
    saved = json.loads(path.read_text(encoding="utf-8"))["cells"]
    problems = notebook_problems(saved)
    if fragment is None:
        assert problems == []
    else:
        assert len(problems) == 1 and fragment in problems[0]


def test_saved_notebook_is_executed_in_order_without_errors():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    assert notebook_problems(cells) == []


def test_notebook_runs_top_to_bottom():
    """Ноутбук выполняется сверху вниз в только что запущенном ядре без ошибок."""
    nbformat = pytest.importorskip("nbformat", reason="нужен Jupyter (pip install -r requirements.txt)")
    nbclient = pytest.importorskip("nbclient", reason="нужен Jupyter (pip install -r requirements.txt)")
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = nbclient.NotebookClient(
        notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(MODULE)}}
    )
    with warnings.catch_warnings():
        # ядро запускается в отдельном процессе, а Python на Windows печатает это
        # предупреждение самого клиента — к содержимому ноутбука оно отношения не имеет
        warnings.filterwarnings("ignore", message="Proactor event loop", category=RuntimeWarning)
        client.execute()
    assert notebook_problems(notebook.cells) == []
