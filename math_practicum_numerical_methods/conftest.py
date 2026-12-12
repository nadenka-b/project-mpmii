"""Общие настройки pytest: графики строятся без окон и закрываются после каждого теста."""

import matplotlib
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg")      # тесты не должны открывать окна графиков


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")
