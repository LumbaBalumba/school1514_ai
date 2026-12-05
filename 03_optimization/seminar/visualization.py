"""Визуализация одномерных траекторий в Jupyter, без реализации оптимизаторов."""

from collections.abc import Callable, Iterator, Sequence
from numbers import Integral
from typing import Protocol

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
from matplotlib.figure import Figure

ScalarFunction = Callable[[float], float]
Start = float | tuple[float, float] | tuple[float, float, float]


class Minimizer(Protocol):
    """Общий интерфейс для трёх вариантов задания."""

    def minimize(
        self, f: ScalarFunction, n_steps: int, x0: Start
    ) -> Iterator[float]: ...


def _scalar(value: object, name: str) -> float:
    array = np.asarray(value)
    if array.ndim != 0:
        raise ValueError(f"{name}: ожидается одно число, а не массив или интервал.")
    number = float(array)
    if not np.isfinite(number):
        raise ValueError(f"{name}: значение должно быть конечным.")
    return number


def initial_point(x0: Start) -> float:
    """Скаляр; середина интервала; средняя точка упорядоченной тройки."""
    array = np.asarray(x0, dtype=float)
    if array.ndim == 0:
        return _scalar(x0, "x0")
    if array.ndim != 1 or len(array) not in (2, 3):
        raise ValueError("x0: нужно число, пара (a, b) или тройка (x1, x2, x3).")
    if not np.all(np.isfinite(array)) or not np.all(np.diff(array) > 0):
        raise ValueError("Точки x0 должны быть конечными и строго возрастать.")
    if len(array) == 2:
        return float(array[0] / 2 + array[1] / 2)
    return float(array[1])


def collect_trajectory(
    minimizer: Minimizer, f: ScalarFunction, n_steps: int, x0: Start
) -> np.ndarray:
    """Считать не больше n_steps + 1 точек, проверяя учебный контракт.

    Первая точка — начальное приближение, далее не больше n_steps обновлений.
    Допускается ранняя остановка. Лишняя точка считается ошибкой интерфейса.
    """
    if isinstance(n_steps, bool) or not isinstance(n_steps, Integral) or n_steps < 0:
        raise ValueError("n_steps должно быть целым неотрицательным числом.")
    expected = initial_point(x0)
    iterator = minimizer.minimize(f, n_steps=n_steps, x0=x0)
    if not isinstance(iterator, Iterator):
        raise TypeError("minimize должен возвращать итератор, не список.")
    points = []
    # Дополнительное чтение обнаруживает ошибку «на один шаг больше».
    # Даже бесконечный генератор не зацикливает сборщик.
    for _ in range(n_steps + 2):
        try:
            value = next(iterator)
        except StopIteration:
            break
        points.append(_scalar(value, "Приближение"))
    if not points:
        raise ValueError("Итератор должен выдать хотя бы начальную точку.")
    if len(points) > n_steps + 1:
        raise ValueError("Выдано больше n_steps обновлений после начальной точки.")
    if not np.isclose(points[0], expected, rtol=1e-12, atol=1e-12):
        raise ValueError("Первое значение итератора не совпадает с начальной точкой.")
    return np.asarray(points, dtype=float)


def _points_array(points: Sequence[float]) -> np.ndarray:
    result = np.asarray(points, dtype=float)
    if result.ndim != 1 or not len(result) or not np.all(np.isfinite(result)):
        raise ValueError("Траектория должна содержать конечные числа и не быть пустой.")
    return result


def plot_trajectory(
    f: ScalarFunction,
    points: Sequence[float],
    xlim: tuple[float, float],
    step: int | None = None,
) -> Figure:
    """Соединить (x_k, f(x_k)) прямыми отрезками, а не дугами графика."""
    points = _points_array(points)
    left, right = xlim
    if not np.isfinite([left, right]).all() or left >= right:
        raise ValueError("xlim: левая граница должна быть меньше правой.")
    if step is None:
        step = len(points) - 1
    if not isinstance(step, Integral) or not 0 <= step < len(points):
        raise ValueError("Номер шага находится вне траектории.")
    grid = np.linspace(left, right, 400)
    curve = np.array([_scalar(f(float(x)), "f(x)") for x in grid])
    visible = points[: step + 1]
    heights = np.array([_scalar(f(float(x)), "f(x_k)") for x in visible])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(grid, curve, color="steelblue", label="f(x)")
    ax.plot(visible, heights, "o-", color="tomato", label="Шаги алгоритма")
    ax.plot(visible[0], heights[0], "s", color="black", label="Начало")
    ax.plot(
        visible[-1],
        heights[-1],
        "*",
        color="crimson",
        markersize=13,
        label="Текущая точка",
    )
    ax.set(xlim=(left, right), xlabel="x", ylabel="f(x)")
    title = f"Шаг {step}: x = {visible[-1]:.6g}, f(x) = {heights[-1]:.6g}"
    outside = np.count_nonzero((visible < left) | (visible > right))
    if outside:
        title += f"\nЗа пределами окна по x: {outside} точек; расширьте xlim"
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def trajectory_widgets(
    f: ScalarFunction,
    points: Sequence[float],
    xlim: tuple[float, float] = (-4, 7),
) -> widgets.VBox:
    """Ползунок и проигрывание уже вычисленной последовательности."""
    points = _points_array(points).copy()
    slider = widgets.IntSlider(
        value=0,
        min=0,
        max=len(points) - 1,
        description="Шаг:",
        continuous_update=False,
    )
    play = widgets.Play(value=0, min=0, max=len(points) - 1, interval=500)
    widgets.jslink((play, "value"), (slider, "value"))
    output = widgets.Output()

    def redraw(change: dict | None = None) -> None:
        with output:
            output.clear_output(wait=True)
            fig = plot_trajectory(f, points, xlim, step=slider.value)
            try:
                display(fig)
            finally:
                plt.close(fig)

    slider.observe(redraw, names="value")
    redraw()
    return widgets.VBox([widgets.HBox([play, slider]), output])


def visualize_minimizer(
    minimizer: Minimizer,
    f: ScalarFunction,
    n_steps: int,
    x0: Start,
    xlim: tuple[float, float] = (-4, 7),
) -> widgets.VBox:
    """Запустить любой ученический минимизатор и показать его приближения.

    Итератор потребляется один раз при создании панели; ползунок лишь выбирает
    видимый префикс. Изменив гиперпараметры, создайте панель повторно.
    """
    points = collect_trajectory(minimizer, f, n_steps, x0)
    return trajectory_widgets(f, points, xlim)
