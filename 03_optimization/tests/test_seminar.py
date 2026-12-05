"""Проверки визуализатора и исполнение семинарского ноутбука без решения задания."""

from collections.abc import Iterator
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from nbclient import NotebookClient
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "optimization_visualization", ROOT / "seminar/visualization.py"
)
visualization = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(visualization)


def quadratic(x):
    return (x - 1.5) ** 2 + 0.5


class StubMinimizer:
    """Тестовый источник заранее заданных чисел, не алгоритм оптимизации."""

    def __init__(self, points):
        self.points = points

    def minimize(self, f, n_steps, x0):
        return iter(self.points)


class VisualizationTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_initial_points(self):
        for start, expected in [(5.0, 5), ((-2, 5), 1.5), ((-2, 1, 5), 1)]:
            with self.subTest(start=start):
                self.assertEqual(visualization.initial_point(start), expected)
        for bad in [(2, 1), (1, 1, 3), (0, np.inf), [1], [[1, 2]], np.nan]:
            with self.subTest(start=bad), self.assertRaises(ValueError):
                visualization.initial_point(bad)

    def test_iteration_budget_and_independent_runs(self):
        source = StubMinimizer([5, 3, 2, 1.5])
        first = visualization.collect_trajectory(source, quadratic, 3, 5)
        second = visualization.collect_trajectory(source, quadratic, 3, 5)
        np.testing.assert_array_equal(first, [5, 3, 2, 1.5])
        np.testing.assert_array_equal(first, second)
        self.assertIsInstance(source.minimize(quadratic, 3, 5), Iterator)

    def test_zero_steps_and_early_stop(self):
        for budget in [0, 10]:
            points = visualization.collect_trajectory(
                StubMinimizer([1.5]), quadratic, budget, (-2, 5)
            )
            np.testing.assert_array_equal(points, [1.5])

    def test_invalid_budget(self):
        for steps in [-1, 1.5, True]:
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                visualization.collect_trajectory(
                    StubMinimizer([0]), quadratic, steps, 0
                )

    def test_invalid_iterator_values(self):
        for points in [[], [3], [5, np.nan], [5, np.inf], [5, [3]], [5, 4, 3]]:
            with self.subTest(points=points), self.assertRaises(ValueError):
                visualization.collect_trajectory(StubMinimizer(points), quadratic, 1, 5)

    def test_list_is_not_an_iterator(self):
        class ListMinimizer:
            def minimize(self, f, n_steps, x0):
                return [x0]

        with self.assertRaises(TypeError):
            visualization.collect_trajectory(ListMinimizer(), quadratic, 0, 5)

    def test_infinite_source_is_bounded(self):
        calls = []

        class InfiniteSource:
            def minimize(self, f, n_steps, x0):
                while True:
                    calls.append(1)
                    yield x0

        with self.assertRaises(ValueError):
            visualization.collect_trajectory(InfiniteSource(), quadratic, 2, 5)
        self.assertEqual(len(calls), 4)

    def test_segments_connect_successive_function_values(self):
        fig = visualization.plot_trajectory(quadratic, [5, 3, 2, 1.5], (-3, 6), step=2)
        path = fig.axes[0].lines[1]
        np.testing.assert_array_equal(path.get_xdata(), [5, 3, 2])
        np.testing.assert_allclose(path.get_ydata(), [quadratic(x) for x in [5, 3, 2]])
        self.assertEqual(path.get_linestyle(), "-")
        self.assertEqual(fig.axes[0].lines[-1].get_xdata()[0], 2)

    def test_single_point_and_outside_warning(self):
        fig = visualization.plot_trajectory(quadratic, [5], (-3, 6))
        self.assertEqual(len(fig.axes[0].lines[1].get_xdata()), 1)
        fig = visualization.plot_trajectory(quadratic, [5, 10], (-3, 6))
        self.assertIn("За пределами окна", fig.axes[0].get_title())

    def test_invalid_plot_inputs(self):
        for points, limits, step in [
            ([], (-3, 6), None),
            ([np.nan], (-3, 6), None),
            ([1], (3, -3), None),
            ([1], (-3, np.inf), None),
            ([1], (-3, 6), 1),
        ]:
            with self.subTest(points=points), self.assertRaises(ValueError):
                visualization.plot_trajectory(quadratic, points, limits, step)
        with self.assertRaises(ValueError):
            visualization.plot_trajectory(lambda x: np.nan, [1], (-3, 6))

    def test_widget_slider_updates_without_rerunning_iterator(self):
        class CountingSource:
            calls = 0

            def minimize(self, f, n_steps, x0):
                self.calls += 1
                return iter([5, 3, 2])

        source = CountingSource()
        shown = []
        with patch.object(visualization, "display", side_effect=shown.append):
            panel = visualization.visualize_minimizer(source, quadratic, 2, 5)
            play, slider = panel.children[0].children
            self.assertEqual(slider.max, 2)
            self.assertEqual(play.max, 2)
            slider.value = 2
        self.assertEqual(source.calls, 1)
        self.assertEqual(len(shown), 2)
        np.testing.assert_array_equal(shown[-1].axes[0].lines[1].get_xdata(), [5, 3, 2])
        self.assertEqual(plt.get_fignums(), [])
        panel.close()


class NotebookTests(unittest.TestCase):
    def test_notebook_executes_and_controls_recompute(self):
        notebook = nbformat.read(ROOT / "seminar/scipy_optimize.ipynb", as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            self.assertFalse(
                any(ord(c) < 32 and c not in "\n\r\t" for c in cell.source)
            )
        # Дополнительная ячейка только для теста; не добавляем её в учебный файл.
        notebook.cells.append(nbformat.v4.new_code_cell("""
for name in functions:
    minimize_controls["function_name"].value = name
    for method in ["BFGS", "Nelder-Mead", "Powell"]:
        minimize_controls["method"].value = method
        minimize_controls["start"].value = -2.0
minimize_controls["maxiter"].value = 1
fit_controls["noise"].value = 0
fit_controls["a0"].value = 7
fit_controls["b0"].value = 2.5
fit_controls["c0"].value = -2
fit_controls["noise"].value = 0.8
clean_fit, _ = curve_fit(decay, fit_x, decay(fit_x, *true_parameters), p0=[2, .5, 0])
assert np.allclose(clean_fit, true_parameters, atol=1e-5)
"""))
        executed = NotebookClient(
            notebook,
            timeout=180,
            kernel_name="python3",
            resources={"metadata": {"path": str(ROOT / "seminar")}},
        ).execute()
        errors = []

        def find_errors(value):
            if isinstance(value, dict):
                if value.get("output_type") == "error":
                    errors.append(value)
                for child in value.values():
                    find_errors(child)
            elif isinstance(value, list):
                for child in value:
                    find_errors(child)

        find_errors(executed)
        self.assertEqual(errors, [], "Ошибка, в том числе внутри Output-виджета")


if __name__ == "__main__":
    unittest.main()
