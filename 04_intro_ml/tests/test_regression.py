"""Teacher-only feasibility evidence; not a student notebook solution."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yacht_evaluation import load_splits, evaluate


class RegressionTests(unittest.TestCase):
    def test_yacht_split_and_reference(self):
        xt, xv, xs, yt, yv, ys = load_splits()
        self.assertEqual((len(xt), len(xv), len(xs)), (184, 62, 62))
        self.assertTrue(set(xt.index).isdisjoint(xv.index))
        self.assertTrue(set(xs.index).isdisjoint(set(xt.index) | set(xv.index)))
        self.assertTrue(np.isfinite(xt).all().all())
        baseline = LinearRegression().fit(xt, yt)
        self.assertGreater(mean_absolute_error(yv, baseline.predict(xv)), 2)
        self.assertGreater(mean_absolute_error(ys, baseline.predict(xs)), 2)
        for degree in (2, 3):
            model = make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False), LinearRegression())
            model.fit(xt, yt)
            print(degree, "validation RR", mean_absolute_error(yv, model.predict(xv)))
            if degree == 3:
                self.assertLess(mean_absolute_error(yv, model.predict(xv)), 1.6)
                model.fit(pd.concat([xt, xv]), pd.concat([yt, yv]))
                self.assertLess(evaluate(model), 1.8)
        with self.assertRaises(AssertionError):
            evaluate(baseline)


class NotebookExecutionTests(unittest.TestCase):
    """Run actual teaching cells, including their numerical assertions."""

    def test_notebooks_execute_from_supported_directories(self):
        import nbformat
        from nbclient import NotebookClient

        lesson = Path(__file__).resolve().parents[1]
        for relative in ("seminar/linear_regression.ipynb", "hw/yacht.ipynb"):
            for working_directory in (lesson.parent, lesson, (lesson / relative).parent):
                with self.subTest(notebook=relative, cwd=str(working_directory)):
                    notebook = nbformat.read(lesson / relative, as_version=4)
                    nbformat.validate(notebook)
                    executed = NotebookClient(
                        notebook,
                        timeout=120,
                        kernel_name="python3",
                        resources={"metadata": {"path": str(working_directory)}},
                    ).execute()
                    if relative.startswith("seminar"):
                        # Stored outputs are not evidence: execute asserts anew.
                        source = "\n".join(cell.source for cell in executed.cells)
                        self.assertIn("np.testing.assert_allclose(result.x, theta", source)
                        self.assertIn("np.testing.assert_allclose(check.predict", source)


if __name__ == "__main__":
    unittest.main()
