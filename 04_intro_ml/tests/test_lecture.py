"""Keep the theory lecture separate from implementation details."""

from pathlib import Path
import unittest


LECTURE = Path(__file__).resolve().parents[1] / "slides" / "lesson04.tex"


class LectureScopeTests(unittest.TestCase):
    def test_practical_tools_stay_in_notebooks(self):
        source = LECTURE.read_text()
        for name in (
            "scipy", "numpy", "sklearn", "Pipeline", "FunctionTransformer",
            "PolynomialFeatures", "MinMaxScaler", "StandardScaler",
            "Что будет на семинаре",
        ):
            with self.subTest(name=name):
                self.assertNotIn(name, source)

    def test_train_test_and_overfitting_are_explained(self):
        source = LECTURE.read_text()
        for fragment in (
            "Обучающая выборка", "Тестовая выборка", "L_{\\mathrm{train}}",
            "L_{\\mathrm{test}}", "переобучения", "случайный шум",
            "непересекающиеся", "нового объекта",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, source)
        self.assertEqual(source.count("\\begin{frame}"), 34)
        self.assertEqual(source.count("\\begin{frame}"), source.count("\\end{frame}"))


if __name__ == "__main__":
    unittest.main()
