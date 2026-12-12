"""Fixed lesson04 homework split and final evaluation (RR is dimensionless)."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

DATA = Path(__file__).parent / "data" / "yacht_hydrodynamics.data"
FEATURES = ["buoyancy_position", "prismatic", "length_displacement", "beam_draught", "length_beam", "froude"]
THRESHOLD = 2.0


def load_splits():
    """Return 184/62/62 rows, preserving source row indices."""
    frame = pd.read_csv(DATA, sep=r"\s+", header=None, names=FEATURES + ["resistance"])
    dev, test = train_test_split(frame, test_size=.2, random_state=42)
    train, val = train_test_split(dev, test_size=.25, random_state=42)
    return (train[FEATURES], val[FEATURES], test[FEATURES],
            train.resistance, val.resistance, test.resistance)


def evaluate(model):
    """Evaluate a frozen, fitted model. Call once after validation selection."""
    _, _, X_test, _, _, y_test = load_splits()
    error = mean_absolute_error(y_test, model.predict(X_test))
    print(f"Test MAE: {error:.6f} RR; target < {THRESHOLD:.1f} RR")
    assert error < THRESHOLD, "Порог не достигнут; не подбирайте модель по test."
    return error
