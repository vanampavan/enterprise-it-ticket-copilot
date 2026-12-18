from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "training_tickets.csv"


def load_training_frame():
    frame = pd.read_csv(DATA)
    assert {"category", "priority"}.issubset(frame.columns)
    assert "text" in frame.columns or {"title", "description"}.issubset(frame.columns)
    return frame


def test_training_data_has_all_priority_classes_and_minimum_coverage():
    frame = load_training_frame()
    counts = frame["priority"].value_counts()
    assert set(counts.index) == {"Low", "Medium", "High", "Critical"}
    assert counts.min() >= 20


def test_training_data_has_all_ticket_categories():
    frame = load_training_frame()
    expected = {
        "Network & VPN",
        "Identity & Access",
        "Software & Licensing",
        "Hardware & Device",
        "Email & Collaboration",
    }
    assert set(frame["category"].unique()) == expected
