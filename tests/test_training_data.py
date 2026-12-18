from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "training_tickets.csv"

def test_training_data_has_all_priority_classes_and_minimum_coverage():
    frame = pd.read_csv(DATA)
    assert {"title", "description", "category", "priority"}.issubset(frame.columns)
    counts = frame["priority"].value_counts()
    assert set(counts.index) == {"Low", "Medium", "High", "Critical"}
    assert counts.min() >= 20

def test_training_data_has_all_ticket_categories():
    frame = pd.read_csv(DATA)
    expected = {
        "Network & VPN",
        "Identity & Access",
        "Software & Licensing",
        "Hardware & Device",
        "Email & Collaboration",
    }
    assert set(frame["category"].unique()) == expected
