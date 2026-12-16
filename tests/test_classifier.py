from pathlib import Path
import joblib
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def test_seed_dataset_has_all_labels():
    data=pd.read_csv(ROOT/"data"/"raw"/"training_tickets.csv")
    assert data["category"].nunique()==5
    assert data["priority"].nunique()==4
    assert data["text"].str.len().min()>5

def test_saved_models_return_valid_probabilities():
    for target,expected in (("category",5),("priority",4)):
        model=joblib.load(ROOT/"models"/f"{target}_classifier.joblib")
        probabilities=model.predict_proba(["VPN cannot connect from home and keeps disconnecting"])[0]
        assert len(probabilities)==expected
        assert abs(float(probabilities.sum())-1.0)<1e-6
        assert 0.0<=float(probabilities.max())<=1.0
