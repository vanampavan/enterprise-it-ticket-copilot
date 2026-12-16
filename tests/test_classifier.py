from src.train_classifier import train_one
def test_calibrated_model_predicts(tmp_path):
    texts=[f"VPN network failure example {i}" for i in range(6)]+[f"password reset account example {i}" for i in range(6)]
    labels=["Network & VPN"]*6+["Identity & Access"]*6
    path=tmp_path/"model.joblib"
    model=train_one(texts,labels,path)
    probs=model.predict_proba(["VPN cannot connect"])[0]
    assert path.exists()
    assert abs(float(probs.sum())-1)<1e-6
