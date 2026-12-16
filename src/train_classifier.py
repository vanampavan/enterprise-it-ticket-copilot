"""Train calibrated TF-IDF + LinearSVC models for category and priority."""
from pathlib import Path
import joblib, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"raw"/"training_tickets.csv"
MODELS=ROOT/"models"

def train(target, frame):
    x_train,x_test,y_train,y_test=train_test_split(frame["text"],frame[target],test_size=.25,random_state=42,stratify=frame[target])
    base=Pipeline([("tfidf",TfidfVectorizer(ngram_range=(1,2),max_features=20000,min_df=1,sublinear_tf=True,strip_accents="unicode")),
                   ("svc",LinearSVC(C=1.5,class_weight="balanced",random_state=42))])
    model=CalibratedClassifierCV(estimator=base,method="sigmoid",cv=3)
    model.fit(x_train,y_train)
    print(f"\n{target.upper()} evaluation (synthetic starter data):")
    print(classification_report(y_test,model.predict(x_test),zero_division=0))
    return model

def main():
    if not DATA.exists(): raise SystemExit("Run python -m src.prepare_data first")
    frame=pd.read_csv(DATA).dropna(subset=["text","category","priority"])
    MODELS.mkdir(exist_ok=True)
    for target in ("category","priority"):
        joblib.dump(train(target,frame),MODELS/f"{target}_classifier.joblib")
        print(f"Saved {target} model")

if __name__=="__main__": main()
