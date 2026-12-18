"""Train tuned, calibrated TF-IDF + LinearSVC models for category and priority."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "training_tickets.csv"
MODELS = ROOT / "models"


def train(target, frame):
    x_train, x_test, y_train, y_test = train_test_split(
        frame["text"], frame[target], test_size=0.25,
        random_state=42, stratify=frame[target]
    )
    base = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), max_features=20000, min_df=1,
            sublinear_tf=True, strip_accents="unicode"
        )),
        ("svc", LinearSVC(class_weight="balanced", random_state=42))
    ])
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    search = GridSearchCV(
        base,
        param_grid={"svc__C": [0.5, 1.0, 2.0, 4.0]},
        scoring="f1_macro",
        cv=folds,
        n_jobs=1,
        refit=True
    )
    search.fit(x_train, y_train)

    # Calibrate only after selecting C inside the training partition.
    model = CalibratedClassifierCV(
        estimator=search.best_estimator_, method="sigmoid", cv=3
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print(f"\\n{target.upper()} evaluation (held-out synthetic starter data):")
    print(f"Best parameters: {search.best_params_}")
    print(f"Macro F1: {f1_score(y_test, predictions, average='macro'):.3f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions, zero_division=0))
    return model


def main():
    if not DATA.exists():
        raise SystemExit("Run python -m src.prepare_data first")
    frame = pd.read_csv(DATA).dropna(subset=["text", "category", "priority"])
    frame["text"] = frame["text"].astype(str).str.strip()
    frame = frame[frame["text"].str.len() > 5]
    MODELS.mkdir(exist_ok=True)
    for target in ("category", "priority"):
        joblib.dump(train(target, frame), MODELS / f"{target}_classifier.joblib")
        print(f"Saved {target} model")


if __name__ == "__main__":
    main()
