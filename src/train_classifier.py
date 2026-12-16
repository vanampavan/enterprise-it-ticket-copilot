from pathlib import Path
import joblib, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
ROOT=Path(__file__).resolve().parents[1]
MODEL_DIR=ROOT/"models"
class Classifier:
    def __init__(self,path): self.pipeline=joblib.load(path)
    def predict_with_confidence(self,text):
        probs=self.pipeline.predict_proba([text])[0]
        idx=int(probs.argmax())
        return str(self.pipeline.classes_[idx]),float(probs[idx])
def train_one(texts, labels, output):
    base=Pipeline([("tfidf",TfidfVectorizer(max_features=15000,ngram_range=(1,2),min_df=1,sublinear_tf=True)),("svc",LinearSVC(C=1.0))])
    model=CalibratedClassifierCV(base,method="sigmoid",cv=3)
    model.fit(texts,labels); joblib.dump(model,output)
    return model
def load_models():
    return {"category":Classifier(MODEL_DIR/"category_classifier.joblib"),"priority":Classifier(MODEL_DIR/"priority_classifier.joblib")}
def main():
    df=pd.read_csv(ROOT/"data"/"raw"/"training_tickets.csv")
    texts=(df.title.astype(str)+". "+df.description.astype(str)).tolist()
    MODEL_DIR.mkdir(exist_ok=True)
    train_one(texts,df.category.tolist(),MODEL_DIR/"category_classifier.joblib")
    train_one(texts,df.priority.tolist(),MODEL_DIR/"priority_classifier.joblib")
    print(f"Trained category and priority classifiers on {len(df)} examples")
if __name__=="__main__": main()
