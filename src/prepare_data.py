from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/"data"/"raw"/"training_tickets.csv"
OUT=ROOT/"data"/"processed"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(RAW)
    required={"title","description","category","priority"}
    missing=required-set(df.columns)
    if missing: raise ValueError(f"Training data is missing columns: {sorted(missing)}")
    df=df.dropna(subset=list(required)).drop_duplicates()
    df["text"]=(df["title"].astype(str)+". "+df["description"].astype(str)).str.strip()
    df.to_csv(OUT/"tickets.csv",index=False)
    print(f"Prepared {len(df)} ticket examples")

if __name__=="__main__": main()
