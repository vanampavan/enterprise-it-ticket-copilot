"""Validate and normalize the starter ticket dataset."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/"data"/"raw"/"training_tickets.csv"

def main():
    df=pd.read_csv(RAW)
    if {"text","category","priority"}.issubset(df.columns):
        df["text"]=df["text"].astype(str).str.strip()
    elif {"title","description","category","priority"}.issubset(df.columns):
        df["text"]=(df["title"].fillna("").astype(str)+". "+df["description"].fillna("").astype(str)).str.strip()
    else:
        raise ValueError("CSV must contain text/category/priority or title/description/category/priority columns")
    df=df.dropna(subset=["category","priority"])
    df=df[df["text"].str.len()>5].drop_duplicates(subset=["text","category","priority"])
    RAW.parent.mkdir(parents=True,exist_ok=True)
    df[["text","category","priority"]].to_csv(RAW,index=False)
    print(f"Validated {len(df)} ticket examples")

if __name__=="__main__": main()
