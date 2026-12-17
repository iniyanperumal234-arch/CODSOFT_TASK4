import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "spam.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "spam_model.joblib"

def load_data(path=DATA):
    # The supplied SMS Spam Collection CSV is commonly encoded as latin-1.
    df = pd.read_csv(path, encoding="latin-1")
    if {"v1", "v2"}.issubset(df.columns):
        df = df.rename(columns={"v1": "label", "v2": "message"})
    elif {"label", "message"}.issubset(df.columns):
        pass
    else:
        raise ValueError("Expected columns v1/v2 or label/message in data/spam.csv")
    df = df[["message", "label"]].dropna()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])]
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["message"] != ""].drop_duplicates()
    if df["label"].nunique() != 2:
        raise ValueError("Dataset must contain both ham and spam labels.")
    return df

def main():
    parser = argparse.ArgumentParser(description="Train an SMS spam classifier.")
    parser.add_argument("--data", default=str(DATA), help="Path to labeled SMS CSV")
    args = parser.parse_args()
    df = load_data(Path(args.data))
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.20, random_state=42, stratify=df["label"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)),
        ("classifier", MultinomialNB(alpha=0.5))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Records used: {len(df):,}")
    print(f"Train records: {len(X_train):,} | Test records: {len(X_test):,}")
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print("\nClassification report:\n", classification_report(y_test, pred, zero_division=0))
    print("Confusion matrix [ham, spam]:\n", confusion_matrix(y_test, pred, labels=["ham", "spam"]))
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
