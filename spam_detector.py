"""Spam message detector using TF-IDF and Naive Bayes."""
import csv
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

DATA = Path(__file__).parent / "data" / "messages.csv"


def load_data(path=DATA):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["label"] for r in rows]


def build_model():
    return make_pipeline(TfidfVectorizer(), MultinomialNB())


def main():
    texts, labels = load_data()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(build_model(), texts, labels, cv=folds)
    print(f"Cross-validation accuracy: {scores.mean():.0%} on {len(texts)} messages")

    model = build_model().fit(texts, labels)
    if len(sys.argv) > 1:
        print("Prediction:", model.predict([" ".join(sys.argv[1:])])[0])
        return
    while True:
        message = input("\nEnter a message (or press Enter to quit): ").strip()
        if not message:
            break
        print("Prediction:", model.predict([message])[0])


if __name__ == "__main__":
    main()
