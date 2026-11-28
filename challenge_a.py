"""
Challenge A: Fully human-written (0) vs Human-written -> AI-polished (1)

This script implements the baseline and linear approaches for Challenge A:
  1. Count-based BoW + Multinomial Naive Bayes  (baseline)
  2. Count-based BoW + LR                       (linear, count-based)
  3. TF-IDF + LR                                 (linear, tf-idf weighted)

Word2Vec + LR and engineered features + LR live in w2v.py and features.py
so we don't have duplicate numbers for the same model.

Author: Alex
"""

import os
import json
import warnings

import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, f1_score

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "A")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    return train, test


def print_header(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def evaluate(name: str, y_true, y_pred):
    print(f"\n--- {name} ---")
    print(classification_report(y_true, y_pred, digits=4))
    macro = f1_score(y_true, y_pred, average="macro")
    print(f"Macro-F1: {macro:.4f}")
    return macro


def run_baseline(X_train, y_train, X_test, y_test):
    """Baseline: Count-based BoW + Multinomial Naive Bayes."""
    print_header("1. Baseline -- Count-based BoW + MultinomialNB")

    vec = CountVectorizer(max_features=10000, min_df=5)
    X_tr = vec.fit_transform(X_train)
    X_te = vec.transform(X_test)

    clf = MultinomialNB(alpha=1.0)
    clf.fit(X_tr, y_train)
    preds = clf.predict(X_te)

    macro = evaluate("CountBoW + MultinomialNB (baseline)", y_test, preds)
    return preds, macro


def run_bow_tfidf_lr(X_train, y_train, X_test, y_test):
    """Count-based BoW + LR and TF-IDF + LR."""
    print_header("2. Count-based BoW + LR  &  TF-IDF + LR")

    count_vec = CountVectorizer(max_features=10000, min_df=5)
    X_tr_bow = count_vec.fit_transform(X_train)
    X_te_bow = count_vec.transform(X_test)

    lr_bow = LogisticRegression(max_iter=1000, random_state=42)
    lr_bow.fit(X_tr_bow, y_train)
    preds_bow = lr_bow.predict(X_te_bow)
    m1 = evaluate("Count-based BoW + LR", y_test, preds_bow)

    tfidf_vec = TfidfVectorizer(max_features=10000, min_df=5)
    X_tr_tf = tfidf_vec.fit_transform(X_train)
    X_te_tf = tfidf_vec.transform(X_test)

    lr_tfidf = LogisticRegression(max_iter=1000, random_state=42)
    lr_tfidf.fit(X_tr_tf, y_train)
    preds_tfidf = lr_tfidf.predict(X_te_tf)
    m2 = evaluate("TF-IDF + LR", y_test, preds_tfidf)

    return preds_bow, m1, preds_tfidf, m2


def main():
    print("Loading Challenge A data ...")
    train_df, test_df = load_data()
    print(f"  Train: {len(train_df)} rows  ({train_df['label'].value_counts().to_dict()})")
    print(f"  Test:  {len(test_df)} rows  ({test_df['label'].value_counts().to_dict()})")

    X_train = train_df["text"]
    y_train = train_df["label"]
    X_test = test_df["text"]
    y_test = test_df["label"]

    results = {}

    p1, m1 = run_baseline(X_train, y_train, X_test, y_test)
    results["CountBoW + MultinomialNB (baseline)"] = m1

    p2a, m2a, p2b, m2b = run_bow_tfidf_lr(X_train, y_train, X_test, y_test)
    results["Count-based BoW + LR"] = m2a
    results["TF-IDF + LR"] = m2b

    print_header("SUMMARY -- Challenge A")
    print(f"\n{'Model':<45s} {'Macro-F1':>10s}")
    print("-" * 57)
    for name, score in results.items():
        marker = " <-- BEST" if score == max(results.values()) else ""
        print(f"  {name:<43s} {score:>8.4f}{marker}")
    print("-" * 57)

    best_name = max(results, key=results.get)
    best_preds_map = {
        "CountBoW + MultinomialNB (baseline)": p1,
        "Count-based BoW + LR": p2a,
        "TF-IDF + LR": p2b,
    }
    best_preds = best_preds_map[best_name]
    print(f"\nBest model: {best_name}")

    pred_df = pd.DataFrame({"id": test_df["id"], "label": best_preds})
    pred_path = os.path.join(OUTPUT_DIR, "predictions_A.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"Predictions saved to {pred_path}")

    scores_path = os.path.join(OUTPUT_DIR, "scores_A.json")
    with open(scores_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Scores saved to {scores_path}")


if __name__ == "__main__":
    main()
