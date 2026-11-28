"""
Challenges B and C: BoW + LR and TF-IDF + LR

Runs the same Count-based BoW + LR and TF-IDF + LR pipelines from
challenge_a.py on the B and C datasets. Saves predictions_B.csv,
predictions_C.csv and macro-F1 scores for the report tables.

Author: Alex
"""

import os
import json
import warnings

import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_challenge(challenge: str):
    data_dir = os.path.join(BASE_DIR, "data", challenge)
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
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


def run_challenge(challenge: str):
    print_header(f"Challenge {challenge}")

    train_df, test_df = load_challenge(challenge)
    print(f"  Train: {len(train_df)} rows  ({train_df['label'].value_counts().to_dict()})")
    print(f"  Test:  {len(test_df)} rows  ({test_df['label'].value_counts().to_dict()})")

    X_train = train_df["text"]
    y_train = train_df["label"]
    X_test = test_df["text"]
    y_test = test_df["label"]

    results = {}

    # --- Count-based BoW + LR ---
    count_vec = CountVectorizer(max_features=10000, min_df=5)
    X_tr_bow = count_vec.fit_transform(X_train)
    X_te_bow = count_vec.transform(X_test)

    lr_bow = LogisticRegression(max_iter=1000, random_state=42)
    lr_bow.fit(X_tr_bow, y_train)
    preds_bow = lr_bow.predict(X_te_bow)
    m1 = evaluate(f"Count-based BoW + LR ({challenge})", y_test, preds_bow)
    results["Count-based BoW + LR"] = m1

    # --- TF-IDF + LR ---
    tfidf_vec = TfidfVectorizer(max_features=10000, min_df=5)
    X_tr_tf = tfidf_vec.fit_transform(X_train)
    X_te_tf = tfidf_vec.transform(X_test)

    lr_tfidf = LogisticRegression(max_iter=1000, random_state=42)
    lr_tfidf.fit(X_tr_tf, y_train)
    preds_tfidf = lr_tfidf.predict(X_te_tf)
    m2 = evaluate(f"TF-IDF + LR ({challenge})", y_test, preds_tfidf)
    results["TF-IDF + LR"] = m2

    # --- Summary ---
    print(f"\n{'Model':<30s} {'Macro-F1':>10s}")
    print("-" * 42)
    for name, score in results.items():
        print(f"  {name:<28s} {score:>8.4f}")

    # pick best model for predictions file
    if m2 >= m1:
        best_preds, best_name = preds_tfidf, "TF-IDF + LR"
    else:
        best_preds, best_name = preds_bow, "Count-based BoW + LR"

    pred_df = pd.DataFrame({"id": test_df["id"], "label": best_preds})
    pred_path = os.path.join(OUTPUT_DIR, f"predictions_{challenge}.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"\nBest: {best_name} -> {pred_path}")

    scores_path = os.path.join(OUTPUT_DIR, f"scores_{challenge}.json")
    with open(scores_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Scores saved to {scores_path}")

    return results


def main():
    all_scores = {}
    for ch in ["B", "C"]:
        all_scores[ch] = run_challenge(ch)

    print_header("ALL RESULTS")
    print(f"\n{'Challenge':<12s} {'BoW+LR':>10s} {'TF-IDF+LR':>12s}")
    print("-" * 36)
    for ch, scores in all_scores.items():
        print(f"  {ch:<10s} {scores['Count-based BoW + LR']:>8.4f}   {scores['TF-IDF + LR']:>10.4f}")


if __name__ == "__main__":
    main()
