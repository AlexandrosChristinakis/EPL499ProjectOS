"""
Challenge A: Fully human-written (0) vs Human-written -> AI-polished (1)

Models 1-3 (baseline + linear BoW/TF-IDF) wrapped in sklearn Pipelines
so each exposes predict(texts): raw text in -> 0/1 labels out.

Author: Alex

AI Usage Declaration:
  We used AI-based tools (ChatGPT / Claude) as supplementary aids for
  code debugging, boilerplate generation, and documentation drafting.
  All experimental design, model selection, and result interpretation
  were carried out by the team members.
"""

import os
import json
import warnings

import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline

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


def evaluate(name, y_true, y_pred):
    print(f"\n--- {name} ---")
    print(classification_report(y_true, y_pred, digits=4))
    macro = f1_score(y_true, y_pred, average="macro")
    print(f"Macro-F1: {macro:.4f}")
    return macro


def save_errors(test_df, y_true, y_pred, challenge, model_name, n=5):
    mask = y_true != y_pred
    wrong = test_df[mask].copy()
    wrong["true_label"] = y_true[mask].values
    wrong["predicted_label"] = y_pred[mask]
    wrong["text_snippet"] = wrong["text"].str[:200]
    wrong = wrong[["id", "true_label", "predicted_label", "text_snippet"]].head(n)

    path = os.path.join(OUTPUT_DIR, f"errors_{challenge}.csv")
    wrong.to_csv(path, index=False)
    print(f"\n{len(wrong)} misclassified examples saved to {path}  (model: {model_name})")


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

    # --- 1. Baseline: CountBoW + MultinomialNB (Pipeline) ---
    print_header("1. Baseline -- Count-based BoW + MultinomialNB")
    pipe_nb = make_pipeline(
        CountVectorizer(max_features=10000, min_df=5),
        MultinomialNB(alpha=1.0),
    )
    pipe_nb.fit(X_train, y_train)
    p1 = pipe_nb.predict(X_test)
    m1 = evaluate("CountBoW + MultinomialNB (baseline)", y_test, p1)
    results["CountBoW + MultinomialNB (baseline)"] = m1

    # --- 2. Count-based BoW + LR (Pipeline) ---
    print_header("2. Count-based BoW + LR")
    pipe_bow_lr = make_pipeline(
        CountVectorizer(max_features=10000, min_df=5),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    pipe_bow_lr.fit(X_train, y_train)
    p2 = pipe_bow_lr.predict(X_test)
    m2 = evaluate("Count-based BoW + LR", y_test, p2)
    results["Count-based BoW + LR"] = m2

    # --- 3. TF-IDF + LR (Pipeline) ---
    print_header("3. TF-IDF + LR")
    pipe_tfidf_lr = make_pipeline(
        TfidfVectorizer(max_features=10000, min_df=5),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    pipe_tfidf_lr.fit(X_train, y_train)
    p3 = pipe_tfidf_lr.predict(X_test)
    m3 = evaluate("TF-IDF + LR", y_test, p3)
    results["TF-IDF + LR"] = m3

    # --- Summary ---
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
        "Count-based BoW + LR": p2,
        "TF-IDF + LR": p3,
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

    save_errors(test_df, y_test, best_preds, "A", best_name)


if __name__ == "__main__":
    main()
