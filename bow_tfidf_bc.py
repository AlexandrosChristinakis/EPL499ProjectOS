"""
Challenges B and C: BoW + LR and TF-IDF + LR

Runs Count-based BoW + LR and TF-IDF + LR as sklearn Pipelines on the
B and C datasets. Each pipeline exposes predict(texts): raw text in ->
0/1 labels out.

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
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_challenge(challenge):
    data_dir = os.path.join(BASE_DIR, "data", challenge)
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    return train, test


def print_header(title):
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


def run_challenge(challenge):
    print_header(f"Challenge {challenge}")

    train_df, test_df = load_challenge(challenge)
    print(f"  Train: {len(train_df)} rows  ({train_df['label'].value_counts().to_dict()})")
    print(f"  Test:  {len(test_df)} rows  ({test_df['label'].value_counts().to_dict()})")

    X_train = train_df["text"]
    y_train = train_df["label"]
    X_test = test_df["text"]
    y_test = test_df["label"]

    results = {}

    # --- Count-based BoW + LR (Pipeline) ---
    pipe_bow_lr = make_pipeline(
        CountVectorizer(max_features=10000, min_df=5),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    pipe_bow_lr.fit(X_train, y_train)
    preds_bow = pipe_bow_lr.predict(X_test)
    m1 = evaluate(f"Count-based BoW + LR ({challenge})", y_test, preds_bow)
    results["Count-based BoW + LR"] = m1

    # --- TF-IDF + LR (Pipeline) ---
    pipe_tfidf_lr = make_pipeline(
        TfidfVectorizer(max_features=10000, min_df=5),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    pipe_tfidf_lr.fit(X_train, y_train)
    preds_tfidf = pipe_tfidf_lr.predict(X_test)
    m2 = evaluate(f"TF-IDF + LR ({challenge})", y_test, preds_tfidf)
    results["TF-IDF + LR"] = m2

    # --- Summary ---
    print(f"\n{'Model':<30s} {'Macro-F1':>10s}")
    print("-" * 42)
    for name, score in results.items():
        print(f"  {name:<28s} {score:>8.4f}")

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

    save_errors(test_df, y_test, best_preds, challenge, best_name)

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
