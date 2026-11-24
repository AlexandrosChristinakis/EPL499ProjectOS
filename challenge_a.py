"""
Challenge A: Fully human-written (0) vs Human-written → AI-polished (1)

This script implements the four required approaches for Challenge A:
  1. Count-based BoW + Multinomial Naive Bayes  (baseline)
  2. Count-based BoW + LR  and  TF-IDF + LR
  3. Word2Vec + LR
  4. 10+ engineered features + LR

Each model reports classification_report and macro-F1 on the validation set.
All fitting is done on train.csv only.
"""

import os
import re
import string
import warnings

import numpy as np
import pandas as pd
from collections import Counter

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler

from gensim.models import Word2Vec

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


# =========================================================================
# 1. BASELINE: Count-based BoW + Multinomial Naive Bayes
# =========================================================================
def run_baseline(X_train, y_train, X_test, y_test):
    print_header("1. Baseline — Count-based BoW + MultinomialNB")
    vec = CountVectorizer(max_features=10000, min_df=5)
    X_tr = vec.fit_transform(X_train)
    X_te = vec.transform(X_test)

    clf = MultinomialNB(alpha=1.0)
    clf.fit(X_tr, y_train)
    preds = clf.predict(X_te)

    macro = evaluate("CountBoW + MultinomialNB (baseline)", y_test, preds)
    return preds, macro


# =========================================================================
# 2. Count-based BoW + LR  and  TF-IDF + LR
# =========================================================================
def run_bow_tfidf_lr(X_train, y_train, X_test, y_test):
    print_header("2. Count-based BoW + LR  &  TF-IDF + LR")

    # 2a — Count-based BoW + LR
    count_vec = CountVectorizer(max_features=10000, min_df=5)
    X_tr_bow = count_vec.fit_transform(X_train)
    X_te_bow = count_vec.transform(X_test)

    lr_bow = LogisticRegression(max_iter=1000, random_state=42)
    lr_bow.fit(X_tr_bow, y_train)
    preds_bow = lr_bow.predict(X_te_bow)
    m1 = evaluate("Count-based BoW + LR", y_test, preds_bow)

    # 2b — TF-IDF + LR
    tfidf_vec = TfidfVectorizer(max_features=10000, min_df=5)
    X_tr_tf = tfidf_vec.fit_transform(X_train)
    X_te_tf = tfidf_vec.transform(X_test)

    lr_tfidf = LogisticRegression(max_iter=1000, random_state=42)
    lr_tfidf.fit(X_tr_tf, y_train)
    preds_tfidf = lr_tfidf.predict(X_te_tf)
    m2 = evaluate("TF-IDF + LR", y_test, preds_tfidf)

    return preds_bow, m1, preds_tfidf, m2


# =========================================================================
# 3. Word2Vec + LR
# =========================================================================
def tokenize_simple(text: str) -> list[str]:
    return text.lower().split()


def doc_vector(tokens, model, dim):
    vecs = [model.wv[w] for w in tokens if w in model.wv]
    if vecs:
        return np.mean(vecs, axis=0)
    return np.zeros(dim)


def run_word2vec_lr(X_train, y_train, X_test, y_test):
    print_header("3. Word2Vec + LR")

    train_tokens = [tokenize_simple(t) for t in X_train]
    test_tokens = [tokenize_simple(t) for t in X_test]

    dim = 100
    w2v = Word2Vec(
        sentences=train_tokens,
        vector_size=dim,
        window=5,
        min_count=5,
        workers=4,
        seed=42,
        epochs=10,
    )

    X_tr_w2v = np.array([doc_vector(tok, w2v, dim) for tok in train_tokens])
    X_te_w2v = np.array([doc_vector(tok, w2v, dim) for tok in test_tokens])

    scaler = StandardScaler()
    X_tr_w2v = scaler.fit_transform(X_tr_w2v)
    X_te_w2v = scaler.transform(X_te_w2v)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_tr_w2v, y_train)
    preds = lr.predict(X_te_w2v)

    macro = evaluate("Word2Vec + LR", y_test, preds)
    return preds, macro


# =========================================================================
# 4. Engineered Features + LR  (≥ 10 features)
# =========================================================================

FUNCTION_WORDS = {
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "with",
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "may", "might", "can", "could",
    "that", "which", "who", "whom", "this", "these", "those",
    "it", "its", "he", "she", "they", "them", "we", "I",
    "and", "but", "or", "nor", "so", "yet",
    "if", "then", "because", "although", "while", "since",
    "not", "no", "very", "more", "most", "also", "just", "however",
    "therefore", "furthermore", "moreover", "nevertheless", "consequently",
}

HEDGING_WORDS = {
    "perhaps", "maybe", "possibly", "probably", "likely", "seemingly",
    "apparently", "suggest", "suggests", "suggested", "indicate",
    "indicates", "indicated", "might", "could", "may", "seem", "seems",
    "appeared", "appear", "appears", "somewhat", "relatively",
    "fairly", "rather", "quite", "slightly",
}

TRANSITION_PHRASES = [
    "in addition", "on the other hand", "for example", "for instance",
    "in contrast", "as a result", "in conclusion", "furthermore",
    "moreover", "however", "nevertheless", "consequently", "therefore",
    "in particular", "in other words", "that is to say", "to summarize",
    "it is important to note", "it is worth noting",
    "overall", "ultimately", "significantly", "notably",
]


def extract_features(texts: pd.Series) -> pd.DataFrame:
    """Extract 15 hand-crafted features from raw texts."""
    features = {}

    # 1. char_count — total character count
    features["char_count"] = texts.str.len()

    # 2. word_count — total word count
    words = texts.str.split()
    features["word_count"] = words.str.len()

    # 3. avg_word_len — average word length
    features["avg_word_len"] = (
        features["char_count"] / features["word_count"].replace(0, 1)
    )

    # 4. sentence_count — approximate sentence count
    features["sentence_count"] = texts.apply(
        lambda t: len(re.split(r"[.!?]+", t.strip())) - 1 if t.strip() else 0
    )
    features["sentence_count"] = features["sentence_count"].clip(lower=1)

    # 5. avg_sentence_len — average sentence length in words
    features["avg_sentence_len"] = (
        features["word_count"] / features["sentence_count"]
    )

    # 6. punctuation_ratio — fraction of characters that are punctuation
    features["punctuation_ratio"] = texts.apply(
        lambda t: sum(c in string.punctuation for c in t) / max(len(t), 1)
    )

    # 7. comma_rate — commas per word
    features["comma_rate"] = texts.str.count(",") / features["word_count"].replace(0, 1)

    # 8. unique_word_ratio — type-token ratio (lexical diversity)
    features["unique_word_ratio"] = words.apply(
        lambda w: len(set(w_i.lower() for w_i in w)) / max(len(w), 1)
        if isinstance(w, list) else 0
    )

    # 9. function_word_ratio — fraction of words that are function words
    features["function_word_ratio"] = words.apply(
        lambda w: sum(1 for tok in w if tok.lower() in FUNCTION_WORDS) / max(len(w), 1)
        if isinstance(w, list) else 0
    )

    # 10. hedging_word_count — count of hedging/uncertainty words
    lower_texts = texts.str.lower()
    features["hedging_word_count"] = lower_texts.apply(
        lambda t: sum(1 for w in t.split() if w in HEDGING_WORDS)
    )

    # 11. transition_phrase_count — count of common transition phrases
    features["transition_phrase_count"] = lower_texts.apply(
        lambda t: sum(1 for phrase in TRANSITION_PHRASES if phrase in t)
    )

    # 12. paragraph_count — number of paragraphs (double newlines)
    features["paragraph_count"] = texts.apply(
        lambda t: len(re.split(r"\n\s*\n", t.strip())) if t.strip() else 1
    )

    # 13. stopword_ratio — fraction of words that are common stopwords
    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
        "to", "for", "of", "and", "or", "but", "not", "with", "this",
        "that", "it", "be", "as", "by", "from",
    }
    features["stopword_ratio"] = words.apply(
        lambda w: sum(1 for tok in w if tok.lower() in STOPWORDS) / max(len(w), 1)
        if isinstance(w, list) else 0
    )

    # 14. capital_ratio — fraction of alphabetic characters that are uppercase
    features["capital_ratio"] = texts.apply(
        lambda t: sum(1 for c in t if c.isupper()) /
        max(sum(1 for c in t if c.isalpha()), 1)
    )

    # 15. digit_ratio — fraction of characters that are digits
    features["digit_ratio"] = texts.apply(
        lambda t: sum(c.isdigit() for c in t) / max(len(t), 1)
    )

    return pd.DataFrame(features)


FEATURE_DESCRIPTIONS = {
    "char_count": (
        "Total character count. AI polishing tends to standardize text length, "
        "potentially making texts more concise or more elaborate."
    ),
    "word_count": (
        "Total word count. AI-polished texts may adjust verbosity for clarity."
    ),
    "avg_word_len": (
        "Average word length in characters. AI polishing may favor more precise, "
        "sometimes longer vocabulary."
    ),
    "sentence_count": (
        "Number of sentences. AI editing may restructure text into more or fewer "
        "sentences for readability."
    ),
    "avg_sentence_len": (
        "Average sentence length in words. AI tends to produce sentences of more "
        "uniform, moderate length."
    ),
    "punctuation_ratio": (
        "Fraction of characters that are punctuation. AI polishing can regularize "
        "punctuation usage."
    ),
    "comma_rate": (
        "Commas per word. AI-generated refinements often insert or remove commas "
        "for grammatical correctness."
    ),
    "unique_word_ratio": (
        "Type-token ratio (lexical diversity). AI polishing may increase or "
        "decrease vocabulary diversity depending on the editing style."
    ),
    "function_word_ratio": (
        "Fraction of function words (articles, prepositions, conjunctions). "
        "AI-polished text often shifts function word usage patterns."
    ),
    "hedging_word_count": (
        "Count of hedging/uncertainty words (perhaps, possibly, etc.). "
        "AI polishing may add or remove hedging depending on the target tone."
    ),
    "transition_phrase_count": (
        "Count of transition phrases (however, furthermore, etc.). AI tends to "
        "insert transitions to improve text flow and coherence."
    ),
    "paragraph_count": (
        "Number of paragraphs. AI polishing can restructure text into more "
        "organized paragraph breaks."
    ),
    "stopword_ratio": (
        "Fraction of common stopwords. Differences in stopword usage can signal "
        "AI editing patterns."
    ),
    "capital_ratio": (
        "Fraction of alphabetic characters that are uppercase. AI polishing may "
        "standardize capitalization."
    ),
    "digit_ratio": (
        "Fraction of characters that are digits. AI polishing may handle numerical "
        "content differently from raw human text."
    ),
}


def run_engineered_features(X_train_text, y_train, X_test_text, y_test):
    print_header("4. Engineered Features + LR  (15 features)")

    print("\nFeature definitions:")
    for i, (name, desc) in enumerate(FEATURE_DESCRIPTIONS.items(), 1):
        print(f"  {i:2d}. {name}: {desc}")

    X_tr_feat = extract_features(X_train_text)
    X_te_feat = extract_features(X_test_text)

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_feat)
    X_te_scaled = scaler.transform(X_te_feat)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_tr_scaled, y_train)
    preds = lr.predict(X_te_scaled)

    macro = evaluate("Engineered Features (15) + LR", y_test, preds)

    # Feature importance via LR coefficients
    coefs = pd.Series(lr.coef_[0], index=X_tr_feat.columns)
    coefs_abs = coefs.abs().sort_values(ascending=False)
    print("\nFeature importance (absolute LR coefficient, descending):")
    for feat_name, val in coefs_abs.items():
        sign = "+" if coefs[feat_name] > 0 else "-"
        print(f"  {feat_name:30s}  |coef| = {val:.4f}  ({sign})")

    # Ablation study: remove one feature at a time
    print("\nAblation study — macro-F1 when each feature is removed:")
    all_features = list(X_tr_feat.columns)
    for feat in all_features:
        remaining = [f for f in all_features if f != feat]
        sc_ab = StandardScaler()
        X_tr_ab = sc_ab.fit_transform(X_tr_feat[remaining])
        X_te_ab = sc_ab.transform(X_te_feat[remaining])
        lr_ab = LogisticRegression(max_iter=1000, random_state=42)
        lr_ab.fit(X_tr_ab, y_train)
        p_ab = lr_ab.predict(X_te_ab)
        m_ab = f1_score(y_test, p_ab, average="macro")
        delta = m_ab - macro
        print(f"  Without {feat:30s}: {m_ab:.4f}  (Δ = {delta:+.4f})")

    return preds, macro


# =========================================================================
# MAIN
# =========================================================================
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

    # 1. Baseline
    p1, m1 = run_baseline(X_train, y_train, X_test, y_test)
    results["CountBoW + MultinomialNB (baseline)"] = m1

    # 2. BoW + LR  and  TF-IDF + LR
    p2a, m2a, p2b, m2b = run_bow_tfidf_lr(X_train, y_train, X_test, y_test)
    results["Count-based BoW + LR"] = m2a
    results["TF-IDF + LR"] = m2b

    # 3. Word2Vec + LR
    p3, m3 = run_word2vec_lr(X_train, y_train, X_test, y_test)
    results["Word2Vec + LR"] = m3

    # 4. Engineered Features + LR
    p4, m4 = run_engineered_features(X_train, y_train, X_test, y_test)
    results["Engineered Features (15) + LR"] = m4

    # Summary comparison table
    print_header("SUMMARY — Challenge A: All Models")
    print(f"\n{'Model':<45s} {'Macro-F1':>10s}")
    print("-" * 57)
    for name, score in results.items():
        marker = " ★" if score == max(results.values()) else ""
        print(f"  {name:<43s} {score:>8.4f}{marker}")
    print("-" * 57)

    # Pick the best model for predictions_A.csv
    best_name = max(results, key=results.get)
    best_preds_map = {
        "CountBoW + MultinomialNB (baseline)": p1,
        "Count-based BoW + LR": p2a,
        "TF-IDF + LR": p2b,
        "Word2Vec + LR": p3,
        "Engineered Features (15) + LR": p4,
    }
    best_preds = best_preds_map[best_name]
    print(f"\nBest model: {best_name}")

    # Save predictions_A.csv
    pred_df = pd.DataFrame({"id": test_df["id"], "label": best_preds})
    pred_path = os.path.join(OUTPUT_DIR, "predictions_A.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"Predictions saved to {pred_path}")

    # Error analysis — 5 misclassified examples
    print_header("Error Analysis — 5 Misclassified Examples")
    misclassified = test_df[best_preds != y_test].copy()
    misclassified["predicted"] = best_preds[best_preds != y_test]
    sample = misclassified.head(5)
    for i, (_, row) in enumerate(sample.iterrows(), 1):
        snippet = row["text"][:200].replace("\n", " ")
        print(f"\n  Example {i}:")
        print(f"    ID:        {row['id']}")
        print(f"    True:      {row['label']}")
        print(f"    Predicted: {row['predicted']}")
        print(f"    Text:      {snippet}...")

    print(f"\n  Total misclassified: {len(misclassified)} / {len(test_df)}")


if __name__ == "__main__":
    main()
