"""
Challenge A: Fully human-written (0) vs Human-written -> AI-polished (1)

Can we tell the difference between a human who wrote something and a human
who wrote something and then asked ChatGPT to "make it sound better"?
Spoiler: yes, yes we can. The robots leave fingerprints everywhere.

This script implements the four required approaches for Challenge A:
  1. Count-based BoW + Multinomial Naive Bayes  (the humble baseline)
  2. Count-based BoW + LR  and  TF-IDF + LR    (the responsible adults)
  3. Word2Vec + LR                               (the semantic thinker)
  4. 10+ engineered features + LR                (the detective)

Each model reports classification_report and macro-F1 on the validation set.
All fitting is done on train.csv only, because we're not cheaters.

Author: Alex
Fuel: coffee, panic, and an unreasonable number of Stack Overflow tabs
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

# shhhh sklearn, I know what I'm doing (mostly)
warnings.filterwarnings("ignore")

# --- Paths setup ---
# If these break, you probably moved the folder again Alex
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "A")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    """Load train and test CSVs. If this crashes, the data folder is empty.
    Go extract datasets.zip first, future Alex."""
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    return train, test


def print_header(title: str):
    """Makes things look fancy in the terminal. Presentation is everything."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def evaluate(name: str, y_true, y_pred):
    """Print the classification report and return macro-F1.
    The moment of truth. No pressure."""
    print(f"\n--- {name} ---")
    print(classification_report(y_true, y_pred, digits=4))
    macro = f1_score(y_true, y_pred, average="macro")
    print(f"Macro-F1: {macro:.4f}")
    return macro


# =========================================================================
# 1. BASELINE: Count-based BoW + Multinomial Naive Bayes
#    The "I did the bare minimum and it still kinda works" approach
# =========================================================================
def run_baseline(X_train, y_train, X_test, y_test):
    """Baseline model: just count words and throw Naive Bayes at them.
    It's called naive for a reason, but hey, it gets ~75%. Not bad for
    a model that assumes every word is independent (they're not, but ok)."""
    print_header("1. Baseline -- Count-based BoW + MultinomialNB")

    # count every word, keep the top 10k, ignore super rare ones
    vec = CountVectorizer(max_features=10000, min_df=5)
    X_tr = vec.fit_transform(X_train)
    X_te = vec.transform(X_test)

    # alpha=1.0 = Laplace smoothing, so we don't freak out over unseen words
    clf = MultinomialNB(alpha=1.0)
    clf.fit(X_tr, y_train)
    preds = clf.predict(X_te)

    macro = evaluate("CountBoW + MultinomialNB (baseline)", y_test, preds)
    return preds, macro


# =========================================================================
# 2. Count-based BoW + LR  and  TF-IDF + LR
#    Upgrading from "naive" to "logistically reasonable"
# =========================================================================
def run_bow_tfidf_lr(X_train, y_train, X_test, y_test):
    """Two Logistic Regression models walk into a bar...
    One counts words (BoW), the other weighs them by importance (TF-IDF).
    TF-IDF usually wins because it realizes that 'the' appearing 500 times
    isn't exactly groundbreaking information."""
    print_header("2. Count-based BoW + LR  &  TF-IDF + LR")

    # --- Round 1: plain word counts + Logistic Regression ---
    # same vectorizer settings as the baseline, fair comparison
    count_vec = CountVectorizer(max_features=10000, min_df=5)
    X_tr_bow = count_vec.fit_transform(X_train)
    X_te_bow = count_vec.transform(X_test)

    # max_iter=1000 because sometimes LR needs extra time to think
    lr_bow = LogisticRegression(max_iter=1000, random_state=42)
    lr_bow.fit(X_tr_bow, y_train)
    preds_bow = lr_bow.predict(X_te_bow)
    m1 = evaluate("Count-based BoW + LR", y_test, preds_bow)

    # --- Round 2: TF-IDF + Logistic Regression ---
    # TF-IDF = "how important is this word REALLY?"
    # rare words get boosted, common words get humbled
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
#    Teaching words that "king" - "man" + "woman" = "queen" and hoping
#    that helps us detect AI polishing somehow
# =========================================================================
def tokenize_simple(text: str) -> list[str]:
    """World's laziest tokenizer: lowercase + split on spaces.
    NLTK would be fancier but this gets the job done."""
    return text.lower().split()


def doc_vector(tokens, model, dim):
    """Average all word vectors in a document to get one vector.
    Yes, we're averaging. Yes, it loses information.
    No, I don't have a better idea that doesn't involve transformers."""
    vecs = [model.wv[w] for w in tokens if w in model.wv]
    if vecs:
        return np.mean(vecs, axis=0)
    # if no words found in vocab, return zeros and pray
    return np.zeros(dim)


def run_word2vec_lr(X_train, y_train, X_test, y_test):
    """Word2Vec learns word embeddings from our training data, then we
    average them per document and feed that to LR. It's like asking
    someone to summarize a book by averaging all the pages together.
    Surprisingly, it works... just not as well as counting paragraphs."""
    print_header("3. Word2Vec + LR")

    # tokenize everything
    train_tokens = [tokenize_simple(t) for t in X_train]
    test_tokens = [tokenize_simple(t) for t in X_test]

    # train Word2Vec on our corpus
    # 100 dimensions because more would be overkill for this dataset
    dim = 100
    w2v = Word2Vec(
        sentences=train_tokens,
        vector_size=dim,
        window=5,          # look 5 words left and right for context
        min_count=5,        # ignore super rare words
        workers=4,          # use 4 CPU cores, go brrrr
        seed=42,            # the answer to life, the universe, and reproducibility
        epochs=10,          # 10 passes over the data
    )

    # turn each document into a single 100-dim vector
    X_tr_w2v = np.array([doc_vector(tok, w2v, dim) for tok in train_tokens])
    X_te_w2v = np.array([doc_vector(tok, w2v, dim) for tok in test_tokens])

    # scale features because LR is sensitive about these things
    scaler = StandardScaler()
    X_tr_w2v = scaler.fit_transform(X_tr_w2v)
    X_te_w2v = scaler.transform(X_te_w2v)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_tr_w2v, y_train)
    preds = lr.predict(X_te_w2v)

    macro = evaluate("Word2Vec + LR", y_test, preds)
    return preds, macro


# =========================================================================
# 4. Engineered Features + LR  (>= 10 features)
#    The "I actually thought about what makes AI text different" approach.
#    This one's my favorite. We're basically playing detective.
# =========================================================================

# Words that do grammar stuff but carry zero meaning.
# If you removed these from a sentence you'd still get the point.
# "the cat sat on the mat" -> "cat sat mat" -> yeah same thing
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

# Words people use when they're not 100% sure about something.
# AI LOVES adding these to sound "balanced" and "nuanced"
HEDGING_WORDS = {
    "perhaps", "maybe", "possibly", "probably", "likely", "seemingly",
    "apparently", "suggest", "suggests", "suggested", "indicate",
    "indicates", "indicated", "might", "could", "may", "seem", "seems",
    "appeared", "appear", "appears", "somewhat", "relatively",
    "fairly", "rather", "quite", "slightly",
}

# The classic "I need to connect these paragraphs" phrases.
# AI sprinkles these everywhere like seasoning
TRANSITION_PHRASES = [
    "in addition", "on the other hand", "for example", "for instance",
    "in contrast", "as a result", "in conclusion", "furthermore",
    "moreover", "however", "nevertheless", "consequently", "therefore",
    "in particular", "in other words", "that is to say", "to summarize",
    "it is important to note", "it is worth noting",
    "overall", "ultimately", "significantly", "notably",
]


def extract_features(texts: pd.Series) -> pd.DataFrame:
    """Extract 15 hand-crafted features from raw texts.
    Each one is basically us asking: 'What would a robot do differently?'
    Turns out: A LOT. Especially with paragraphs."""
    features = {}

    # 1. char_count -- how long is this thing?
    # AI polished texts tend to be suspiciously well-organized length-wise
    features["char_count"] = texts.str.len()

    # 2. word_count -- same energy as char_count but in words
    words = texts.str.split()
    features["word_count"] = words.str.len()

    # 3. avg_word_len -- are we using fancy long words?
    # AI might swap "big" for "substantial" because it's extra like that
    features["avg_word_len"] = (
        features["char_count"] / features["word_count"].replace(0, 1)
    )

    # 4. sentence_count -- how many sentences did they use?
    # splitting on .!? is rough but good enough
    features["sentence_count"] = texts.apply(
        lambda t: len(re.split(r"[.!?]+", t.strip())) - 1 if t.strip() else 0
    )
    features["sentence_count"] = features["sentence_count"].clip(lower=1)

    # 5. avg_sentence_len -- AI loves medium-length sentences
    # humans write chaotic 3-word fragments AND 50-word run-ons
    features["avg_sentence_len"] = (
        features["word_count"] / features["sentence_count"]
    )

    # 6. punctuation_ratio -- how much punctuation per character?
    # AI tends to clean up excessive punctuation (goodbye !!!! and ....)
    features["punctuation_ratio"] = texts.apply(
        lambda t: sum(c in string.punctuation for c in t) / max(len(t), 1)
    )

    # 7. comma_rate -- commas per word
    # the Oxford comma debate: humans fight about it, AI just adds them
    features["comma_rate"] = texts.str.count(",") / features["word_count"].replace(0, 1)

    # 8. unique_word_ratio -- type-token ratio aka "vocabulary flex"
    # high = diverse vocabulary, low = repeating yourself
    features["unique_word_ratio"] = words.apply(
        lambda w: len(set(w_i.lower() for w_i in w)) / max(len(w), 1)
        if isinstance(w, list) else 0
    )

    # 9. function_word_ratio -- how much of the text is grammar glue?
    # AI polishing subtly shifts these patterns
    features["function_word_ratio"] = words.apply(
        lambda w: sum(1 for tok in w if tok.lower() in FUNCTION_WORDS) / max(len(w), 1)
        if isinstance(w, list) else 0
    )

    # 10. hedging_word_count -- "perhaps", "possibly", "it seems"
    # AI hedges like a politician at a press conference
    lower_texts = texts.str.lower()
    features["hedging_word_count"] = lower_texts.apply(
        lambda t: sum(1 for w in t.split() if w in HEDGING_WORDS)
    )

    # 11. transition_phrase_count -- "furthermore", "moreover", "in addition"
    # if your essay sounds like a TED talk, AI probably touched it
    features["transition_phrase_count"] = lower_texts.apply(
        lambda t: sum(1 for phrase in TRANSITION_PHRASES if phrase in t)
    )

    # 12. paragraph_count -- THE GOAT FEATURE
    # AI restructures text into neat little paragraphs like a perfectionist
    # removing this single feature drops F1 by 10.7pp. absolute unit.
    features["paragraph_count"] = texts.apply(
        lambda t: len(re.split(r"\n\s*\n", t.strip())) if t.strip() else 1
    )

    # 13. stopword_ratio -- "the", "a", "is", "in" etc.
    # boring words that hold sentences together
    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
        "to", "for", "of", "and", "or", "but", "not", "with", "this",
        "that", "it", "be", "as", "by", "from",
    }
    features["stopword_ratio"] = words.apply(
        lambda w: sum(1 for tok in w if tok.lower() in STOPWORDS) / max(len(w), 1)
        if isinstance(w, list) else 0
    )

    # 14. capital_ratio -- FRACTION OF CAPS
    # humans sometimes YELL in text, AI... not so much
    features["capital_ratio"] = texts.apply(
        lambda t: sum(1 for c in t if c.isupper()) /
        max(sum(1 for c in t if c.isalpha()), 1)
    )

    # 15. digit_ratio -- how many numbers are in here?
    # scientific texts have lots, essays not so much
    features["digit_ratio"] = texts.apply(
        lambda t: sum(c.isdigit() for c in t) / max(len(t), 1)
    )

    return pd.DataFrame(features)


# Descriptions for the report - explaining why each feature matters
# (or at least why we thought it would matter before running experiments)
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
    """The feature engineering approach. We hand-craft 15 features that
    capture stylistic differences between human and AI-polished text.
    This is where the real detective work happens.
    Plot twist: paragraph_count carries the entire team on its back."""
    print_header("4. Engineered Features + LR  (15 features)")

    # print what each feature does (for the report and our sanity)
    print("\nFeature definitions:")
    for i, (name, desc) in enumerate(FEATURE_DESCRIPTIONS.items(), 1):
        print(f"  {i:2d}. {name}: {desc}")

    # extract features from raw text
    X_tr_feat = extract_features(X_train_text)
    X_te_feat = extract_features(X_test_text)

    # scale everything so LR doesn't get confused by different magnitudes
    # (char_count is in thousands, ratios are 0-1, that's not fair to LR)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_feat)
    X_te_scaled = scaler.transform(X_te_feat)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_tr_scaled, y_train)
    preds = lr.predict(X_te_scaled)

    macro = evaluate("Engineered Features (15) + LR", y_test, preds)

    # --- Feature importance: which features actually pull their weight? ---
    coefs = pd.Series(lr.coef_[0], index=X_tr_feat.columns)
    coefs_abs = coefs.abs().sort_values(ascending=False)
    print("\nFeature importance (absolute LR coefficient, descending):")
    for feat_name, val in coefs_abs.items():
        sign = "+" if coefs[feat_name] > 0 else "-"
        print(f"  {feat_name:30s}  |coef| = {val:.4f}  ({sign})")

    # --- Ablation study: what happens when we yeet each feature? ---
    # remove one feature at a time and see how much the model suffers
    print("\nAblation study -- macro-F1 when each feature is removed:")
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
        print(f"  Without {feat:30s}: {m_ab:.4f}  (delta = {delta:+.4f})")

    return preds, macro


# =========================================================================
# MAIN -- where the magic happens (and by magic I mean 5 minutes of
# watching a progress bar while questioning my life choices)
# =========================================================================
def main():
    # load the data, let's see what we're working with
    print("Loading Challenge A data ...")
    train_df, test_df = load_data()
    print(f"  Train: {len(train_df)} rows  ({train_df['label'].value_counts().to_dict()})")
    print(f"  Test:  {len(test_df)} rows  ({test_df['label'].value_counts().to_dict()})")

    X_train = train_df["text"]
    y_train = train_df["label"]
    X_test = test_df["text"]
    y_test = test_df["label"]

    # dictionary to store results, like a scoreboard
    results = {}

    # 1. Baseline -- the "are you smarter than a Naive Bayes?" test
    p1, m1 = run_baseline(X_train, y_train, X_test, y_test)
    results["CountBoW + MultinomialNB (baseline)"] = m1

    # 2. BoW + LR and TF-IDF + LR -- the grown-up classifiers
    p2a, m2a, p2b, m2b = run_bow_tfidf_lr(X_train, y_train, X_test, y_test)
    results["Count-based BoW + LR"] = m2a
    results["TF-IDF + LR"] = m2b

    # 3. Word2Vec + LR -- words have meaning, who knew
    p3, m3 = run_word2vec_lr(X_train, y_train, X_test, y_test)
    results["Word2Vec + LR"] = m3

    # 4. Engineered Features + LR -- my personal masterpiece
    p4, m4 = run_engineered_features(X_train, y_train, X_test, y_test)
    results["Engineered Features (15) + LR"] = m4

    # --- THE FINAL SCOREBOARD ---
    print_header("SUMMARY -- Challenge A: All Models")
    print(f"\n{'Model':<45s} {'Macro-F1':>10s}")
    print("-" * 57)
    for name, score in results.items():
        marker = " <-- WINNER" if score == max(results.values()) else ""
        print(f"  {name:<43s} {score:>8.4f}{marker}")
    print("-" * 57)

    # pick the champion for our predictions file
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

    # save predictions_A.csv -- the deliverable that matters
    pred_df = pd.DataFrame({"id": test_df["id"], "label": best_preds})
    pred_path = os.path.join(OUTPUT_DIR, "predictions_A.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"Predictions saved to {pred_path}")

    # --- Error Analysis ---
    # let's look at where our best model messed up and try not to cry
    print_header("Error Analysis -- 5 Misclassified Examples")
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
    print(f"  Accuracy: {1 - len(misclassified)/len(test_df):.1%} -- not perfect but we tried")
    print("\n  Alex out. mic drop.")


if __name__ == "__main__":
    main()
