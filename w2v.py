"""
Word2Vec + Logistic Regression 
"""

import numpy as np
import pandas as pd
import os
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
import nltk
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Load the train and test CSV files for challenge A, B or C
def load_challenge(name):
    train = pd.read_csv(os.path.join(BASE_DIR, "data", name, "train.csv"))
    test = pd.read_csv(os.path.join(BASE_DIR, "data", name, "test.csv"))
    return train, test

# Split a text into words (tokens) and make them lowercase
def tokenize(text):
    tokens=word_tokenize(text)
    tokens=[t.lower() for t in tokens]
    return tokens

# Model: Word2Vec text representation + Logistic Regression classifier
class Word2VecLR:
    # Store the Word2Vec settings - the models are created later in fit()
    def __init__(self, vector_size=100, window=5, min_count=5, sg=0, seed=SEED, workers=1):
        self.vector_size=vector_size
        self.window=window
        self.min_count=min_count
        self.sg=sg
        self.w2v=None
        self.clf=None
        self.seed=seed
        self.workers=workers
    
    # Turn one tokenized text into one vector (average of its word vectors)
    def _doc_vector(self, tokens):
        document_vectors = []
        for t in tokens: 
            if t in self.w2v.wv:
                document_vectors.append(self.w2v.wv[t])

        if len(document_vectors)==0 :
            return np.zeros(self.vector_size)

        return np.mean(document_vectors, axis=0)

    # Turn a list of raw texts into a matrix (one vector per text)
    def _transform(self, texts):
        vectors = [self._doc_vector(tokenize(t)) for t in texts]
        return np.array(vectors)

    # Train Word2Vec on the training texts, then train Logistic Regression
    def fit(self, texts, labels):
        tokenized_texts = [tokenize(t) for t in texts]
        self.w2v = Word2Vec(sentences=tokenized_texts, vector_size=self.vector_size, window=self.window, min_count=self.min_count, sg=self.sg, seed=self.seed, workers=self.workers)
        X = self._transform(texts)
        self.clf = LogisticRegression(random_state=self.seed, max_iter=1000)
        self.clf.fit(X, labels)

    # Predict labels (0/1) for new raw texts, using the trained models
    def predict(self, texts):
        X = self._transform(texts)
        return self.clf.predict(X)


# Print the classification report and return the macro-F1 score
def evaluate(y_true, y_pred, title=""):
    print(f"Evaluation: {title}")
    print(classification_report(y_true, y_pred))
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Macro F1 score: {f1:.4f}")
    return f1

# Train and evaluate the model with different Word2Vec settings
def run_experiments(name):
    train, test = load_challenge(name)
    configs = [
        {},                     # default
        {"vector_size": 300},   # larger vector size
        { "window": 10},        # larger window
        {"sg": 1},              # skip-gram instead of CBOW
        {"min_count": 2},       # keep words that appear at least 2 times
    ]
    results = []
    for config in configs:
        model = Word2VecLR(**config)
        model.fit(train["text"], train["label"])
        y_pred = model.predict(test["text"])
        f1 = evaluate(test["label"], y_pred, title=f"{name} - {config}")
        results.append({"challenge": name, "config": str(config), "macro_f1": f1})
    return pd.DataFrame(results)

# Train the final model (vector_size=300), evaluate it and show its errors
def run_final(name):
    train, test = load_challenge(name)
    model = Word2VecLR(vector_size=300)
    model.fit(train["text"], train["label"])
    y_pred = model.predict(test["text"])
    f1 = evaluate(test["label"], y_pred, title=f"{name} - final model")
    show_errors(test, y_pred, name, n=5)
    return pd.DataFrame([{"challenge": name, "config": "vector_size=300", "macro_f1": f1}])


# Print n wrong predictions per class and save all errors to a CSV file
def show_errors(test, y_pred, name, n=5):
    errors = test[test["label"] != y_pred].copy()
    errors["predicted"] = y_pred[errors.index]
    errors["num_words"] = errors["text"].str.split().str.len()

    errors.to_csv(os.path.join(OUTPUT_DIR, f"w2v_errors_{name}.csv"), index=False)
    print(f"Challenge {name}: {len(errors)} errors in total")

    for true_label in [0, 1]:
        subset = errors[errors["label"] == true_label]
        print(f"\n=== True label {true_label}: {len(subset)} errors, showing {n} ===")
        for i, row in subset.head(n).iterrows():
            print(f"Words: {row['num_words']}")
            print(f"True label: {row['label']}, Predicted label: {row['predicted']}")
            print(f"Text: {row['text'][:500]}")
            print("-" * 50)


# Set to True to reproduce the Word2Vec experiments, False to run the final model
RUN_EXPERIMENTS = False
if __name__ == "__main__":
    if RUN_EXPERIMENTS:
        all_results = []
        for name in ["A", "B", "C"]:
            results = run_experiments(name)
            all_results.append(results)
            results.to_csv(os.path.join(OUTPUT_DIR, f"w2v_experiments_{name}.csv"), index=False)
        all_results_df = pd.concat(all_results, ignore_index=True)
        all_results_df.to_csv(os.path.join(OUTPUT_DIR, "w2v_experiments_all.csv"), index=False)
        print(all_results_df)
    else:
        for name in ["A", "B", "C"]:
            results = run_final(name)
            results.to_csv(os.path.join(OUTPUT_DIR, f"w2v_final_{name}.csv"), index=False)
            print(results)