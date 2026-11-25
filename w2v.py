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
    train, test = load_challenge()
    model=Word2VecLR()
    model.fit(train["text"], train["label"])
    y_pred=model.predict(test["text"])
    evaluate(test["label"], y_pred, title=name)

# Print n test texts that the model predicted wrongly
def show_errors(test, y_pred, n=5):
    errors = test[test["label"] != y_pred]
    print(f"Showing {n} errors:")
    for i, row in errors.head(n).iterrows():
        print(f"Text: {row['text']}")
        print(f"True label: {row['label']}, Predicted label: {y_pred[i]}")
        print("-" * 50)


# Run the model on all three challenges and print the results
if __name__ == "__main__":
    for name in ["A", "B", "C"]:
        train, test = load_challenge(name)
        model=Word2VecLR()
        model.fit(train["text"], train["label"])
        y_pred=model.predict(test["text"])
        evaluate(test["label"], y_pred, title=name)
