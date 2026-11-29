# EPL499 Group Project — Human-AI Text Classification: 3 Binary Challenges

**Team:** No-name

| Member | Responsibility |
| --- | --- | --- |
| Αλέξανδρος Χριστινάκης | Member 1 — BoW + NB baseline, Count BoW + LR, TF-IDF + LR |
| Αναστασία Ιωάννου | Member 2 — Word2Vec + LR, controlled comparison |
| Μηνάς Καραγιώργης | Member 3 — engineered features + LR, contribution analysis |

The project compares text representations and classifiers on three binary
challenges built from PAN 2025 Subtask 2:

| Challenge | Label 0 | Label 1 |
| --- | --- | --- |
| A | Fully human-written | Human-written → AI-polished |
| B | Fully human-written | AI-written → machine-humanized |
| C | Human-written → AI-polished | AI-written → machine-humanized |

`train.csv` is used for training. The labelled `test.csv` is the validation
set for evaluation and model selection. All representations and classifiers
are fitted on `train.csv` only.

## Setup

The datasets are not included. Extract the official `datasets.zip` into the
project root so that the files are at:

```
data/A/train.csv   data/A/test.csv
data/B/train.csv   data/B/test.csv
data/C/train.csv   data/C/test.csv
```

From the project root on Windows, with Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux use `python3.13 -m venv .venv` and `.venv/bin/python` in place
of the Windows interpreter path. Missing NLTK resources are downloaded
automatically by the scripts that need them.

## How to run

Each script reads the data from `data/` and writes its results to `outputs/`.

```powershell
.\.venv\Scripts\python.exe challenge_a.py      # Member 1, challenge A
.\.venv\Scripts\python.exe bow_tfidf_bc.py     # Member 1, challenges B and C
.\.venv\Scripts\python.exe w2v.py              # Member 2, challenges A, B, C
.\.venv\Scripts\python.exe run_features.py     # Member 3, challenges A, B, C
```

## Results (macro-F1 on test.csv)

| Model | A | B | C | Mean |
| --- | --- | --- | --- | --- |
| Count BoW + MultinomialNB (baseline) | 0.751 | 0.798 | 0.786 | 0.778 |
| Count BoW + LR | 0.843 | 0.963 | 0.864 | 0.890 |
| TF-IDF + LR | 0.856 | 0.953 | 0.866 | 0.892 |
| Word2Vec (`vector_size=300`) + LR | 0.824 | 0.946 | 0.833 | 0.868 |
| 24 engineered features + LR | 0.877 | 0.906 | 0.671 | 0.818 |

The submitted `outputs/predictions_A.csv`, `predictions_B.csv` and
`predictions_C.csv` contain exactly the columns `id,label` for `test.csv`.

## Member 1 — BoW baseline, Count BoW + LR, TF-IDF + LR

| Path | Purpose |
| --- | --- |
| `challenge_a.py` | Challenge A: `CountVectorizer(max_features=10000, min_df=5)` + `MultinomialNB(alpha=1.0)` (baseline, no extra preprocessing), Count BoW + LR and TF-IDF + LR (same vectorizer settings, `LogisticRegression(max_iter=1000, random_state=42)`). |
| `bow_tfidf_bc.py` | The same Count BoW + LR and TF-IDF + LR pipelines for challenges B and C. |
| `outputs/scores_<X>.json` | Macro-F1 of each model per challenge. |
| `outputs/predictions_<X>.csv` | Predictions (`id,label`) of the best model of each script for `test.csv`. |

## Member 2 — Word2Vec + Logistic Regression (A, B, C)

| Path | Purpose |
| --- | --- |
| `w2v.py` | `Word2VecLR` class: tokenization (NLTK `word_tokenize` + lowercase) → Word2Vec trained on `train.csv` only → each text = average of its word vectors (zero vector if no known word) → `LogisticRegression`. Raw texts in: `model.fit(texts, y)`, `model.predict(texts)` → 0/1. |
| `outputs/w2v_final_<X>.csv` | Macro-F1 of the final model (`vector_size=300`) on `test.csv`. |
| `outputs/w2v_errors_<X>.csv` | All misclassified test texts, with predicted label and number of words. |
| `outputs/w2v_experiments_<X>.csv`, `outputs/w2v_experiments_all.csv` | Controlled comparison of Word2Vec settings (one parameter changed at a time). |

- `RUN_EXPERIMENTS = False` (default, set just above `if __name__ == "__main__":` in `w2v.py`): trains and evaluates the final model (`vector_size=300`) on A, B, C and exports its errors.
- `RUN_EXPERIMENTS = True`: reproduces the controlled comparison of 5 settings (default, `vector_size=300`, `window=10`, `sg=1`, `min_count=2`) on A, B, C.
- Word2Vec uses `seed=42` and `workers=1` for reproducibility.

## Member 3 — engineered features + Logistic Regression (A, B, C)

| Path | Purpose |
| --- | --- |
| `features.py` | 24 engineered features (`extract_features`), sklearn transformer `StyleFeatureExtractor`, and `build_model()` = features → `StandardScaler` → `SGDClassifier(loss='log_loss')` (Logistic Regression as in LAB7/LAB9). Raw texts in: `model.fit(texts, y)`, `model.predict(texts)` → 0/1. |
| `run_features.py` | Reproduces every Member 3 experiment for A, B, C: full model, single-feature, leave-one-out, feature groups, correlations, coefficients, error export. |
| `outputs/features_*` | Results of the last run (reports, tables, figures, `features_predictions_<X>.csv`). |
| [docs/member3-features.md](docs/member3-features.md) | Feature definitions, hypotheses, results and interpretation (Greek). |
| [docs/member3-error-analysis.md](docs/member3-error-analysis.md) | Analysis of 5 misclassified examples (Greek). |
| [docs/member3-code-review.md](docs/member3-code-review.md) | Review of `w2v.py` (Member 2): reproduced in a clean environment, findings (Greek). |
| [docs/member3-report-section.md](docs/member3-report-section.md) | Draft report section for Member 3, answer to question 3, contributions row (Greek). |

The first run computes the features of the 25,500 unique texts (≈3 min) and
caches them in `outputs/features_cache.pkl` (git-ignored); later runs take
≈1 min. Scaler and classifier are fitted on `train.csv` only.

## Other files

| Path | Purpose |
| --- | --- |
| `tools/check_data.py` | Validates the supplied CSV files of challenge A (row counts, labels, columns, unique IDs, no train/test text overlap). |
| `tests/test_check_data.py` | Tests for the input check using synthetic examples (`python -m unittest discover -s tests -v`). |
| `requirements.txt` | Package versions used by all scripts. |
