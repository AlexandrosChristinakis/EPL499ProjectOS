"""
EPL499 Group Project - Member 3
Engineered (stylometric) features + Logistic Regression.

The model accepts RAW texts:  model.fit(texts, y)  /  model.predict(texts) -> 0/1
All feature extraction happens inside the sklearn Pipeline, so the
StandardScaler and the classifier are fitted ONLY on the training set.
"""

import math
import re
from collections import OrderedDict

import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from wordfreq import zipf_frequency
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier


# ----------------------------------------------------------------------
# Resources (same NLTK resources as in the labs)
# ----------------------------------------------------------------------
def _ensure_nltk():
    for res, name in [('tokenizers/punkt_tab', 'punkt_tab'),
                      ('corpora/stopwords', 'stopwords'),
                      ('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng')]:
        try:
            nltk.data.find(res)
        except LookupError:
            nltk.download(name, quiet=True)


_ensure_nltk()
STOP_WORDS = set(stopwords.words('english'))
RARE_ZIPF = 1.5   # zipf frequency < 1.5  ~ fewer than ~3 occurrences per 100M words

# Words that LLMs over-use (chosen BEFORE looking at the data, from common
# knowledge of "AI style"; NOT learned from the training set).
AI_MARKERS = {
    'furthermore', 'moreover', 'additionally', 'overall', 'crucial', 'essential',
    'significant', 'significantly', 'notably', 'ensure', 'ensuring', 'enhance',
    'enhancing', 'various', 'comprehensive', 'utilize', 'foster', 'delve',
    'vital', 'ultimately', 'consequently', 'highlight', 'highlights', 'robust',
    'seamless', 'thus', 'therefore', 'pivotal', 'landscape', 'intricate',
}

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
CONTRACTION_RE = re.compile(r"\b[A-Za-z]+'(?:t|re|s|ll|ve|m|d)\b", re.IGNORECASE)
LOWER_I_RE = re.compile(r"(?<![A-Za-z'])i(?![A-Za-z'])")   # standalone lowercase "i"
PUNCT_CHARS = set('.,;:!?-—–()[]"\'…')

POS_MAX_CHARS = 3000   # POS tagging only on the first 3000 chars (speed)


# ----------------------------------------------------------------------
# Feature definitions: name -> (group, short description)
# ----------------------------------------------------------------------
FEATURES = OrderedDict([
    # --- Length -------------------------------------------------------
    ('log_n_chars',          ('length',      'log(1 + number of characters)')),
    ('log_n_words',          ('length',      'log(1 + number of word tokens)')),
    ('avg_word_len',         ('length',      'mean characters per word')),
    ('avg_sent_len',         ('length',      'mean words per sentence')),
    ('cv_sent_len',          ('length',      'std / mean of words per sentence (burstiness)')),
    # --- Vocabulary ---------------------------------------------------
    ('ttr_100',              ('vocabulary',  'unique / total words in the first 100 words')),
    ('stopword_ratio',       ('vocabulary',  'stopwords / words')),
    ('long_word_ratio',      ('vocabulary',  'words with >= 7 letters / words')),
    ('rare_word_ratio',      ('vocabulary',  'lowercase words with wordfreq zipf < 1.5 / lowercase words (typos, rare jargon)')),
    # --- Punctuation --------------------------------------------------
    ('punct_ratio',          ('punctuation', 'punctuation characters / characters')),
    ('commas_per_sent',      ('punctuation', 'commas / sentences')),
    ('excl_quest_per_sent',  ('punctuation', '(! + ?) / sentences')),
    ('complex_punct_per_sent', ('punctuation', '(; + : + dashes) / sentences')),
    ('paren_quote_per_sent', ('punctuation', '(parentheses + quotes) / sentences')),
    # --- Capitalisation -----------------------------------------------
    ('upper_ratio',          ('capitalization', 'uppercase letters / letters')),
    ('lower_i_per_100w',     ('capitalization', 'standalone lowercase "i" per 100 words')),
    ('lower_sent_start_ratio', ('capitalization', 'sentences starting with a lowercase letter / sentences')),
    # --- Structure ----------------------------------------------------
    ('lines_per_sent',       ('structure',   'non-empty lines / sentences')),
    ('digit_ratio',          ('structure',   'digits / characters')),
    # --- POS (as in LAB3 / lecture 5.1) --------------------------------
    ('adj_ratio',            ('pos',         'adjectives (JJ*) / tokens')),
    ('adv_ratio',            ('pos',         'adverbs (RB*) / tokens')),
    ('pron_ratio',           ('pos',         'pronouns (PRP, PRP$) / tokens')),
    # --- Lexicon ------------------------------------------------------
    ('ai_marker_per_100w',   ('lexicon',     'words from an "AI style" list per 100 words')),
    ('contraction_per_100w', ('lexicon',     "contractions (n't, 're, 's, ...) per 100 words")),
])
FEATURE_NAMES = list(FEATURES.keys())
FEATURE_GROUPS = {}
for _name, (_group, _) in FEATURES.items():
    FEATURE_GROUPS.setdefault(_group, []).append(_name)


def _is_rare(word):
    """Rare/unknown word (lecture 5: 'Rare / Unknown word counts'): very low
    frequency in large English corpora (wordfreq). Catches misspellings
    ('ellectoral') but also rare technical jargon."""
    return zipf_frequency(word, 'en') < RARE_ZIPF


def _safe_div(a, b):
    return a / b if b else 0.0


def extract_features(text):
    """Return a dict {feature_name: value} for ONE raw text."""
    text = str(text)
    n_chars = len(text)

    words = WORD_RE.findall(text)
    n_words = len(words)
    lower_words = [w.lower() for w in words]

    sentences = [s for s in sent_tokenize(text) if WORD_RE.search(s)]
    n_sent = max(len(sentences), 1)
    sent_lens = np.array([len(WORD_RE.findall(s)) for s in sentences]) if sentences else np.array([n_words])

    letters = [c for c in text if c.isalpha()]
    n_letters = len(letters)

    # lowercase-only words for the rare-word check (skip proper nouns / acronyms)
    lc_alpha = [w for w in words if w.islower() and "'" not in w and len(w) > 2]

    # POS tags (as in LAB3), on a prefix for speed
    pos_tokens = word_tokenize(text[:POS_MAX_CHARS])
    tags = [t for _, t in nltk.pos_tag(pos_tokens)] if pos_tokens else []
    n_tags = len(tags)

    first100 = lower_words[:100]
    lines = [l for l in text.split('\n') if l.strip()]

    f = {
        'log_n_chars': math.log1p(n_chars),
        'log_n_words': math.log1p(n_words),
        'avg_word_len': _safe_div(sum(len(w) for w in words), n_words),
        'avg_sent_len': float(sent_lens.mean()) if len(sent_lens) else 0.0,
        'cv_sent_len': _safe_div(float(sent_lens.std()), float(sent_lens.mean())) if len(sent_lens) else 0.0,

        'ttr_100': _safe_div(len(set(first100)), len(first100)),
        'stopword_ratio': _safe_div(sum(w in STOP_WORDS for w in lower_words), n_words),
        'long_word_ratio': _safe_div(sum(len(w) >= 7 for w in words), n_words),
        'rare_word_ratio': _safe_div(sum(_is_rare(w) for w in lc_alpha), len(lc_alpha)),

        'punct_ratio': _safe_div(sum(c in PUNCT_CHARS for c in text), n_chars),
        'commas_per_sent': text.count(',') / n_sent,
        'excl_quest_per_sent': (text.count('!') + text.count('?')) / n_sent,
        'complex_punct_per_sent': (text.count(';') + text.count(':') + text.count('—')
                                   + text.count('–') + text.count(' - ')) / n_sent,
        'paren_quote_per_sent': (text.count('(') + text.count('"') + text.count('“')
                                 + text.count('”')) / n_sent,

        'upper_ratio': _safe_div(sum(c.isupper() for c in letters), n_letters),
        'lower_i_per_100w': 100 * _safe_div(len(LOWER_I_RE.findall(text)), n_words),
        'lower_sent_start_ratio': _safe_div(
            sum(s.lstrip()[:1].islower() for s in sentences), len(sentences)),

        'lines_per_sent': len(lines) / n_sent,
        'digit_ratio': _safe_div(sum(c.isdigit() for c in text), n_chars),

        'adj_ratio': _safe_div(sum(t.startswith('JJ') for t in tags), n_tags),
        'adv_ratio': _safe_div(sum(t.startswith('RB') for t in tags), n_tags),
        'pron_ratio': _safe_div(sum(t in ('PRP', 'PRP$') for t in tags), n_tags),

        'ai_marker_per_100w': 100 * _safe_div(sum(w in AI_MARKERS for w in lower_words), n_words),
        'contraction_per_100w': 100 * _safe_div(len(CONTRACTION_RE.findall(text)), n_words),
    }
    return f


def extract_features_df(texts):
    """Feature matrix (DataFrame, one row per text, columns = FEATURE_NAMES)."""
    return pd.DataFrame([extract_features(t) for t in texts], columns=FEATURE_NAMES)


# ----------------------------------------------------------------------
# sklearn transformer: raw texts -> feature matrix
# ----------------------------------------------------------------------
class StyleFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Turns raw texts into the engineered features.
    `features`: list of feature names to keep (default: all). Used for ablation.
    `cache`: optional dict {text: feature_dict} to avoid recomputing (experiments only).
    """

    def __init__(self, features=None, cache=None):
        self.features = features
        self.cache = cache

    def fit(self, X, y=None):
        return self   # nothing is learned here (all features are fixed functions)

    def transform(self, X):
        cols = self.features if self.features is not None else FEATURE_NAMES
        rows = []
        for t in X:
            if self.cache is not None and t in self.cache:
                rows.append(self.cache[t])
            else:
                rows.append(extract_features(t))
        return pd.DataFrame(rows, columns=FEATURE_NAMES)[cols].to_numpy(dtype=float)


def build_model(features=None, cache=None, random_state=123):
    """
    Raw texts -> engineered features -> StandardScaler -> Logistic Regression.
    Logistic Regression = SGDClassifier(loss='log_loss') exactly as in LAB7/LAB9.
    The scaler is needed because features have very different ranges
    (e.g. log length ~7 vs ratios ~0.01) and SGD with a constant learning rate
    diverges / ignores small-range features without it.
    """
    return Pipeline([
        ('features', StyleFeatureExtractor(features=features, cache=cache)),
        ('scaler', StandardScaler()),
        ('clf', SGDClassifier(loss='log_loss', learning_rate='constant', eta0=0.01,
                              max_iter=1000, tol=1e-4, random_state=random_state)),
    ])
