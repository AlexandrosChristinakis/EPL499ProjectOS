"""
Member 3: engineered features + Logistic Regression, challenges A, B, C.

Usage (from the project root):
    python run_features.py                 # reads data/A, data/B, data/C
    python run_features.py --data <dir>    # another folder containing A/, B/, C/

All outputs are written to outputs/ with the prefix "features_":
    features_cache.pkl                    feature values of every text (git-ignored, speeds up re-runs)
    features_report_<X>.txt               classification_report of the full model
    features_predictions_<X>.csv          id,label for test.csv
    features_summary.csv                  macro-F1 / accuracy of all main models
    features_single_feature.csv           each feature alone
    features_leave_one_out.csv            full model minus one feature
    features_groups.csv                   only-group / without-group
    features_coefficients.csv             standardized LR weights
    features_correlations_train_<X>.csv   Pearson correlation between features (train)
    features_correlated_demo.csv          log_n_chars vs log_n_words experiment
    features_class_means.csv              mean feature value per pool of texts
    features_errors_<X>.csv               misclassified test texts (for error analysis)
    features_*.png                        figures
"""

import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, f1_score, accuracy_score

from features import (FEATURE_NAMES, FEATURE_GROUPS, FEATURES, extract_features,
                      build_model)

CHALLENGES = ['A', 'B', 'C']
SEED = 123
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE_DIR, 'outputs')
P = 'features_'   # prefix of every output file


def lr_on_matrix(class_weight=None, seed=SEED):
    """Same classifier as build_model(), but on an already-computed feature matrix."""
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', SGDClassifier(loss='log_loss', learning_rate='constant', eta0=0.01,
                              max_iter=1000, tol=1e-4, random_state=seed,
                              class_weight=class_weight)),
    ])


def evaluate(cols, Xtr, ytr, Xte, yte, cv=None):
    m = lr_on_matrix().fit(Xtr[cols], ytr)
    pred = m.predict(Xte[cols])
    res = {'test_macro_f1': f1_score(yte, pred, average='macro'),
           'test_accuracy': accuracy_score(yte, pred)}
    if cv is not None:
        s = cross_val_score(lr_on_matrix(), Xtr[cols], ytr, cv=cv, scoring='f1_macro')
        res['cv_macro_f1'] = s.mean()
        res['cv_std'] = s.std()
    return res


def main(data_dir):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    # ---------------- load ----------------
    data = {}
    for ch in CHALLENGES:
        tr = pd.read_csv(os.path.join(data_dir, ch, 'train.csv'))
        te = pd.read_csv(os.path.join(data_dir, ch, 'test.csv'))
        data[ch] = (tr, te)
        print(f'{ch}: train {tr.shape[0]} {tr.label.value_counts().to_dict()}  '
              f'test {te.shape[0]} {te.label.value_counts().to_dict()}')

    # ---------------- features (computed once per unique text) ----------------
    cache_path = os.path.join(OUT, P + 'cache.pkl')
    cache = pickle.load(open(cache_path, 'rb')) if os.path.exists(cache_path) else {}
    all_texts = pd.unique(pd.concat([d[s].text for d in data.values() for s in (0, 1)]))
    todo = [t for t in all_texts if t not in cache]
    print(f'unique texts: {len(all_texts)}, to compute: {len(todo)}')
    if todo:
        feats = Parallel(n_jobs=-1, batch_size=64)(delayed(extract_features)(t) for t in todo)
        cache.update(dict(zip(todo, feats)))
        pickle.dump(cache, open(cache_path, 'wb'))
    print(f'features ready ({time.time() - t0:.0f}s)')

    def fmat(texts):
        return pd.DataFrame([cache[t] for t in texts], columns=FEATURE_NAMES)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    summary, single, loo, groups, coefs, demo, errors_all = [], [], [], [], [], [], []

    # pools of texts (the same texts are reused across challenges)
    A_tr, B_tr = data['A'][0], data['B'][0]
    pools = {'human (A0=B0)': A_tr[A_tr.label == 0].text,
             'human->AI-polished (A1=C0)': A_tr[A_tr.label == 1].text,
             'AI->humanized (B1=C1)': B_tr[B_tr.label == 1].text}
    class_means = pd.DataFrame({k: fmat(v).mean() for k, v in pools.items()})
    class_means.to_csv(os.path.join(OUT, P + 'class_means.csv'))

    for ch in CHALLENGES:
        tr, te = data[ch]
        Xtr, Xte = fmat(tr.text), fmat(te.text)
        ytr, yte = tr.label.values, te.label.values
        print(f'\n========== Challenge {ch} ==========')

        # --- reference: majority class & NB baseline (Member 1's model) ---
        maj = np.full_like(yte, np.bincount(ytr).argmax())
        summary.append({'challenge': ch, 'model': 'majority class',
                        'test_macro_f1': f1_score(yte, maj, average='macro'),
                        'test_accuracy': accuracy_score(yte, maj)})
        nb = Pipeline([('bow', CountVectorizer(max_features=10000, min_df=5)),
                       ('nb', MultinomialNB(alpha=1.0))]).fit(tr.text, ytr)
        p = nb.predict(te.text)
        summary.append({'challenge': ch, 'model': 'BoW + NB (baseline)',
                        'test_macro_f1': f1_score(yte, p, average='macro'),
                        'test_accuracy': accuracy_score(yte, p)})

        # --- MAIN MODEL: raw texts -> features -> scaler -> LR -------------
        model = build_model(cache=cache).fit(tr.text, ytr)
        pred = model.predict(te.text)
        prob = model.predict_proba(te.text)[:, 1]
        rep = classification_report(yte, pred, digits=4)
        print(rep)
        open(os.path.join(OUT, P + f'report_{ch}.txt'), 'w').write(
            f'Challenge {ch} - engineered features ({len(FEATURE_NAMES)}) + LR\n\n{rep}')
        summary.append({'challenge': ch, 'model': f'Features ({len(FEATURE_NAMES)}) + LR [SGD, main]',
                        'test_macro_f1': f1_score(yte, pred, average='macro'),
                        'test_accuracy': accuracy_score(yte, pred)})
        pd.DataFrame({'id': te.id, 'label': pred}).to_csv(
            os.path.join(OUT, P + f'predictions_{ch}.csv'), index=False)

        # sanity check 1: SGD randomness (5 seeds)
        f1s = [f1_score(yte, lr_on_matrix(seed=s).fit(Xtr, ytr).predict(Xte), average='macro')
               for s in range(5)]
        summary.append({'challenge': ch, 'model': 'Features + LR [SGD, 5 seeds mean]',
                        'test_macro_f1': np.mean(f1s), 'test_accuracy': np.nan,
                        'note': f'std={np.std(f1s):.4f}'})
        # sanity check 2: exact (lbfgs) logistic regression
        lb = Pipeline([('s', StandardScaler()), ('lr', LogisticRegression(max_iter=2000))]).fit(Xtr, ytr)
        p = lb.predict(Xte)
        summary.append({'challenge': ch, 'model': 'Features + LR [lbfgs]',
                        'test_macro_f1': f1_score(yte, p, average='macro'),
                        'test_accuracy': accuracy_score(yte, p)})
        # class imbalance (B, C are 1:2)
        if ch in ('B', 'C'):
            p = lr_on_matrix(class_weight='balanced').fit(Xtr, ytr).predict(Xte)
            summary.append({'challenge': ch, 'model': 'Features + LR [SGD, class_weight=balanced]',
                            'test_macro_f1': f1_score(yte, p, average='macro'),
                            'test_accuracy': accuracy_score(yte, p)})
            open(os.path.join(OUT, P + f'report_{ch}_balanced.txt'), 'w').write(
                classification_report(yte, p, digits=4))

        # --- standardized coefficients --------------------------------
        w = model.named_steps['clf'].coef_[0]
        for f, v in zip(FEATURE_NAMES, w):
            coefs.append({'challenge': ch, 'feature': f, 'group': FEATURES[f][0], 'coef': v})

        # --- comparative experiments ---------------------------------
        full = evaluate(FEATURE_NAMES, Xtr, ytr, Xte, yte, cv)
        for f in FEATURE_NAMES:
            single.append({'challenge': ch, 'feature': f, 'group': FEATURES[f][0],
                           **evaluate([f], Xtr, ytr, Xte, yte, cv)})
            r = evaluate([c for c in FEATURE_NAMES if c != f], Xtr, ytr, Xte, yte, cv)
            loo.append({'challenge': ch, 'removed': f, 'group': FEATURES[f][0], **r,
                        'delta_test': r['test_macro_f1'] - full['test_macro_f1'],
                        'delta_cv': r['cv_macro_f1'] - full['cv_macro_f1']})
        groups.append({'challenge': ch, 'setting': 'ALL features', **full})
        for g, cols in FEATURE_GROUPS.items():
            groups.append({'challenge': ch, 'setting': f'only {g}', **evaluate(cols, Xtr, ytr, Xte, yte, cv)})
            rest = [c for c in FEATURE_NAMES if c not in cols]
            r = evaluate(rest, Xtr, ytr, Xte, yte, cv)
            groups.append({'challenge': ch, 'setting': f'without {g}', **r,
                           'delta_test': r['test_macro_f1'] - full['test_macro_f1']})

        # --- correlated features -------------------------------------
        corr = Xtr.corr()
        corr.to_csv(os.path.join(OUT, P + f'correlations_train_{ch}.csv'))
        for cols in (['log_n_chars'], ['log_n_words'], ['log_n_chars', 'log_n_words']):
            m = lr_on_matrix().fit(Xtr[cols], ytr)
            demo.append({'challenge': ch, 'features': ' + '.join(cols),
                         'test_macro_f1': f1_score(yte, m.predict(Xte[cols]), average='macro'),
                         'coefs': ', '.join(f'{c}={v:+.3f}' for c, v in zip(cols, m.named_steps['clf'].coef_[0]))})

        # --- errors for error analysis -------------------------------
        err = te.assign(pred=pred, prob_label1=prob).loc[pred != yte].copy()
        err['confidence'] = np.where(err.pred == 1, err.prob_label1, 1 - err.prob_label1)
        err = err.sort_values('confidence', ascending=False)
        feat_err = Xte.loc[err.index, ['log_n_words', 'avg_word_len', 'cv_sent_len', 'rare_word_ratio',
                                       'lines_per_sent', 'excl_quest_per_sent', 'ai_marker_per_100w',
                                       'contraction_per_100w']].round(3)
        err = pd.concat([err, feat_err], axis=1)
        err['text_preview'] = err.text.str.slice(0, 600).str.replace('\n', ' ⏎ ')
        err.drop(columns='text').to_csv(os.path.join(OUT, P + f'errors_{ch}.csv'), index=False)
        errors_all.append((ch, len(err), len(te)))

    # ---------------- save tables ----------------
    pd.DataFrame(summary).to_csv(os.path.join(OUT, P + 'summary.csv'), index=False)
    pd.DataFrame(single).to_csv(os.path.join(OUT, P + 'single_feature.csv'), index=False)
    pd.DataFrame(loo).to_csv(os.path.join(OUT, P + 'leave_one_out.csv'), index=False)
    pd.DataFrame(groups).to_csv(os.path.join(OUT, P + 'groups.csv'), index=False)
    pd.DataFrame(coefs).to_csv(os.path.join(OUT, P + 'coefficients.csv'), index=False)
    pd.DataFrame(demo).to_csv(os.path.join(OUT, P + 'correlated_demo.csv'), index=False)

    make_figures(pd.DataFrame(coefs), pd.DataFrame(loo), pd.DataFrame(single),
                 pd.read_csv(os.path.join(OUT, P + 'correlations_train_A.csv'), index_col=0))
    print('\nerrors:', errors_all)
    print(f'done in {time.time() - t0:.0f}s')


def make_figures(coefs, loo, single, corr):
    order = FEATURE_NAMES[::-1]
    # coefficients
    fig, axes = plt.subplots(1, 3, figsize=(15, 8), sharey=True)
    for ax, ch in zip(axes, CHALLENGES):
        c = coefs[coefs.challenge == ch].set_index('feature').loc[order, 'coef']
        ax.barh(order, c, color=['#c0392b' if v > 0 else '#2471a3' for v in c])
        ax.axvline(0, color='k', lw=.8)
        ax.set_title(f'{ch}: LR weights (red→1, blue→0)')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, P + 'coefficients.png'), dpi=130); plt.close()
    # single feature & leave-one-out
    for df, col, name, title in ((single, 'test_macro_f1', 'single_feature.png', 'macro-F1, feature alone'),
                                 (loo, 'delta_test', 'leave_one_out.png', 'Δ macro-F1, feature removed')):
        fig, axes = plt.subplots(1, 3, figsize=(15, 8), sharey=True)
        key = 'feature' if 'feature' in df else 'removed'
        for ax, ch in zip(axes, CHALLENGES):
            v = df[df.challenge == ch].set_index(key).loc[order, col]
            ax.barh(order, v, color='#7d3c98')
            if col == 'delta_test':
                ax.axvline(0, color='k', lw=.8)
            else:
                ax.set_xlim(0.3, max(0.8, v.max() + .02))
            ax.set_title(f'{ch}: {title}')
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        plt.tight_layout(); plt.savefig(os.path.join(OUT, P + name), dpi=130); plt.close()
    # correlation heatmap (train A)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.index, fontsize=8)
    plt.colorbar(im, ax=ax); ax.set_title('Pearson correlation between features (train A)')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, P + 'correlations_A.png'), dpi=130); plt.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(BASE_DIR, 'data'), help='folder that contains A/, B/, C/')
    main(ap.parse_args().data)
