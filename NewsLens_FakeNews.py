"""NewsLens: Fake News classification with TensorFlow/Keras and MLflow.

Mohamed Barakat and Ahmed Barakat
Honours Bachelor of Artificial Intelligence, Durham College

Setup:  pip install -r requirements.txt      (Python 3.10, 3.11 or 3.12)
Run:    python NewsLens_FakeNews.py          trains and evaluates the final model
        python NewsLens_FakeNews.py --full   also trains every model we compared
        add --data path/to/train.csv to use your own copy of the Kaggle file

Run it from inside the project folder. It creates:
    results/    metrics and tables        figures/    charts
    app/model/  model used by the app     mlruns/     MLflow tracking
"""
# %% setup
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')

import argparse
import functools
import hashlib
import json
import re
import string
import time
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import keras.src.layers.preprocessing.index_lookup as index_lookup
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from tensorflow.keras import layers

# Keras reads and writes its word list in the computer's default encoding, which fails on
# Windows for some characters. This makes it use UTF-8 everywhere.
index_lookup.open = functools.partial(open, encoding='utf-8')

ROOT = Path.cwd()
RESULTS, FIGURES, MODEL_DIR = ROOT / 'results', ROOT / 'figures', ROOT / 'app' / 'model'
for folder in (RESULTS, FIGURES, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE, EPOCHS, DROPOUT, LEARNING_RATE = 64, 8, .4, .001

# In this dataset, label 0 = reliable and label 1 = unreliable.
LABELS = {0: 'Reliable', 1: 'Unreliable'}
BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
COLORS = {0: BLUE, 1: ORANGE}
plt.rcParams.update({
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb',
    'axes.labelcolor': MUTED, 'axes.titlecolor': INK, 'axes.titlesize': 12,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 12,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'legend.frameon': False,
    'figure.facecolor': 'white', 'savefig.bbox': 'tight', 'savefig.dpi': 150})


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=float), encoding='utf-8')


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    return fig


# %% text
def normalize(value):
    """Clean up unicode and whitespace. Missing values become an empty string."""
    if value is None:
        return ''
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(value))).strip()


def standardize(text):
    """Same rule as Keras TextVectorization: lowercase ASCII letters, drop punctuation."""
    text = normalize(text).translate(str.maketrans(string.ascii_uppercase, string.ascii_lowercase))
    return text.translate(str.maketrans('', '', string.punctuation))


def usable_words(text):
    return [word for word in standardize(text).split() if re.search('[a-z]', word)]


def model_input(title, body, mode):
    """Choose what the model reads: the headline, the article body, or both."""
    if mode == 'title':
        return normalize(title)
    if mode == 'combined':
        return normalize(title) + ' ' + normalize(body)
    return normalize(body)


def inputs(frame, mode):
    return [model_input(t, b, mode) for t, b in zip(frame.title, frame.text)]


# %% load
DATA_SHA256 = '67236aa28979663486c5ebadf5c30173097218926fec9820cc5c8ac2b37a95c6'
MIRROR = ('https://raw.githubusercontent.com/Sairamvinay/Fake-News-Dataset/'
          'master/fake-news/train.csv')


def get_data(path=None):
    """Use data/train.csv if it is there, otherwise download a public copy of the Kaggle file.

    The checksum makes sure everyone trains on exactly the same data.
    """
    target = Path(path).expanduser() if path else ROOT / 'data' / 'train.csv'
    if not target.exists():
        if path:
            raise FileNotFoundError(f'No file at {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        print('Downloading the dataset (about 94 MB)...')
        partial = target.with_suffix('.part')
        urllib.request.urlretrieve(MIRROR, partial)
        partial.replace(target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError(f'{target} is not the expected Kaggle train.csv. Delete it and try again.')
    return target


def load_and_clean(path):
    """Remove articles that are too short, have conflicting labels, or are exact duplicates."""
    raw = pd.read_csv(path)
    frame = raw.copy()
    for column in ['title', 'text', 'author']:
        frame[column] = frame[column].fillna('').map(normalize)
    frame['body_key'] = frame.text.map(standardize).map(lambda text: ' '.join(text.split()))
    frame['words'] = frame.text.map(lambda text: len(usable_words(text)))
    steps = [('Raw file', len(frame))]

    frame = frame[frame.words >= 30]
    steps.append(('After removing bodies under 30 words', len(frame)))
    label_count = frame.groupby('body_key').label.transform('nunique')
    frame = frame[label_count == 1]
    steps.append(('After removing conflicting labels', len(frame)))
    frame = frame.drop_duplicates('body_key').sort_values('id').reset_index(drop=True)
    steps.append(('After removing duplicate bodies', len(frame)))

    cleaning = pd.DataFrame(steps, columns=['step', 'articles'])
    cleaning.to_csv(RESULTS / 'cleaning.csv', index=False)
    return raw, frame, cleaning


# %% explore
def plot_data(frame):
    """Class balance and article length."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={'width_ratios': [1, 1.8]})
    counts = frame.label.value_counts().sort_index()
    bars = axes[0].bar([LABELS[i] for i in counts.index], counts,
                       color=[COLORS[i] for i in counts.index], width=.55)
    axes[0].bar_label(bars, fmt='{:,.0f}', padding=3, color=INK)
    axes[0].set(title='The classes are close to balanced', ylabel='Articles')
    for label in (0, 1):
        axes[1].hist(frame.loc[frame.label == label, 'words'].clip(upper=2000), bins=40,
                     histtype='step', linewidth=2, color=COLORS[label], label=LABELS[label])
    axes[1].set(title='Unreliable articles are usually shorter',
                xlabel='Words in the body (2,000 or more grouped in the last bar)', ylabel='Articles')
    axes[1].legend()
    return save_figure(fig, 'data_overview.png')


def plot_top_words(training, top=12):
    """Words that appear in many more articles of one class than the other (training data only)."""
    counter = CountVectorizer(binary=True, min_df=200, stop_words='english', token_pattern=r'[a-z]{3,}')
    present = counter.fit_transform(training.body_key)
    label = training.label.to_numpy()
    gap = pd.Series(100 * (np.asarray(present[label == 1].mean(axis=0)).ravel()
                           - np.asarray(present[label == 0].mean(axis=0)).ravel()),
                    index=counter.get_feature_names_out()).sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, words, name, color in [(axes[0], -gap.head(top), 'reliable', BLUE),
                                   (axes[1], gap.tail(top)[::-1], 'unreliable', ORANGE)]:
        bars = ax.barh(words.index[::-1], words.to_numpy()[::-1], color=color, height=.65)
        ax.bar_label(bars, fmt='%.0f', padding=3, color=INK)
        ax.set(title=f'More common in {name} articles', xlabel='Gap in share of articles (percentage points)')
        ax.tick_params(axis='y', labelcolor=INK, length=0)
    gap.rename('gap_points').to_csv(RESULTS / 'word_gaps.csv', index_label='word')
    return save_figure(fig, 'top_words.png')


def headline_giveaway(raw):
    """How often the headline itself names the publisher."""
    title = raw.title.fillna('')
    table = pd.DataFrame({LABELS[k]: {
        'Headline ends with "The New York Times" (%)':
            100 * title[raw.label == k].str.strip().str.endswith('The New York Times').mean(),
        'Headline ends with "Breitbart" (%)':
            100 * title[raw.label == k].str.strip().str.endswith('Breitbart').mean()} for k in (0, 1)})
    return table.round(1)


# %% split
class UnionFind:
    """Keeps track of which articles belong to the same group."""

    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def make_groups(frame):
    """Group related articles so that a whole group always lands in the same split.

    Two articles are related if they have the same author, the same first 200 words,
    or nearly the same text (cosine similarity of word trigrams of 0.90 or more).
    """
    groups = UnionFind(len(frame))
    authors, openings = {}, {}
    for index, row in frame.iterrows():
        author = row.author.casefold().strip()
        if author:
            groups.join(index, authors.setdefault(author, index))
        body, title = row.body_key.split(), standardize(row.title).split()
        for mode, words in [('body', body), ('combined', title + body)]:
            groups.join(index, openings.setdefault((mode, tuple(words[:200])), index))

    hasher = HashingVectorizer(n_features=2**19, alternate_sign=False, ngram_range=(3, 3), norm='l2',
                               lowercase=False, token_pattern=r'(?u)\b\w+\b', dtype=np.float32)
    matrix = hasher.transform(frame.body_key.map(lambda text: ' '.join(text.split()[:800])))
    for start in range(0, len(frame), 80):
        similar = (matrix[start:start + 80] @ matrix.T).tocoo()
        keep = (similar.data >= .90) & (similar.col > similar.row + start)
        for a, b in zip(similar.row[keep] + start, similar.col[keep]):
            groups.join(int(a), int(b))
    return np.array([groups.find(i) for i in range(len(frame))])


def choose_holdout(frame, group_ids, share, seed):
    """Try many group splits and keep the one closest to the wanted size and class balance."""
    best = None
    splitter = GroupShuffleSplit(n_splits=2000, test_size=share, random_state=seed)
    for keep, hold in splitter.split(frame, frame.label, group_ids):
        error = (abs(len(hold) / len(frame) - share)
                 + abs(frame.iloc[hold].label.mean() - frame.label.mean()))
        if best is None or error < best[0]:
            best = error, keep, hold
    return best[1:]


def split_data(frame):
    """About 70% train, 15% validation and 15% test, with no group in more than one split."""
    groups = make_groups(frame)
    development, test = choose_holdout(frame, groups, .15, 2026)
    train, validation = choose_holdout(frame.iloc[development], groups[development], .15 / .85, 2027)
    split = np.full(len(frame), 'test', dtype=object)
    split[development[train]], split[development[validation]] = 'train', 'validation'
    frame = frame.assign(group=groups, split=split)

    assert frame.groupby('group').split.nunique().max() == 1, 'A group is in two splits.'
    named = frame[frame.author != '']
    assert named.groupby(named.author.str.casefold()).split.nunique().max() == 1, 'An author is in two splits.'
    summary = frame.groupby('split').agg(articles=('id', 'size'), groups=('group', 'nunique'),
                                         unreliable_share=('label', 'mean')).round(3)
    summary.to_csv(RESULTS / 'split_summary.csv')
    return frame, summary


# %% model
CANDIDATES = {
    # name: (what it reads, architecture, words read, vocabulary size)
    'Headline CNN':              ('title', 'cnn', 200, 20000),
    'Headline + body CNN':       ('combined', 'cnn', 400, 20000),
    'Body CNN, 200 words':       ('body', 'cnn', 200, 20000),
    'Body CNN, 400 words':       ('body', 'cnn', 400, 20000),
    'Body CNN, 800 words':       ('body', 'cnn', 800, 20000),
    'Body average pooling':      ('body', 'average', 400, 20000),
    'Body CNN, 400 words, 10k':  ('body', 'cnn', 400, 10000),
}
LARGE, FINAL = 'Body CNN, 800 words', 'Body CNN, 400 words, 10k'
BASELINE = 'TF-IDF + logistic regression'


def dataset(texts, labels=None, shuffle=False, seed=SEED):
    texts = np.asarray(texts, dtype=object)
    source = texts if labels is None else (texts, np.asarray(labels, dtype='float32'))
    data = tf.data.Dataset.from_tensor_slices(source)
    if shuffle:
        data = data.shuffle(len(texts), seed=seed)
    return data.batch(BATCH_SIZE).prefetch(1)


def build_model(name, training_text):
    """Text -> word ids -> embeddings -> convolution -> max pooling -> dense -> score."""
    _, architecture, length, vocabulary = CANDIDATES[name]
    vectorizer = layers.TextVectorization(max_tokens=vocabulary, output_sequence_length=length,
                                          name='text_vectorization')
    vectorizer.adapt(dataset(training_text))       # the vocabulary comes from training text only
    article = tf.keras.Input(shape=(), dtype=tf.string, name='article')
    x = layers.Embedding(len(vectorizer.get_vocabulary()), 64, mask_zero=architecture == 'average',
                         name='word_embeddings')(vectorizer(article))
    if architecture == 'cnn':
        x = layers.Conv1D(64, 5, activation='relu', name='convolution')(x)
        x = layers.GlobalMaxPooling1D(name='max_pooling')(x)
    else:
        x = layers.GlobalAveragePooling1D(name='average_pooling')(x)
    x = layers.Dense(32, activation='relu', name='dense')(x)
    x = layers.Dropout(DROPOUT, name='dropout')(x)
    output = layers.Dense(1, activation='sigmoid', name='unreliable_score')(x)
    model = tf.keras.Model(article, output)
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model


def evaluate(labels, scores):
    predicted = np.asarray(scores) >= .5
    return {'accuracy': accuracy_score(labels, predicted),
            'precision': precision_score(labels, predicted),
            'recall': recall_score(labels, predicted),
            'f1': f1_score(labels, predicted),
            'roc_auc': roc_auc_score(labels, scores),
            'pr_auc': average_precision_score(labels, scores),
            'log_loss': log_loss(labels, scores)}


# %% train
class LogEpochs(tf.keras.callbacks.Callback):
    """Send the training curves to MLflow after every epoch."""

    def on_epoch_end(self, epoch, logs=None):
        mlflow.log_metrics({key: float(value) for key, value in (logs or {}).items()}, step=epoch)


def start_tracking():
    mlflow.set_tracking_uri((ROOT / 'mlruns').as_uri())
    mlflow.set_experiment('NewsLens')


def train_model(name, training, validation, seed=SEED, run_name=None, verbose=0):
    """Train one model, track it in MLflow, and return it with its validation metrics."""
    mode, architecture, length, vocabulary = CANDIDATES[name]
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    start_tracking()
    with mlflow.start_run(run_name=run_name or f'{name} (seed {seed})') as run:
        mlflow.log_params({'model': name, 'input': mode, 'architecture': architecture,
                           'sequence_length': length, 'vocabulary': vocabulary, 'seed': seed,
                           'batch_size': BATCH_SIZE, 'max_epochs': EPOCHS, 'dropout': DROPOUT,
                           'learning_rate': LEARNING_RATE})
        model = build_model(name, inputs(training, mode))
        stop = tf.keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=2,
                                                restore_best_weights=True)
        started = time.time()
        history = model.fit(dataset(inputs(training, mode), training.label, shuffle=True, seed=seed),
                            validation_data=dataset(inputs(validation, mode), validation.label),
                            epochs=EPOCHS, callbacks=[stop, LogEpochs()], verbose=verbose)
        seconds = time.time() - started
        scores = model.predict(dataset(inputs(validation, mode)), verbose=0).ravel()
        metrics = evaluate(validation.label, scores)
        mlflow.log_param('parameters', model.count_params())
        mlflow.log_metrics({f'validation_{k}': v for k, v in metrics.items()})
        mlflow.log_metric('training_seconds', seconds)
    print(f'{name:<27} seed {seed:<5} validation AUC {metrics["roc_auc"]:.4f}  '
          f'F1 {metrics["f1"]:.4f}  ({seconds:.0f}s)', flush=True)
    return model, history.history, metrics, run.info.run_id


def train_baseline(training, validation):
    """A classic non-neural model, to check that deep learning is worth it."""
    start_tracking()
    with mlflow.start_run(run_name=BASELINE):
        baseline = make_pipeline(
            TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=600, random_state=SEED))
        baseline.fit(training.text, training.label)
        metrics = evaluate(validation.label, baseline.predict_proba(validation.text)[:, 1])
        mlflow.log_params({'model': BASELINE, 'input': 'body', 'architecture': 'logistic regression',
                           'vocabulary': 30000, 'seed': SEED})
        mlflow.log_metrics({f'validation_{k}': v for k, v in metrics.items()})
    print(f'{BASELINE:<38} validation AUC {metrics["roc_auc"]:.4f}  F1 {metrics["f1"]:.4f}', flush=True)
    return baseline, metrics


# %% predict
def check_article(body, vocabulary, length):
    """Reject text that the model cannot judge. Returns the share of words it knows."""
    words, usable = standardize(body).split(), usable_words(body)
    if len(normalize(body)) > 100000:
        raise ValueError('The article is too long. Keep it under 100,000 characters.')
    if len(usable) < 30:
        raise ValueError('The article is too short. Paste at least 30 words.')
    if len(set(usable)) < 10 or max(Counter(usable).values()) / len(usable) > .25:
        raise ValueError('The text repeats the same words too much to judge.')
    known = sum(word in vocabulary for word in words[:length]) / len(words[:length])
    if known < .40:
        raise ValueError('The model does not know most of these words. Use an English news article.')
    return known


def predict_article(model, body):
    vectorizer = model.get_layer('text_vectorization')
    length = CANDIDATES[FINAL][2]
    known = check_article(body, set(vectorizer.get_vocabulary()[2:]), length)
    score = float(model.predict(tf.constant([normalize(body)]), verbose=0)[0, 0])
    return {'prediction': LABELS[int(score >= .5)], 'unreliable_score': round(score, 3),
            'known_words': round(known, 2)}


# These short articles are invented for testing. None of the events are real.
EXAMPLES = json.loads((ROOT / 'app' / 'examples.json').read_text(encoding='utf-8'))


def try_examples(model):
    rows = [{'article': e['title'], 'style': e['style'], **predict_article(model, e['body'])} for e in EXAMPLES]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / 'example_predictions.csv', index=False)
    return table


# %% compare
def compare_models(training, validation, baseline_metrics):
    """Train every candidate once, then repeat the two finalists with more random seeds."""
    rows, seed_rows = [{'model': BASELINE, 'parameters': None, **baseline_metrics}], []
    for name in CANDIDATES:
        model, _, metrics, _ = train_model(name, training, validation)
        rows.append({'model': name, 'parameters': model.count_params(), **metrics})
        if name in (LARGE, FINAL):
            seed_rows.append({'model': name, 'seed': SEED, **metrics})
        if name == 'Headline + body CNN':
            headline_test(model)
    for name in (LARGE, FINAL):
        for seed in (7, 2026):
            _, _, metrics, _ = train_model(name, training, validation, seed=seed)
            seed_rows.append({'model': name, 'seed': seed, **metrics})
    pd.DataFrame(rows).to_csv(RESULTS / 'model_comparison.csv', index=False)
    pd.DataFrame(seed_rows).to_csv(RESULTS / 'seed_comparison.csv', index=False)


def headline_test(combined_model):
    """Does adding a newspaper name to the headline fool a model that reads headlines?"""
    rows = []
    for example in EXAMPLES:
        scores = [float(combined_model.predict(tf.constant([model_input(title, example['body'], 'combined')]),
                                               verbose=0)[0, 0])
                  for title in (example['title'], example['title'] + ' - The New York Times')]
        rows.append({'example': example['title'], 'normal headline': scores[0],
                     'with "- The New York Times"': scores[1]})
    pd.DataFrame(rows).to_csv(RESULTS / 'headline_test.csv', index=False)


def choose_model():
    """Use the smaller finalist if it gives up at most 0.001 AUC and 0.01 F1 on average."""
    seeds = pd.read_csv(RESULTS / 'seed_comparison.csv')
    table = seeds.groupby('model')[['roc_auc', 'f1']].agg(['mean', 'std'])
    auc_loss = table.loc[LARGE, ('roc_auc', 'mean')] - table.loc[FINAL, ('roc_auc', 'mean')]
    f1_loss = table.loc[LARGE, ('f1', 'mean')] - table.loc[FINAL, ('f1', 'mean')]
    choice = FINAL if auc_loss <= .001 and f1_loss <= .01 else LARGE
    print(f'The smaller model gives up {auc_loss:.4f} AUC and {f1_loss:.4f} F1 on average.')
    print('Chosen model:', choice)
    return table.round(4), choice


def plot_comparison():
    table = pd.read_csv(RESULTS / 'model_comparison.csv').sort_values('f1')
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.hlines(table.model, .92, table.f1, color=GRID, linewidth=2, zorder=1)
    ax.scatter(table.f1, table.model, s=80, zorder=2,
               color=[ORANGE if m == FINAL else BLUE for m in table.model])
    for _, row in table.iterrows():
        ax.annotate(f'{row.f1:.3f}', (row.f1, row.model), xytext=(9, 0), textcoords='offset points',
                    va='center', color=INK, fontweight='bold' if row.model == FINAL else 'normal')
    ax.set(title='Validation F1 for every model we tried (chosen model in orange)',
           xlabel='F1 score (axis starts at 0.92)', xlim=(.92, .99))
    ax.tick_params(axis='y', labelcolor=INK, length=0)
    ax.spines['left'].set_visible(False)
    return save_figure(fig, 'model_comparison.png')


# %% evaluate
def save_final_model(model, metrics, test_articles, run_id, name=FINAL):
    """Save the model where the web app reads it, and attach everything to the MLflow run."""
    mode, architecture, length, vocabulary = CANDIDATES[name]
    model.save(MODEL_DIR / 'model.keras')
    save_json(MODEL_DIR / 'model_card.json', {
        'name': name, 'input': mode, 'architecture': architecture, 'words_read': length,
        'vocabulary': vocabulary, 'threshold': .5, 'test_metrics': metrics,
        'test_articles': test_articles,
        'intended_use': 'Class project. Shows whether writing resembles the reliable or unreliable '
                        'articles in the Kaggle Fake News dataset. It does not check facts.',
        'limits': ['Trained on English articles from around the 2016 US election.',
                   f'Reads only the first {length} words.',
                   'Calmly written false stories can be scored as reliable.']})
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f'test_{k}': v for k, v in metrics.items()})
        for path in (MODEL_DIR / 'model.keras', MODEL_DIR / 'model_card.json'):
            mlflow.log_artifact(str(path), 'model')
        mlflow.log_artifacts(str(FIGURES), 'figures')


def test_models(model, baseline, test):
    """Score the test set once, with the chosen model and the baseline."""
    scores = model.predict(dataset(inputs(test, 'body')), verbose=0).ravel()
    baseline_scores = baseline.predict_proba(test.text)[:, 1]
    metrics = {FINAL: evaluate(test.label, scores), BASELINE: evaluate(test.label, baseline_scores)}
    save_json(RESULTS / 'test_metrics.json', metrics)
    predictions = test[['id', 'title', 'text', 'label', 'words']].assign(
        score=scores, baseline_score=baseline_scores, prediction=(scores >= .5).astype(int))
    predictions[['id', 'label', 'score', 'baseline_score', 'prediction']].to_csv(
        RESULTS / 'test_predictions.csv', index=False)
    return predictions, metrics


def plot_training(history):
    epochs = range(1, len(history['loss']) + 1)
    best = int(np.argmax(history['val_auc'])) + 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, title in [(axes[0], 'loss', 'Loss'), (axes[1], 'accuracy', 'Accuracy')]:
        ax.plot(epochs, history[key], color=BLUE, linewidth=2, marker='o', label='Training')
        ax.plot(epochs, history['val_' + key], color=ORANGE, linewidth=2, marker='o', label='Validation')
        ax.axvline(best, color=MUTED, linewidth=1, linestyle='--')
        ax.annotate(f'weights kept (epoch {best})', (best, .5), xycoords=('data', 'axes fraction'),
                    xytext=(6, 0), textcoords='offset points', color=MUTED, fontsize=9)
        ax.set(title=title, xlabel='Epoch', xticks=list(epochs))
        ax.grid(axis='y', color=GRID)
        ax.legend()
    return save_figure(fig, 'training_curves.png')


def plot_evaluation(predictions, metrics):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    names = [LABELS[0], LABELS[1]]
    matrix = confusion_matrix(predictions.label, predictions.prediction)
    axes[0].imshow(matrix, cmap='Blues', vmax=matrix.max() * 1.3)
    for (row, column), count in np.ndenumerate(matrix):
        axes[0].text(column, row, f'{count:,}', ha='center', va='center', fontsize=14,
                     color='white' if count > matrix.max() / 2 else INK)
    axes[0].set(title='Confusion matrix (test set)', xlabel='Model says', ylabel='Dataset label',
                xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names)
    axes[0].spines[:].set_visible(False)

    for column, name, color in [('score', FINAL, BLUE), ('baseline_score', BASELINE, ORANGE)]:
        false_rate, true_rate, _ = roc_curve(predictions.label, predictions[column])
        axes[1].plot(false_rate, true_rate, color=color, linewidth=2,
                     label=f'{name}\nAUC {metrics[name]["roc_auc"]:.3f}')
    axes[1].set(title='ROC curve (zoomed to the top left)', xlabel='False positive rate',
                ylabel='True positive rate', xlim=(-.005, .3), ylim=(.7, 1.005))
    axes[1].grid(color=GRID)
    axes[1].legend(loc='lower right')

    for label in (0, 1):
        axes[2].hist(predictions.loc[predictions.label == label, 'score'], bins=np.linspace(0, 1, 26),
                     histtype='step', linewidth=2, color=COLORS[label], label=LABELS[label])
    axes[2].axvline(.5, color=MUTED, linewidth=1, linestyle='--')
    axes[2].set(title='Most scores are close to 0 or 1', xlabel='Unreliable score',
                ylabel='Test articles (log scale)', yscale='log')
    axes[2].legend(title='Dataset label', loc='upper center', frameon=True, framealpha=1, edgecolor='white')
    return save_figure(fig, 'evaluation.png')


def worst_mistakes(predictions, each=3):
    """The wrong answers that the model was most confident about."""
    wrong = predictions[predictions.label != predictions.prediction].copy()
    wrong['confidence'] = np.where(wrong.prediction == 1, wrong.score, 1 - wrong.score)
    worst = wrong.sort_values('confidence', ascending=False).groupby('label').head(each)
    table = pd.DataFrame({'id': worst.id, 'headline': worst.title,
                          'dataset label': worst.label.map(LABELS), 'model says': worst.prediction.map(LABELS),
                          'score': worst.score.round(3), 'words': worst.words}).sort_values('dataset label')
    table.to_csv(RESULTS / 'worst_mistakes.csv', index=False)
    return table


# %% main
def main():
    parser = argparse.ArgumentParser(description='Train and evaluate the NewsLens model.')
    parser.add_argument('--data', help='path to the Kaggle train.csv')
    parser.add_argument('--full', action='store_true', help='also train every model in the comparison')
    options = parser.parse_args()

    raw, articles, cleaning = load_and_clean(get_data(options.data))
    print(cleaning.to_string(index=False), '\n')
    print('Grouping related articles and splitting (about a minute)...')
    articles, summary = split_data(articles)
    print(summary, '\n')
    training, validation, test = (articles[articles.split == s] for s in ('train', 'validation', 'test'))
    plot_data(articles)
    plot_top_words(training)
    print(headline_giveaway(raw), '\n')

    baseline, baseline_metrics = train_baseline(training, validation)
    if options.full:
        compare_models(training, validation, baseline_metrics)
    if (RESULTS / 'seed_comparison.csv').exists():
        choose_model()
        plot_comparison()

    model, history, _, run_id = train_model(FINAL, training, validation, run_name='Final model')
    predictions, metrics = test_models(model, baseline, test)
    plot_training(history)
    plot_evaluation(predictions, metrics)
    save_final_model(model, metrics[FINAL], len(test), run_id)
    print('\nTest set\n', pd.DataFrame(metrics).round(3), '\n')
    print(worst_mistakes(predictions).to_string(index=False), '\n')
    print(try_examples(model).to_string(index=False))


if __name__ == '__main__':
    main()
