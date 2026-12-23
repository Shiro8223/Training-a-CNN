"""Helpers for the Oxford 17 Flowers notebooks: data, splits, metrics, tables and plots.

1360 images in 17 consecutive blocks of 80. datasplits.mat holds 3 official splits (1-based indices).
"""
from __future__ import annotations

import json
import shutil
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

VGG_URL = 'https://www.robots.ox.ac.uk/~vgg/data/flowers/17/'
CLASS_NAMES_17 = ['daffodil', 'snowdrop', 'lily_valley', 'bluebell', 'crocus', 'iris', 'tigerlily', 'tulip',
                  'fritillary', 'sunflower', 'daisy', 'colts_foot', 'dandelion', 'cowslip', 'buttercup',
                  'windflower', 'pansy']
IMAGES_PER_CLASS = 80


# Data
def ensure_dataset(data_dir: Path, local_zip: Path | None = None) -> Path:
    """Extract (or download) the 1360 images and datasplits.mat. Returns the image folder."""
    raw = data_dir / 'raw' / '17flowers'
    data_dir.mkdir(parents=True, exist_ok=True)
    if len(list(raw.glob('image_*.jpg'))) != 1360:
        if local_zip is not None and local_zip.exists():
            with zipfile.ZipFile(local_zip) as z:
                z.extractall(data_dir / 'raw')
        else:
            tgz = data_dir / '17flowers.tgz'
            urllib.request.urlretrieve(VGG_URL + '17flowers.tgz', tgz)
            with tarfile.open(tgz) as t:
                t.extractall(data_dir / 'raw', filter='data')
            (data_dir / 'raw' / 'jpg').rename(raw)
    if not (data_dir / 'datasplits.mat').exists():
        urllib.request.urlretrieve(VGG_URL + 'datasplits.mat', data_dir / 'datasplits.mat')
    n = len(list(raw.glob('image_*.jpg')))
    assert n == 1360, f'expected 1360 images, found {n}'
    return raw


def class_of(index: int) -> int:
    """0-based class id of a 1-based image index (blocks of 80)."""
    return (index - 1) // IMAGES_PER_CLASS


def load_official_splits(data_dir: Path) -> dict[int, dict[str, np.ndarray]]:
    """{1: {'train': idx, 'val': idx, 'test': idx}, 2: ..., 3: ...} with 1-based image indices."""
    from scipy.io import loadmat
    m = loadmat(data_dir / 'datasplits.mat')
    splits = {}
    for s in (1, 2, 3):
        splits[s] = {name: np.sort(np.asarray(m[f'{key}{s}']).ravel().astype(int))
                     for name, key in (('train', 'trn'), ('val', 'val'), ('test', 'tst'))}
        all_idx = np.concatenate(list(splits[s].values()))
        assert len(all_idx) == len(set(all_idx)) == 1360, 'official split must partition the 1360 images'
    return splits


def materialise_split(raw: Path, split: dict[str, np.ndarray], class_ids: list[int], dst: Path) -> Path:
    """Copy one split, limited to class_ids, into dst/{train,val,test}/{class_name}/ (rebuilt each call)."""
    if dst.exists():
        shutil.rmtree(dst)
    for part, indices in split.items():
        for i in indices:
            c = class_of(int(i))
            if c in class_ids:
                target = dst / part / CLASS_NAMES_17[c]
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(raw / f'image_{int(i):04d}.jpg', target / f'image_{int(i):04d}.jpg')
    return dst


def to_uint8(images):
    """Round resized float pixels to uint8."""
    import tensorflow as tf
    return tf.cast(tf.clip_by_value(tf.round(images), 0, 255), tf.uint8)


def load_images(raw: Path, indices, size: int) -> np.ndarray:
    """uint8 array (N, size, size, 3), decoded and bilinear-resized as image_dataset_from_directory does."""
    import tensorflow as tf
    out = np.empty((len(indices), size, size, 3), dtype=np.uint8)
    for k, i in enumerate(indices):
        img = tf.image.decode_image(tf.io.read_file(str(raw / f'image_{int(i):04d}.jpg')), channels=3, expand_animations=False)
        out[k] = to_uint8(tf.image.resize(img, (size, size), method='bilinear')).numpy()
    return out


# Evaluation
def predict_dataset(model, dataset):
    """Return (y_true, y_pred, probabilities) for a (images, labels) tf.data dataset."""
    y_true, probs = [], []
    for x, y in dataset:
        probs.append(model(x, training=False).numpy())
        y_true.append(y.numpy())
    probs = np.concatenate(probs)
    return np.concatenate(y_true), probs.argmax(1), probs


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on the discordant pairs of two classifiers."""
    from scipy.stats import binomtest
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b_only = int(np.sum(~a_ok & b_ok))   # B right, A wrong
    a_only = int(np.sum(a_ok & ~b_ok))   # A right, B wrong
    n = a_only + b_only
    p = 1.0 if n == 0 else binomtest(min(a_only, b_only), n, 0.5).pvalue
    return {'A_only_correct': a_only, 'B_only_correct': b_only, 'p_value': float(p)}


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided confidence interval for a proportion k/n."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def history_facts(hist: dict) -> dict:
    """Summary values of one Keras history dict."""
    vl, va, ta = (np.asarray(hist[k], dtype=float) for k in ('val_loss', 'val_acc', 'acc'))
    first_perfect = np.flatnonzero(ta >= 1.0)
    return dict(epochs=int(len(vl)), best_epoch=int(vl.argmin()) + 1, min_val_loss=float(vl.min()),
                final_val_loss=float(vl[-1]), max_val_loss_after_best=float(vl[vl.argmin():].max()),
                val_acc_at_best=float(va[vl.argmin()]), max_val_acc=float(va.max()), max_val_acc_epoch=int(va.argmax()) + 1,
                first_epoch_train_acc_100=int(first_perfect[0]) + 1 if len(first_perfect) else None,
                final_train_acc=float(ta[-1]))


def mean_sd(values) -> str:
    v = np.asarray(values, dtype=float) * 100
    return f'{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}%'


# Tables
def html_table(rows: list[dict], columns: list[str] | None = None, formats: dict | None = None, caption: str | None = None):
    """Render a list of dicts as an HTML table; formats maps a column to a format string."""
    import html as _html
    from IPython.display import HTML
    columns = columns or list(rows[0])
    formats = formats or {}

    def cell(col, value):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return ''
        return formats[col].format(value) if col in formats else str(value)
    head = ''.join(f'<th>{_html.escape(str(c))}</th>' for c in columns)
    body = ''.join('<tr>' + ''.join(f'<td>{_html.escape(cell(c, r.get(c)))}</td>' for c in columns) + '</tr>' for r in rows)
    cap = f'<caption>{_html.escape(caption)}</caption>' if caption else ''
    return HTML(f'<table>{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


def write_csv(rows: list[dict], path: Path, columns: list[str] | None = None) -> None:
    """Write a list of dicts to CSV with the standard library (missing keys are left empty)."""
    import csv
    columns = columns or list(rows[0])
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t


def save_json(obj, path: Path) -> None:
    def default(o):   # NumPy types and Paths
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, Path):
            return str(o)
        return float(o)
    path.write_text(json.dumps(obj, indent=2, default=default), encoding='utf-8')


# Plots
def plot_history(histories: dict, title: str, path: Path | None = None) -> None:
    """Accuracy and loss curves (train dashed, validation solid) for one or more Keras History objects."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in histories.items():
        hist = h.history if hasattr(h, 'history') else h
        line, = axes[0].plot(hist['val_acc'], label=f'{name} (val)')
        axes[0].plot(hist['acc'], '--', color=line.get_color(), alpha=.6, label=f'{name} (train)')
        axes[1].plot(hist['val_loss'], color=line.get_color(), label=f'{name} (val)')
        axes[1].plot(hist['loss'], '--', color=line.get_color(), alpha=.6, label=f'{name} (train)')
    axes[0].set_title(f'{title}: accuracy'); axes[1].set_title(f'{title}: loss')
    for ax in axes:
        ax.set_xlabel('epoch'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.show()


def plot_confusions(results: dict, class_names, path: Path | None = None) -> None:
    """Side-by-side confusion matrices: results = {title: (y_true, y_pred)}."""
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.6))
    axes = np.atleast_1d(axes)
    for ax, (title, (yt, yp)) in zip(axes, results.items()):
        ConfusionMatrixDisplay.from_predictions(yt, yp, display_labels=class_names, ax=ax, colorbar=False,
                                                cmap='Blues', xticks_rotation=45)
        ax.set_title(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.show()
