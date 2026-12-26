"""The proposed designs: offset transfer, synthetic features, and the coverage criterion."""
import numpy as np
from sklearn.linear_model import LogisticRegression

from .common import softmax

TAU, IMAGINED, C = 20.0, 20, 30


def borrowed_weights(words, targets, named_classes, tau=TAU):
    """Weights a_ij of the named classes for each target class (Eq. 5)."""
    return softmax(tau * words[targets] @ words[named_classes].T)


def classifier_with_imagined_photos(x, y, words, rng, tau=TAU, m=IMAGINED):
    """Linear classifier on the named photos and m imagined photos of each class without a photo (Eqs. 4-8)."""
    n = len(words)
    count = np.bincount(y, minlength=n)
    named = np.unique(y)
    mean = np.stack([x[y == j].mean(0) for j in named])
    change = mean - words[named]                                               # R_j
    place = np.searchsorted(named, y)
    rest = x - mean[place]                                                     # variation between photos
    xs, ys, weights = [x], [y], [30.0 / count[y]]
    for i in np.setdiff1d(np.arange(n), named):
        a = borrowed_weights(words, i, named, tau)
        p = a[place] / count[y]
        pick = rng.choice(len(x), m, p=p / p.sum())
        xs.append(words[i] + a @ change + rest[pick])
        ys.append(np.full(m, i))
        weights.append(np.full(m, 30.0 / m))
    return LogisticRegression(C=C, max_iter=150).fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(weights))


def cover_rule(p, b):
    """Greedy choice of b photos with the largest expected number of new classes (Eqs. 13-14).

    p: probability of each open missing class for each photo.
    """
    open_share = np.ones(p.shape[1])
    chosen = []
    for _ in range(b):
        gain = p @ open_share
        gain[chosen] = -1
        best = int(gain.argmax())
        chosen.append(best)
        open_share = open_share * (1 - p[best])
    return np.array(chosen)


def words_only(state, b, rng, use_reading=True, correct=True, transfer=True, cover=True):
    """WordScout: mean of the classifier H and the reading Q, then the cover rule.

    The options remove one part each for the ablation study. Without transfer, the classifier uses the class names
    and the mean text-to-image shift. Without cover, the photos with the largest total probability are chosen.
    """
    e, d = state.evidence, state.data
    model = classifier_with_imagined_photos(d.x[state.known], d.y[state.known], e.word_vectors, rng) if transfer else state.model
    p = model.predict_proba(d.x[state.pool])
    if use_reading:
        p = (p + (e.reading if correct else e.reading_uncorrected)[state.pool]) / 2
    p = p[:, state.open_classes]
    return cover_rule(p, b) if cover else np.argsort(-p.sum(1))[:b]


def lab_and_words(state, b, rng):
    """WordScout-L: classifier trained on laboratory and named photos, reading Q, cover rule."""
    p = (state.model.predict_proba(state.data.x[state.pool]) + state.evidence.reading[state.pool]) / 2
    return cover_rule(p[:, state.open_classes], b)
