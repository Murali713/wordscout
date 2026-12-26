"""Selection rules of the comparison that were written for this study from the published formulas.

Every rule gets a `State` and returns b positions in the pool. No rule sees the class of a pool photo.
"""
import numpy as np

from .common import unit


def _share(state):
    """Mean of the classifier and the teacher; both know the class names."""
    return (state.model.predict_proba(state.data.x[state.pool]) + state.evidence.teacher[state.pool]) / 2


def random_choice(state, b, rng):
    return rng.choice(len(state.pool), b, replace=False)


def entropy(state, b, rng):
    p = _share(state)
    return np.argsort((p * np.log(p + 1e-12)).sum(1))[:b]


def active_search(state, b, rng, p=None):
    """Largest total probability of the classes that are still missing."""
    p = _share(state) if p is None else p
    return np.argsort(-p[:, state.open_classes].sum(1))[:b]


def balanced(state, b, rng, surest=False, p=None):
    """Same number of photos per predicted class, missing classes first."""
    p = _share(state) if p is None else p
    n, guess, everyone = p.shape[1], p.argmax(1), np.arange(len(p))
    count = state.count + 10 * (~np.isin(np.arange(n), state.missing)).astype(int)
    chosen = []
    while len(chosen) < b:
        available = [i for i in range(n) if ((guess == i) & ~np.isin(everyone, chosen)).any()]
        i = min(available, key=lambda i: (count[i], rng.random()))
        photos = np.setdiff1d(np.flatnonzero(guess == i), chosen)
        chosen.append(int(photos[p[photos, i].argmax()]) if surest else int(rng.choice(photos)))
        count[i] += 1
    return np.array(chosen)


def balanced_surest(state, b, rng, p=None):
    return balanced(state, b, rng, surest=True, p=p)


def egal(state, b, rng):
    """Exemplar-guided: photos nearest to the word example of each open class, in turn."""
    similar = state.data.x[state.pool] @ unit(state.evidence.class_centres).T
    order, chosen = rng.permutation(state.open_classes), []
    while len(chosen) < b:
        s = similar[:, order[len(chosen) % len(order)]].copy()
        s[chosen] = -9
        chosen.append(int(s.argmax()))
    return np.array(chosen)


def pf_ma(state, b, rng, p=None):
    """Positive first, most ambiguous (Zaher et al., 2026), for the group of open classes."""
    rng.integers(2**31 - 1)                                  # keeps the random stream equal for all recent rules
    p = _share(state) if p is None else p
    wanted = p[:, state.open_classes].sum(1)
    return np.argsort(-np.where(wanted >= 0.5, 1 - np.abs(0.5 - wanted), wanted), kind="stable")[:b]


def ccma_from_paper(state, b, rng):
    """CCMA (Nguyen et al., 2026) from its formulas, for the check of the published code. Teacher: image-text model; student: linear classifier."""
    rng.integers(2**31 - 1)
    x, known = state.data.x.astype(np.float32), state.known
    u, teacher_u, teacher_k = x[state.pool], state.evidence.teacher[state.pool], state.evidence.teacher[known]
    student_u, student_k = state.model.predict_proba(u), state.model.predict_proba(x[known])
    sets = []
    for p_known, p_pool, size in ((teacher_k, teacher_u, 3), (student_k, student_u, 5)):
        score = np.sort((-np.log(p_known + 1e-12)).ravel())
        sets.append(-np.log(p_pool + 1e-12) <= score[min(size * len(p_known), len(score)) - 1])
    allowed = sets[0] | sets[1]
    allowed[np.arange(len(u)), student_u.argmax(1)] |= ~allowed.any(1)
    t, s = teacher_u * allowed, student_u * allowed
    t, s = t / (t.sum(1, keepdims=True) + 1e-12), s / (s.sum(1, keepdims=True) + 1e-12)
    middle = (t + s) / 2
    kl = lambda p, q: (p * np.log((p + 1e-12) / (q + 1e-12))).sum(1)
    disagreement = 0.5 * kl(t, middle) + 0.5 * kl(s, middle)
    sure_t, sure_s = teacher_u.max(1), student_u.max(1)
    w = sure_t / (sure_t + sure_s + 1e-12)
    value = w * disagreement + (1 - w) * -(student_u * np.log(student_u + 1e-12)).sum(1)
    candidates = np.argsort(-value)[: 20 * b]
    distance = 2 - 2 * u @ u[candidates].T
    kernel = np.exp(-distance / np.median(distance))
    covered, chosen = np.zeros(len(u)), []
    for _ in range(b):
        gain = (value[:, None] * np.maximum(kernel - covered[:, None], 0)).sum(0)
        gain[chosen] = -1
        best = int(gain.argmax())
        chosen.append(best)
        covered = np.maximum(covered, kernel[:, best])
    return candidates[chosen]
