"""What every rule knows about a photo before any answer of the expert. No photo label is read in this file.

`survey` lists the unnamed photos used for the averages: all photos of the set (setting of the paper)
or only the pool of the draw (setting "pool" of the robustness table).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from .common import log_softmax, softmax, unit

SCALE = 100.0
# columns of `scores`; the texts that a design may use select the columns
SCORES = ["name classifier", "name", "symptom", "symptom, views", "pathogen", "pathogen, views", "name classifier, views"]
COLUMNS = {
    "all texts": ([0, 1, 2], [0, 1, 2, 3, 4, 5, 6]),
    "names only": ([0], [0, 1, 6]),
    "names and symptoms": ([0, 1], [0, 1, 2, 3, 6]),
    "names and pathogens": ([0, 2], [0, 1, 4, 5, 6]),
    "symptoms only": ([1], [2, 3]),
    "pathogens only": ([2], [4, 5]),
    "no close-up views": ([0, 1, 2], [0, 1, 2, 4]),
}


def _classifier(x, y):
    return LogisticRegression(C=100, max_iter=400).fit(x, y)


def _text_scores(data, views):
    """Scores of whole photos and views against name, symptom and pathogen (Eq. 9)."""
    against = lambda t: log_softmax(SCALE * data.x @ t.T)
    in_views = lambda t: log_softmax(log_softmax(SCALE * views @ t.T).mean(1))
    name, symptom, pathogen = (data.words[:, k] for k in range(3))
    return against(name), against(symptom), in_views(symptom), against(pathogen), in_views(pathogen)


class WordEvidence:
    """Evidence from words. The class names stand where laboratory photos would stand."""

    def __init__(self, data):
        self.data, self.v = data, data.views()
        self.fixed = _text_scores(data, self.v)
        self.name_mean = np.stack([unit(data.names)[data.name_labels == i].mean(0) for i in range(data.n)]).mean(0)
        self.view_sum = self.v.mean(1)

    def update(self, survey=None, texts="all texts"):
        """Averages over the survey photos: change from texts to photos and attraction of each name."""
        d = self.data
        survey = np.arange(len(d.x)) if survey is None else survey
        shift = d.x[survey].mean(0) - self.name_mean
        view_shift = self.view_sum[survey].mean(0) - self.name_mean
        names = unit(d.names)
        whole = log_softmax(_classifier(names + shift, d.name_labels).predict_log_proba(d.x))
        model = _classifier(names + view_shift, d.name_labels)
        views = log_softmax(np.stack([model.predict_log_proba(self.v[:, k]) for k in range(9)], 1).mean(1))
        name, symptom, symptom_v, pathogen, pathogen_v = self.fixed
        self.scores = np.stack([whole, name, symptom, symptom_v, pathogen, pathogen_v, views], -1)
        self.anchors, self.anchor_labels = names + shift, d.name_labels
        self.class_centres = np.stack([self.anchors[d.name_labels == i].mean(0) for i in range(d.n)])
        self.teacher = softmax(0.5 * (whole + name))           # class names only; given to every rule
        self.set_texts(texts, survey)
        return self

    def set_texts(self, texts, survey=None):
        word_columns, score_columns = COLUMNS[texts]
        survey = np.arange(len(self.data.x)) if survey is None else survey
        self.word_vectors = unit(self.data.words[:, word_columns].mean(1))
        z = self.scores[..., score_columns].mean(-1)
        top = max(5, len(survey) // self.data.n)
        attraction = np.sort(z[survey], 0)[-top:].mean(0)                      # k_i
        self.reading = softmax(z - 0.5 * (attraction - attraction.mean()))     # Q
        self.reading_uncorrected = softmax(z)


class LabEvidence:
    """Evidence from laboratory photos and words (WordScout-L)."""

    def __init__(self, data):
        d = data
        self.data = d
        lab, lab_d = unit(d.read("lab")), unit(d.read("lab_dino"))
        x_d, y_lab, n = unit(d.read("photos_dino")), d.read("lab_labels"), d.n
        views = d.views()
        centre = lambda a: np.stack([a[y_lab == i].mean(0) for i in range(n)])
        name, symptom, symptom_v, pathogen, pathogen_v = _text_scores(d, views)
        shift, shift_d = d.x.mean(0) - centre(lab).mean(0), x_d.mean(0) - centre(lab_d).mean(0)
        whole = log_softmax(_classifier(lab + shift, y_lab).predict_log_proba(d.x))
        dino = log_softmax(_classifier(lab_d + shift_d, y_lab).predict_log_proba(x_d))
        model = _classifier(lab + views.mean((0, 1)) - centre(lab).mean(0), y_lab)
        in_views = log_softmax(np.stack([model.predict_log_proba(views[:, k]) for k in range(9)], 1).mean(1))
        self.reading = softmax(np.stack([whole, dino, name, symptom, symptom_v, pathogen, pathogen_v, in_views], -1).mean(-1))
        self.anchors, self.anchor_labels = lab + shift, y_lab
        self.class_centres = centre(lab) + shift
        self.teacher = softmax(log_softmax(self._teacher(lab, lab_d, y_lab, x_d, name)) / 3)

    def _teacher(self, lab, lab_d, y_lab, x_d, name, rounds=5):
        """Laboratory classifiers moved to the field in five rounds; given to every rule."""
        n, x = self.data.n, self.data.x
        mean, mean_d = (np.stack([a[y_lab == i].mean(0) for i in range(n)]) for a in (lab, lab_d))
        fit = lambda a, b: _classifier(a, y_lab).predict_log_proba(b)

        def move(p, photos, centres):
            q = softmax(p)
            w = q / (q.sum(0, keepdims=True) + 1e-6)
            keep = q.sum(0) > 1.0
            keep = keep if keep.any() else np.ones(n, bool)
            w = w[:, keep]
            return (w.T @ photos - centres[keep] * w.sum(0)[:, None]).sum(0) / w.sum()

        p = fit(lab, x) + fit(lab_d, x_d) + name
        for _ in range(rounds):
            p = fit(lab + move(p, x, mean), x) + fit(lab_d + move(p, x_d, mean_d), x_d) + name
        return p
