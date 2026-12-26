"""Tuning of the six strongest compared rules on the development images, and their test with the chosen settings.

    python -m wordscout.tuning choose                                   -> results/tuned_settings.json
    python -m wordscout.tuning test vectors/PlantDoc out.json --first-seed 5200

27 settings per rule: strength C of the classifier, weight of the class-name teacher, and sharpness of the teacher.
The default of the main comparison is C = 30, weight 0.5, sharpness 1. The development images are not used in any test.
"""
import argparse
import itertools
import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from . import rules
from .common import log_softmax, softmax, unit
from .photoset import CASES, PhotoSet
from .search import PHOTOS_PER_VISIT, VISITS, State

GRID = list(itertools.product((3, 30, 300), (0.25, 0.5, 0.75), (0.5, 1.0, 2.0)))
RULES = ["PCB-Conf", "PCB", "Active search", "PF-MA", "PCoreSet", "PCoreSet-CB"]
DEVELOPMENT = ["vectors/PlantCity_development", "vectors/PlantDoc_development"]
SETTINGS = "results/tuned_settings.json"


class NameEvidence:
    """The part of WordEvidence that the compared rules use: class names only."""

    def __init__(self, d):
        names = unit(d.names)
        mean = np.stack([names[d.name_labels == i].mean(0) for i in range(d.n)])
        shift, per_class = d.x.mean(0) - mean.mean(0), len(names) // d.n
        whole = LogisticRegression(C=100, max_iter=400).fit(names + shift, d.name_labels).predict_log_proba(d.x)
        text = unit(np.stack([names[per_class * i: per_class * i + 3].mean(0) for i in range(d.n)]))
        self.log_teacher = 0.5 * (log_softmax(whole) + log_softmax(100 * d.x @ text.T))
        self.teacher = softmax(self.log_teacher)
        self.anchors, self.anchor_labels = names + shift, d.name_labels
        self.class_centres = np.stack([self.anchors[d.name_labels == i].mean(0) for i in range(d.n)])


class TunedState(State):
    strength = 30

    def train(self, photos):
        e, y = self.evidence, self.data.y[photos]
        count = np.bincount(y, minlength=self.data.n)
        return LogisticRegression(C=self.strength, max_iter=150).fit(
            np.concatenate([e.anchors, self.data.x[photos]]), np.r_[e.anchor_labels, y],
            sample_weight=np.r_[np.ones(len(e.anchor_labels)), 30.0 / count[y]])


def choose_photos(rule, state, rng, weight, sharpness):
    x, teacher = state.data.x, softmax(sharpness * state.evidence.log_teacher)
    mixed = lambda photos: (1 - weight) * state.model.predict_proba(x[photos]) + weight * teacher[photos]
    b = PHOTOS_PER_VISIT
    if rule.startswith("PCoreSet"):
        from . import published
        p = np.zeros_like(teacher)
        p[state.pool], p[state.known] = mixed(state.pool), mixed(state.known)
        pick = published.pcoreset if rule == "PCoreSet" else published.pcoreset_balanced
        return pick(state, b, rng, p_pool=p[state.pool], p_known=p[state.known], teacher=p)
    pick = {"PCB-Conf": rules.balanced_surest, "PCB": rules.balanced, "Active search": rules.active_search, "PF-MA": rules.pf_ma}[rule]
    return pick(state, b, rng, p=mixed(state.pool))


def one_run(data, evidence, seed, case, rule, setting, visits):
    strength, weight, sharpness = setting
    named, pool, missing, present = data.draw(seed, case)
    state, rng, found = TunedState(data, evidence, named, pool, missing), np.random.default_rng([seed, 5]), []
    state.strength = strength
    for _ in range(visits):
        state.answer(np.asarray(choose_photos(rule, state, rng, weight, sharpness)))
        found.append(len(set(data.y[state.checked]) & set(present)))
    return dict(rule=rule, setting=list(setting), seed=int(seed), case=case, found=found, present=len(present))


def _worker(folder, case, seeds, settings, visits):
    data = PhotoSet(folder)
    evidence = NameEvidence(data)
    return [dict(one_run(data, evidence, s, case, r, g, visits), set=folder) for s in seeds for r in RULES for g in settings[r]]


def _all(folders, seeds, settings, visits, jobs):
    parts = [(f, c, list(seeds)[k::jobs]) for f in folders for c in CASES for k in range(jobs)]
    return sum(Parallel(n_jobs=jobs)(delayed(_worker)(f, c, s, settings, visits) for f, c, s in parts if s), [])


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("step", choices=["choose", "test"])
    a.add_argument("folder", nargs="?")
    a.add_argument("output", nargs="?")
    a.add_argument("--first-seed", type=int, default=9000)
    a.add_argument("--draws", type=int)
    a.add_argument("--jobs", type=int, default=2)
    o = a.parse_args()
    if o.step == "choose":
        runs = _all(DEVELOPMENT, range(9000, 9000 + (o.draws or 10)), {r: GRID for r in RULES}, 2, o.jobs)
        best = {}
        for rule in RULES:
            mean = {g: np.mean([100 * r["found"][1] / r["present"] for r in runs if r["rule"] == rule and tuple(r["setting"]) == g]) for g in GRID}
            best[rule] = max(mean, key=mean.get)
            print(f"{rule:15s} default {mean[30, 0.5, 1.0]:.1f}   best {mean[best[rule]]:.1f} with {best[rule]}")
        with open(SETTINGS, "w") as f:
            json.dump(best, f, indent=1)
        return
    with open(SETTINGS) as f:
        best = {r: [tuple(g)] for r, g in json.load(f).items()}
    runs = _all([o.folder], range(o.first_seed, o.first_seed + (o.draws or 40)), best, VISITS, o.jobs)
    with open(o.output, "w") as f:
        json.dump(runs, f)
    for case in CASES:
        print(case, {r: round(float(np.mean([100 * v["found"][1] / v["present"] for v in runs if v["rule"] == r and v["case"] == case])), 1) for r in RULES})


if __name__ == "__main__":
    main()
