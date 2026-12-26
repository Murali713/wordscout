"""The search: four visits, seven photos per visit, the same draw for every rule."""
import argparse
import functools
import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from . import method, rules
from .evidence import COLUMNS, LabEvidence, WordEvidence
from .photoset import CASES, PhotoSet

PHOTOS_PER_VISIT, VISITS = 7, 4


class State:
    """What a rule may use at one visit."""

    def __init__(self, data, evidence, named, pool, missing):
        self.data, self.evidence, self.named, self.missing = data, evidence, named, missing
        self.pool, self.checked = pool.copy(), np.array([], int)
        self._model = None

    known = property(lambda self: np.r_[self.named, self.checked])
    count = property(lambda self: np.bincount(self.data.y[self.checked], minlength=self.data.n))

    @property
    def model(self):
        if self._model is None:
            self._model = self.train(self.known)
        return self._model

    @property
    def open_classes(self):
        found = self.count
        still = np.array([i for i in self.missing if found[i] == 0], int)
        return still if len(still) else self.missing

    def train(self, photos):
        """The classifier of every compared rule: class names (or laboratory photos) and named field photos."""
        e, y = self.evidence, self.data.y[photos]
        count = np.bincount(y, minlength=self.data.n)
        return LogisticRegression(C=30, max_iter=150).fit(
            np.concatenate([e.anchors, self.data.x[photos]]), np.r_[e.anchor_labels, y],
            sample_weight=np.r_[np.ones(len(e.anchor_labels)), 30.0 / count[y]])

    def answer(self, chosen):
        """The expert names the chosen photos."""
        new = self.pool[chosen]
        assert len(set(new.tolist())) == len(chosen)
        self.checked = np.r_[self.checked, new]
        self.pool = np.setdiff1d(self.pool, new)
        self._model = None


def _equal_knowledge(rule):
    """Gives another rule the classifier H and the reading Q of the WordScout."""
    def run(state, b, rng):
        from . import published
        d, e = state.data, state.evidence
        model = method.classifier_with_imagined_photos(d.x[state.known], d.y[state.known], e.word_vectors, rng)
        h = model.predict_proba(d.x[state.pool])
        if rule in ("PCoreSet", "PCoreSet-CB"):
            pick = published.pcoreset if rule == "PCoreSet" else published.pcoreset_balanced
            return pick(state, b, rng, p_pool=h, p_known=model.predict_proba(d.x[state.known]), teacher=e.reading)
        return getattr(rules, rule)(state, b, rng, p=(h + e.reading[state.pool]) / 2)
    return run


def _pf_ma_equal(state, b, rng):
    """PF-MA with H and Q; the seed is drawn before the imagined photos, as for all recent rules."""
    d, e = state.data, state.evidence
    rng.integers(2**31 - 1)
    model = method.classifier_with_imagined_photos(d.x[state.known], d.y[state.known], e.word_vectors, rng)
    p = (model.predict_proba(d.x[state.pool]) + e.reading[state.pool]) / 2
    return rules.pf_ma(state, b, np.random.default_rng(0), p=p)


def all_rules():
    from . import published as pub
    return {
        "WordScout": method.words_only,
        "PF-MA": rules.pf_ma, "CCMA": pub.ccma, "UHerding": pub.uncertainty_herding,
        "PCoreSet": pub.pcoreset, "PCoreSet-CB": pub.pcoreset_balanced, "DropQuery": pub.dropquery,
        "PCB-Conf": rules.balanced_surest, "PCB": rules.balanced, "ActiveFT": pub.activeft,
        "TypiClust": pub.typiclust, "CLUE, T=0.1": pub.clue_01, "CLUE, T=1": pub.clue, "BADGE": pub.badge,
        "EGAL": rules.egal, "Active search": rules.active_search, "Entropy": rules.entropy, "Random": rules.random_choice,
    }


def equal_rules():
    return {"PCoreSet +D": _equal_knowledge("PCoreSet"), "PCoreSet-CB +D": _equal_knowledge("PCoreSet-CB"),
            "PCB-Conf +D": _equal_knowledge("balanced_surest"), "Active search +D": _equal_knowledge("active_search"),
            "PF-MA +D": _pf_ma_equal}


def code_rules():
    """CCMA and PCB: published code against the version written from the paper."""
    from . import published as pub
    setting = lambda subpool, own: functools.partial(pub.ccma, subpool=subpool, own_teacher=own)
    return {
        "CCMA, from the paper": rules.ccma_from_paper,
        "CCMA, published, clusters, shared teacher": setting("full", False),
        "CCMA, published, whole pool, shared teacher": setting("none", False),
        "CCMA, published, clusters, own teacher": setting("full", True),
        "CCMA": pub.ccma,
        "PCB": rules.balanced, "PCB, published": pub.pcb,
    }


def one_draw(data, evidence, seed, case, chosen_rules, average="set", texts="all texts"):
    named, pool, missing, present = data.draw(seed, case)
    if isinstance(evidence, WordEvidence) and (average == "pool" or not hasattr(evidence, "anchors")):
        evidence.update(pool if average == "pool" else None)
    if isinstance(evidence, WordEvidence):
        evidence.set_texts(texts, pool if average == "pool" else None)
    out = []
    for name, rule in chosen_rules.items():
        rng = np.random.default_rng([seed, 5])               # the same random stream for every rule
        state, found = State(data, evidence, named, pool, missing), []
        for _ in range(VISITS):
            state.answer(np.asarray(rule(state, PHOTOS_PER_VISIT, rng)))
            found.append(len(set(data.y[state.checked]) & set(present)))
        out.append(dict(rule=name, seed=int(seed), case=case, texts=texts, average=average, found=found, present=len(present),
                        checked=state.checked.tolist()))
    return out


def _worker(folder, lab, seeds, case, names, experiment, average):
    data = PhotoSet(folder)
    evidence = LabEvidence(data) if lab else WordEvidence(data)
    if experiment == "published":                            # published descriptions in place of the symptom phrases of this work
        data.words = data.words.copy()
        data.words[:, 1] = data.read("words_published")
        evidence = WordEvidence(data)
    out = []
    for seed in seeds:
        if experiment == "published":
            for texts in ("all texts", "names and symptoms"):
                out += one_draw(data, evidence, seed, case, {"WordScout, published": method.words_only}, average, texts)
            continue
        if experiment == "parts":
            for texts in COLUMNS:
                out += one_draw(data, evidence, seed, case, {"WordScout": method.words_only}, average, texts)
            without = lambda **k: functools.partial(method.words_only, **k)
            out += one_draw(data, evidence, seed, case, {
                "without M3 (Q)": without(use_reading=False), "without M4 (coverage)": without(cover=False),
                "without offset transfer": without(transfer=False), "without hubness correction": without(correct=False),
                "without transfer and hubness correction": without(transfer=False, correct=False)}, average)
            continue
        table = {"equal": equal_rules, "code": code_rules}.get(experiment, all_rules)()
        if lab:
            table = {"WordScout-L": method.lab_and_words, **{k: v for k, v in table.items() if k not in ("WordScout", "EGAL")}}
        out += one_draw(data, evidence, seed, case, {k: v for k, v in table.items() if not names or k in names}, average)
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", help="folder with the vectors of one photo set")
    a.add_argument("output", help="json file for the results")
    a.add_argument("--first-seed", type=int, required=True)
    a.add_argument("--draws", type=int, default=40)
    a.add_argument("--cases", nargs="+", default=list(CASES))
    a.add_argument("--rules", nargs="*", default=[], help="names of rules; all rules if left out")
    a.add_argument("--experiment", choices=["main", "equal", "parts", "code", "published"], default="main")
    a.add_argument("--average", choices=["set", "pool"], default="set", help="photos used for the label-free averages")
    a.add_argument("--lab", action="store_true", help="WordScout-L and its comparison")
    a.add_argument("--jobs", type=int, default=2)
    o = a.parse_args()
    seeds = range(o.first_seed, o.first_seed + o.draws)
    parts = [(case, list(seeds)[k :: o.jobs]) for case in o.cases for k in range(o.jobs)]
    done = Parallel(n_jobs=o.jobs)(delayed(_worker)(o.folder, o.lab, s, case, o.rules, o.experiment, o.average) for case, s in parts if s)
    runs = sorted(sum(done, []), key=lambda r: (r["case"], r["seed"]))
    with open(o.output, "w") as f:
        json.dump(runs, f)
    for case in o.cases:
        print(case)
        for rule in dict.fromkeys((r["rule"], r["texts"]) for r in runs):
            share = np.mean([[100 * v / r["present"] for v in r["found"]] for r in runs if (r["rule"], r["texts"]) == rule and r["case"] == case], 0)
            print(f"  {rule[0]:26s}{rule[1]:22s}" + "".join(f"{v:7.1f}" for v in share))


if __name__ == "__main__":
    main()
