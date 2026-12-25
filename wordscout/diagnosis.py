"""Diagnosis after the search: confusion matrices of one classifier per rule on photos that no rule had checked.

    python -m wordscout.diagnosis vectors/PlantDoc results/PlantDoc.json
"""
import argparse
import json

import numpy as np

from .evidence import WordEvidence
from .photoset import PhotoSet
from .search import State

RULES = ["WordScout", "PCoreSet", "Active search", "PCB-Conf", "PF-MA", "CCMA", "UHerding", "Entropy", "Random"]


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder")
    a.add_argument("results", help="output of wordscout.search; the photos checked by each rule are read from it")
    a.add_argument("--case", default="four")
    o = a.parse_args()
    data = PhotoSet(o.folder)
    evidence = WordEvidence(data).update()
    with open(o.results) as f:
        runs = [r for r in json.load(f) if r["case"] == o.case and r["rule"] in RULES]
    total = {r: [] for r in ["Before the search"] + RULES}
    for seed in sorted({r["seed"] for r in runs}):
        checked = {r["rule"]: np.array(r["checked"]) for r in runs if r["seed"] == seed}
        named, pool, missing, _ = data.draw(seed, o.case)
        used = np.concatenate([named, *checked.values()])
        test = np.flatnonzero(~np.isin(data.group, data.group[used]))         # same test photos for all rules
        state = State(data, evidence, named, pool, missing)
        for rule in total:
            photos = named if rule == "Before the search" else np.r_[named, checked[rule]]
            guess = state.train(photos).predict(data.x[test])
            matrix = np.zeros((data.n, data.n))
            np.add.at(matrix, (data.y[test], guess), 1)
            matrix /= np.maximum(matrix.sum(1, keepdims=True), 1)
            right, present = matrix.diagonal(), np.isin(np.arange(data.n), data.y[test])
            is_missing = np.isin(np.arange(data.n), missing)
            wrong = matrix - np.diag(right)
            row = lambda m: [right[m].mean(), wrong[m][:, is_missing].sum(1).mean(), wrong[m][:, ~is_missing].sum(1).mean()]
            total[rule].append([row(is_missing & present), row(~is_missing & present)])
    print(f"{'':20s}{'missing classes: right, other missing, named':>48s}{'named classes: right, missing, other named':>48s}")
    for rule, v in total.items():
        m = 100 * np.mean(v, 0)
        print(f"{rule:20s}" + "".join(f"{'  '.join(f'{x:5.1f}' for x in line):>48s}" for line in m))


if __name__ == "__main__":
    main()
