"""Computing time of one annotation round (training of the classifier and choice of seven photos).

    OMP_NUM_THREADS=2 python -m wordscout.timing vectors/PlantDoc --first-seed 5200

The vectors of the photos are read from disk, so their extraction is not included.
"""
import argparse
import time

import numpy as np

from .evidence import WordEvidence
from .photoset import PhotoSet
from .search import PHOTOS_PER_VISIT, VISITS, State, all_rules

NAMES = ("PCoreSet", "PCB-Conf", "Active search", "PF-MA", "UHerding", "CCMA", "WordScout")

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder")
    a.add_argument("--first-seed", type=int, required=True)
    a.add_argument("--draws", type=int, default=3)
    a = a.parse_args()
    data = PhotoSet(a.folder)
    start = time.perf_counter()
    evidence = WordEvidence(data)
    evidence.update()
    evidence.set_texts("all texts")
    print(f"matching module, once: {time.perf_counter() - start:.1f} s")
    rules, spent = all_rules(), {k: [] for k in NAMES}
    for seed in range(a.first_seed, a.first_seed + a.draws):
        known, pool, missing, _ = data.draw(seed, "four")
        for k in NAMES:
            state, rng = State(data, evidence, known, pool, missing), np.random.default_rng([seed, 5])
            for _ in range(VISITS):
                start = time.perf_counter()
                chosen = np.asarray(rules[k](state, PHOTOS_PER_VISIT, rng))
                spent[k].append(time.perf_counter() - start)
                state.answer(chosen)
    for k in NAMES:
        print(f"{k:14s} {np.mean(spent[k]):.2f} s per round")
