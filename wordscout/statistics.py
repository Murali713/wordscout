"""Tables and tests: share of missing classes found, bootstrap intervals, sign-flip tests with Holm's correction.

    python -m wordscout.statistics results/PlantCity.json --ours "WordScout"
"""
import argparse
import json

import numpy as np

REPEATS = 9999


def shares(runs, rule, case, visit):
    """Found (Eq. 1) in per cent for each draw, sorted by seed."""
    chosen = sorted((r for r in runs if r["rule"] == rule and r["case"] == case), key=lambda r: r["seed"])
    return np.array([100 * r["found"][visit - 1] / r["present"] for r in chosen])


def interval(d, rng):
    """95 % bootstrap interval of the mean difference over the draws."""
    return np.percentile(d[rng.integers(0, len(d), (REPEATS, len(d)))].mean(1), [2.5, 97.5])


def sign_flip(d, rng):
    """Two-sided paired sign-flip test."""
    flips = rng.choice([-1, 1], (REPEATS, len(d)))
    return (1 + (np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).sum()) / (REPEATS + 1)


def holm(p):
    """Holm's correction; p is a dictionary."""
    out, largest = {}, 0.0
    for k, name in enumerate(sorted(p, key=p.get)):
        largest = max(largest, min(1.0, p[name] * (len(p) - k)))
        out[name] = largest
    return out


def compare(runs, ours, case, visit=2, seed=0):
    rng = np.random.default_rng(seed)
    others = [r for r in dict.fromkeys(r["rule"] for r in runs) if r != ours]
    own = shares(runs, ours, case, visit)
    mean = {r: shares(runs, r, case, visit).mean() for r in others}
    best = max(mean, key=mean.get)
    lead = own - shares(runs, best, case, visit)
    p = holm({r: sign_flip(own - shares(runs, r, case, visit), rng) for r in others})
    return dict(ours=own.mean(), others=mean, best=best, lead=lead.mean(), interval=interval(lead, rng), largest_p=max(p.values()))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("results")
    a.add_argument("--ours", default="WordScout")
    a.add_argument("--visit", type=int, default=2, help="2: after 14 checked photos")
    o = a.parse_args()
    with open(o.results) as f:
        runs = json.load(f)
    for case in dict.fromkeys(r["case"] for r in runs):
        c = compare(runs, o.ours, case, o.visit)
        print(f"\n{case}: {o.ours} {c['ours']:.1f} %, best other rule {c['best']} {c['others'][c['best']]:.1f} %")
        print(f"  lead {c['lead']:+.1f} points [{c['interval'][0]:.1f}, {c['interval'][1]:.1f}], largest corrected p {c['largest_p']:.4f}")
        for rule, v in sorted(c["others"].items(), key=lambda x: -x[1]):
            print(f"  {rule:28s}{v:6.1f}")


if __name__ == "__main__":
    main()
