"""One set of field photos: vectors, classes, texts, and the random draws of the test."""
import os

import numpy as np
import pandas as pd

from .common import unit

# case: (photos of each missing class in the pool, share of missing classes that do not occur)
CASES = {"four": (4, 0.0), "one": (1, 0.0), "absent": (2, 0.5)}


class PhotoSet:
    """Reads a folder with these files.

    photos.csv        path, class, group (photos of the same picture share a group)
    photos.npy        BioCLIP 2 vector of each photo                 (photos, d)
    views.npy         vectors of nine close-up views of each photo   (photos, 9, d)
    names.npy         each class name in 20 sentence forms           (classes * 20, d)
    words.npy         name, symptom and pathogen vector per class    (classes, 3, d)

    The laboratory folder of WordScout-L also has
    photos_dino.npy, lab.npy, lab_dino.npy and lab_labels.npy.
    """

    def __init__(self, folder):
        table = pd.read_csv(os.path.join(folder, "photos.csv"))
        self.folder = folder
        self.classes = sorted(table["class"].unique())
        self.n = len(self.classes)
        number = {c: i for i, c in enumerate(self.classes)}
        self.y = table["class"].map(number).to_numpy()
        self.group = table["group"].to_numpy()
        self.path = table["path"].tolist()
        self.crop = np.array([c.split()[0].replace("Bell_pepper", "Pepper").lower() for c in self.classes])
        self.x = unit(self.read("photos"))
        self.words = self.read("words")
        self.names = self.read("names")
        self.name_labels = np.repeat(np.arange(self.n), len(self.names) // self.n)

    def read(self, name):
        return np.load(os.path.join(self.folder, name + ".npy"))

    def views(self):
        return unit(self.read("views").astype(np.float32))

    def draw(self, seed, case, named_per_class=10):
        """Random draw of the test. Labels are used here and for the answers of the expert only.

        Returns the named photos, the pool, the missing classes, and the missing classes that occur in the pool.
        """
        per_class, share_absent = CASES[case]
        rng = np.random.default_rng([seed, 78])
        has_photos = np.zeros(self.n, bool)
        for crop in sorted(set(self.crop)):
            order = rng.permutation(np.flatnonzero(self.crop == crop))
            half = len(order) // 2 if len(order) > 1 else int(rng.random() < 0.5)
            has_photos[order[:half]] = True
        photos = np.arange(len(self.y))
        named = np.concatenate([rng.permutation(photos[self.y == i])[:named_per_class] for i in np.flatnonzero(has_photos)])
        pool = photos[~np.isin(self.group, self.group[named])]
        missing = np.flatnonzero(~has_photos)
        absent = rng.permutation(missing)[: int(round(share_absent * len(missing)))]
        removed = np.concatenate([rng.permutation(pool[self.y[pool] == i])[(0 if i in absent else per_class):] for i in missing])
        return named, np.setdiff1d(pool, removed), missing, np.setdiff1d(missing, absent)
