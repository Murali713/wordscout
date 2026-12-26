"""Turns photos and texts into vectors. Needed only to rebuild the files in vectors/.

    python -m wordscout.encode photos  photo_lists/PlantCity.csv  <photo folder>  vectors/PlantCity
    python -m wordscout.encode texts   photo_lists/PlantCity.csv  texts/PlantCity.json  vectors/PlantCity
    python -m wordscout.encode published photo_lists/PlantDoc.csv rival_code/MVPDR/gpt_files_plt44/plantdoc_prompts_50_25.json vectors/PlantDoc

The model weights are downloaded from Hugging Face (imageomics/bioclip-2) at the first run.
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np
import open_clip
import pandas as pd
import torch

from .common import unit

MODEL = "hf-hub:imageomics/bioclip-2"
MEAN, STD = np.float32([0.48145466, 0.4578275, 0.40821073]), np.float32([0.26862954, 0.26130258, 0.27577711])
NAME_FORMS = ["a photo of a {}.", "a close-up photo of a {}.", "a photo of a {} in the field."]
SENTENCE_FORMS = NAME_FORMS + [
    "a picture of a {}.", "a photograph of a {}.", "an image of a {}.", "a bright photo of a {}.", "a dark photo of a {}.",
    "a blurry photo of a {}.", "a photo of one {}.", "a photo of the {}.", "a cropped photo of a {}.", "a good photo of a {}.",
    "a photo of a small {}.", "a photo of a large {}.", "a phone photo of a {}.", "a {} on a plant.", "a {} in a crop field.",
    "a {} seen from close by.", "a {}."]


def load_model():
    return open_clip.create_model(MODEL).eval()


@torch.no_grad()
def encode_images(model, images):
    x = torch.from_numpy((np.stack(images).astype(np.float32) / 255 - MEAN) / STD).permute(0, 3, 1, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return model.encode_image(x).float().numpy()


def resize(image):
    way = cv2.INTER_AREA if min(image.shape[:2]) > 224 else cv2.INTER_CUBIC
    return cv2.resize(image, (224, 224), interpolation=way)


def close_ups(image):
    """Nine square views of 0.45 of the short side on a 3 x 3 grid."""
    h, w = image.shape[:2]
    s = int(0.45 * min(h, w))
    top, left = [int((h - s) * f) for f in (0, 0.5, 1)], [int((w - s) * f) for f in (0, 0.5, 1)]
    return [resize(image[a:a + s, b:b + s]) for a in top for b in left]


def photos(list_file, folder, out):
    os.makedirs(out, exist_ok=True)
    model, whole, views = load_model(), [], []
    for k, path in enumerate(pd.read_csv(list_file)["path"]):
        image = cv2.cvtColor(cv2.imdecode(np.fromfile(os.path.join(folder, path), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        whole.append(encode_images(model, [cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)])[0])
        views.append(encode_images(model, close_ups(image)).astype(np.float16))
        if k % 100 == 0:
            print(k, "photos", flush=True)
    np.save(os.path.join(out, "photos.npy"), np.stack(whole))
    np.save(os.path.join(out, "views.npy"), np.stack(views))
    shutil.copy(list_file, os.path.join(out, "photos.csv"))


def sentences(entry):
    """Name, symptom and pathogen sentences of one class."""
    crop, latin, label = entry["crop"], entry["crop_latin"], entry["label"]
    names = [f.format(label) for f in NAME_FORMS]
    if entry["healthy"]:
        return (names, [f"a photo of a {crop} leaf with even green color and no spots.", f"a clean green {crop} leaf.", f"a healthy {crop} leaf."],
                [f"a photo of {latin}.", f"healthy {latin}.", f"a photo of {latin} with common name {crop}."])
    disease, cause, signs = entry["disease"], entry["cause"], entry["symptoms"]
    part = f"{crop} {entry.get('organ', 'leaf')}"                             # plant part shown by the symptom
    return (names, [f"a photo of a {part} with {signs}.", f"{signs} on a {part}.", f"a {part} with {disease}, showing {signs}."],
            [f"a photo of {cause}.", f"{cause} on {latin}.", f"a photo of {latin} infected with {cause}.", f"a photo of {cause} with common name {disease}."])


@torch.no_grad()
def texts(list_file, text_file, out):
    os.makedirs(out, exist_ok=True)
    model, tokens = load_model(), open_clip.get_tokenizer(MODEL)
    with open(text_file) as f:
        entries = json.load(f)
    classes = sorted(pd.read_csv(list_file)["class"].unique())
    vector = lambda sentence: unit(model.encode_text(tokens(sentence)).float().numpy())
    np.save(os.path.join(out, "names.npy"), np.concatenate([vector([f.format(entries[c]["label"]) for f in SENTENCE_FORMS]) for c in classes]))
    np.save(os.path.join(out, "words.npy"), np.stack([[unit(vector(s).mean(0)) for s in sentences(entries[c])] for c in classes]))


@torch.no_grad()
def published(list_file, text_file, out):
    """Vector of the disease descriptions published by the PlantWild authors (MVPDR, 50 sentences per class)."""
    model, tokens = load_model(), open_clip.get_tokenizer(MODEL)
    with open(text_file) as f:
        entries = {k.lower().replace("_", " "): v for k, v in json.load(f).items()}
    table = pd.read_csv(list_file)
    other = {"soyabean leaf": "soybean leaf", "bell pepper bacterial spot": "bell pepper leaf spot"}
    rows = []
    for name in sorted(table["class"].unique()):
        folder = table.path[table["class"] == name].iloc[0].split("/")[0]                  # PlantWild: name of the original class
        for key in (name, folder):
            key = key.lower().replace("_", " ")
            key = key if key in entries else other.get(key, key)
            if key in entries:
                break
        rows.append(unit(unit(model.encode_text(tokens(entries[key])).float().numpy()).mean(0)))
    np.save(os.path.join(out, "words_published.npy"), np.stack(rows))


if __name__ == "__main__":
    {"photos": photos, "texts": texts, "published": published}[sys.argv[1]](*sys.argv[2:])
