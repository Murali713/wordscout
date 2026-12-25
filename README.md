# WordScout

Code for the work *Description-guided active learning for the discovery of unseen crop diseases in field images with a vision–language model*.

WordScout selects field images for annotation by a plant pathologist. It discovers disease classes that have no labelled images. Each class is described by its name, one symptom phrase and the scientific name of its causal agent.

## Folders

| Path | Content |
|---|---|
| `wordscout/method.py` | Offset transfer, feature synthesis, coverage criterion, WordScout and WordScout-L |
| `wordscout/evidence.py` | Text–image matching and hubness correction |
| `wordscout/rules.py` | Compared strategies implemented from their papers: active search, PCB, PCB-Conf, EGAL, PF-MA, CCMA, entropy, random |
| `wordscout/published.py` | Compared strategies that run the code of their authors: PCoreSet (two forms), BADGE, TypiClust, CLUE (two forms), ActiveFT, DropQuery, UHerding |
| `wordscout/photoset.py` | Image sets and random runs |
| `wordscout/search.py` | The search loop, the same for every strategy |
| `wordscout/statistics.py` | Bootstrap intervals, sign-flip tests, Holm's correction |
| `wordscout/diagnosis.py` | Confusion matrices after the search |
| `wordscout/encode.py` | Images and texts to vectors |
| `texts/` | All names, symptoms and causes; `organ` gives the plant part if it is not the leaf |
| `photo_lists/` | Images used, with class and group |
| `vectors/` | Vectors of the images and texts |
| `results/every_run.csv` | Number of unseen classes discovered by every strategy in every run |
| `tests/` | Quick checks of the coverage criterion, the weights and the error bound |

## Start

```sh
pip install -r requirements.txt pytest
sh get_rival_code.sh
python -m pytest tests
```

One run on PlantDoc with all strategies takes about half a minute:

```sh
export OMP_NUM_THREADS=1
python -m wordscout.search vectors/PlantDoc results/try.json --first-seed 5200 --draws 1 --cases four --jobs 1
```

All runs of this work:

```sh
sh reproduce.sh
```

`python -m wordscout.search --help` lists the options. `--average pool` takes the label-free averages from the pool of the run only. `--lab` runs the WordScout-L version. It needs the laboratory vectors named in `wordscout/photoset.py`.

## Seeds

| Image set | Seeds |
|---|---|
| PlantCity | 5000–5039 |
| PlantWild | 5100–5139 |
| PlantDoc | 5200–5239 |
| PlantCity, second sample | 6300–6339 |
| PlantWild-Fruit | 7100–7139 |
| PlantWild-Field | 7200–7239 |
| WordScout-L, PlantWild | 2000–2039 |
| WordScout-L, PlantDoc | 3000–3039 |

## Equal conditions for all strategies

- Every strategy gets the same run, labelled images, pool, vectors, random seed and annotation budget.
- Every compared strategy uses the same classifier. It is trained again after every round.
- Strategies that use a teacher get the image–text probabilities of the class names.
- The class of a pool image is read only after a strategy has queried the image.
- The published code of the compared strategies is not changed.
- The label-free averages use all unlabelled images of a set. The option `--average pool` limits them to the pool.
- WordScout uses symptoms and causes in addition to the names. `--experiment equal` gives the same knowledge to five other strategies.

## Repeatability

Classifiers and random choices depend on the last digits of the computation. These differ between processor types.

- Same processor type: at least 431 of 432 repeated runs on PlantWild and PlantDoc gave the values of `results/every_run.csv` (12 runs per image set, 18 strategies).
- PlantCity: 95 of 108 repeated runs were equal in every round (12 seeds, three scenarios, WordScout, PCoreSet and PCB-Conf). The mean of a strategy after 14 queries changed by at most 0.1 percentage points.
- Other processor type: all 2,160 PlantDoc runs were repeated, and 73 % were equal in every round. The mean of a strategy after 14 queries changed by at most 1.9 percentage points. The mean of WordScout changed by at most 0.3 points.

| PlantDoc, lead after 14 queries | Four | One | Absent |
|---|---|---|---|
| This work | 15.4 | 11.4 | 17.2 |
| Other processor type | 15.8 | 11.6 | 17.2 |

For the WordScout-L version and three compared strategies, the means over 40 runs changed by at most 1.4 points.

## Images

| Set | Source | Licence |
|---|---|---|
| PlantCity | Khan et al., 2025, doi:10.1016/j.dib.2025.112130 | CC BY 4.0 |
| PlantWild | Wei et al., 2024, doi:10.1145/3664647.3680599 | CC BY-NC-ND 4.0 |
| PlantDoc | Singh et al., 2020, doi:10.1145/3371158.3371196 | CC BY 4.0 |

PlantWild-Fruit and PlantWild-Field are the 102 PlantWild classes that were not used in the development. Their classes, texts, seeds and settings were fixed before the test.

`vectors/` holds PlantCity and PlantDoc. PlantWild vectors are not included because of the licence. They can be rebuilt from the original images. The column `path` gives the class folder and the file name of the original set:

```sh
pip install -r requirements-encode.txt
python -m wordscout.encode photos photo_lists/PlantWild.csv <image folder> vectors/PlantWild
python -m wordscout.encode texts  photo_lists/PlantWild.csv texts/PlantWild.json vectors/PlantWild
```

The same two commands with `PlantWild-Fruit` or `PlantWild-Field` build the two additional sets.

The encoder is BioCLIP 2 (`imageomics/bioclip-2` on Hugging Face).

## Licence

The code is released under the MIT licence (see `LICENSE`). The image sets, and the vectors and image lists derived from them, keep the licences of their sources in the table above. The code downloaded by `get_rival_code.sh` keeps the licences of its authors.
