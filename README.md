# WordScout

Code for the work *Description-guided active learning for the discovery of unseen crop diseases in field images with a vision–language model*.

WordScout selects field images for annotation by a plant pathologist. It discovers disease classes that have no labelled images. Each class is described by its name, one symptom phrase and the scientific name of its causal agent.

## Folders

| Path | Content |
|---|---|
| `wordscout/method.py` | Offset transfer, feature synthesis, coverage criterion, WordScout and WordScout-L |
| `wordscout/evidence.py` | Text–image matching and hubness correction |
| `wordscout/rules.py` | Compared strategies implemented from their papers: active search, PCB, PCB-Conf, EGAL, PF-MA, entropy, random |
| `wordscout/published.py` | Compared strategies that run the code of their authors: PCoreSet (two forms), BADGE, TypiClust, CLUE (two forms), ActiveFT, DropQuery, UHerding, CCMA |
| `wordscout/photoset.py` | Image sets and random runs |
| `wordscout/search.py` | The search loop, the same for every strategy |
| `wordscout/statistics.py` | Bootstrap intervals, sign-flip tests, Holm's correction |
| `wordscout/tuning.py` | Tuning of the compared strategies on the development images |
| `wordscout/diagnosis.py` | Confusion matrices after the search |
| `wordscout/encode.py` | Images and texts to vectors |
| `texts/` | All names, symptoms and causes; `organ` gives the plant part if it is not the leaf |
| `photo_lists/` | Images used, with class and group |
| `vectors/` | Vectors of the images and texts |
| `results/every_run.csv` | Number of unseen classes discovered by every strategy in every run |
| `results/published_code_check.csv` | CCMA and PCB: published code against the versions written from the papers |
| `results/ablation_modules.csv` | WordScout with one module removed |
| `results/ablation_descriptions.csv` | WordScout with parts of the description, without local views and without M3 |
| `results/equal_descriptions.csv` | Five strategies with the class descriptions (+D) |
| `results/other_settings.csv` | Other encoders, second PlantCity sample, statistics from the pool only |
| `results/recognition_accuracy.csv` | Accuracy of the classifier trained on the queried images |
| `results/wordscout_l.csv`, `results/wordscout_l_settings.csv` | WordScout-L and its further settings |
| `results/tuned_strategies.csv` | Six strategies after tuning on the development images; settings in `results/tuned_settings.json` |
| `results/published_descriptions.csv` | WordScout with the disease descriptions published by the PlantWild authors |
| `results/computing_time.csv` | Seconds per annotation round on two processor cores, mean of 12 rounds (`python -m wordscout.timing`) |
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

## CCMA and PCB: published code and own version

Both methods were run in two forms: with the published code and with a version written from the paper. The form that was stronger on average is used in the comparison. The numbers are discovery rates (%) after 14 queries, mean of 40 runs.

| Image set | Form | Four | One | Absent |
|---|---|---|---|---|
| PlantCity | CCMA, from the paper | 15.0 | 3.1 | 7.8 |
| PlantCity | CCMA, published, default | 9.0 | 0.7 | 3.2 |
| PlantCity | **CCMA, published, all pool images** | 21.0 | 3.2 | 9.2 |
| PlantCity | PCB, published | 10.8 | 3.8 | 6.8 |
| PlantCity | **PCB, own version** | 25.1 | 16.8 | 24.5 |
| PlantWild | CCMA, from the paper | 8.6 | 2.3 | 3.0 |
| PlantWild | CCMA, published, default | 8.2 | 0.9 | 2.6 |
| PlantWild | **CCMA, published, all pool images** | 15.4 | 1.7 | 7.5 |
| PlantWild | PCB, published | 21.5 | 9.8 | 11.2 |
| PlantWild | **PCB, own version** | 43.3 | 24.7 | 38.5 |
| PlantDoc | CCMA, from the paper | 20.8 | 7.1 | 11.3 |
| PlantDoc | CCMA, published, default | 5.9 | 0.7 | 1.4 |
| PlantDoc | **CCMA, published, all pool images** | 23.1 | 4.4 | 13.1 |
| PlantDoc | PCB, published | 24.9 | 9.3 | 14.2 |
| PlantDoc | **PCB, own version** | 52.3 | 37.0 | 49.2 |
| PlantWild-Fruit | CCMA, from the paper | 21.7 | 4.5 | 13.2 |
| PlantWild-Fruit | CCMA, published, default | 8.5 | 1.1 | 1.6 |
| PlantWild-Fruit | **CCMA, published, all pool images** | 20.1 | 5.6 | 12.5 |
| PlantWild-Fruit | PCB, published | 14.0 | 4.8 | 8.7 |
| PlantWild-Fruit | **PCB, own version** | 42.2 | 26.2 | 41.6 |
| PlantWild-Field | CCMA, from the paper | 7.5 | 2.4 | 4.4 |
| PlantWild-Field | CCMA, published, default | 7.4 | 1.3 | 3.7 |
| PlantWild-Field | **CCMA, published, all pool images** | 9.2 | 2.6 | 5.4 |
| PlantWild-Field | PCB, published | 8.6 | 2.4 | 4.7 |
| PlantWild-Field | **PCB, own version** | 17.2 | 9.1 | 17.1 |

Bold: form used in the comparison.

- CCMA uses the published code with the settings of its file `disagreement.yaml`. One option differs: `subpool_mode` is `none`, so that every pool image is scored. The default first reduces the pool by clustering to about one third and can lose the images of rare classes.
- PCB (published) draws random images when no pool image is predicted as the rarest class. Our PCB skips such classes and therefore finds more classes.

```sh
python -m wordscout.search vectors/PlantDoc results/check.json --first-seed 5200 --experiment code
```

## Tuned strategies and published descriptions

`vectors/PlantCity_development` and `vectors/PlantDoc_development` hold the development images. They are not used in any test.

```sh
python -m wordscout.tuning choose                                                   # 27 settings for each of six strategies
python -m wordscout.tuning test vectors/PlantDoc results/tuned.json --first-seed 5200
```

The published descriptions are 50 sentences per class from `tqwei05/MVPDR`. `get_rival_code.sh` downloads them.

```sh
python -m wordscout.encode published photo_lists/PlantDoc.csv rival_code/MVPDR/gpt_files_plt44/plantdoc_prompts_50_25.json vectors/PlantDoc
python -m wordscout.search vectors/PlantDoc results/published.json --first-seed 5200 --experiment published
```

For PlantWild the file is `plantwild_prompts_50_18.json`.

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

`vectors/` holds PlantCity and PlantDoc with their development images. PlantWild vectors are not included because of the licence. They can be rebuilt from the original images. The column `path` gives the class folder and the file name of the original set:

```sh
pip install -r requirements-encode.txt
python -m wordscout.encode photos photo_lists/PlantWild.csv <image folder> vectors/PlantWild
python -m wordscout.encode texts  photo_lists/PlantWild.csv texts/PlantWild.json vectors/PlantWild
```

The same two commands with `PlantWild-Fruit` or `PlantWild-Field` build the two additional sets.

The encoder is BioCLIP 2 (`imageomics/bioclip-2` on Hugging Face).

## Licence

The code is released under the MIT licence (see `LICENSE`). The image sets, and the vectors and image lists derived from them, keep the licences of their sources in the table above. The code downloaded by `get_rival_code.sh` keeps the licences of its authors.
