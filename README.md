# EEG artifact classification

Can we tell *which* non-brain signal is in an EEG recording (a blink, an eye movement, a head turn, a jaw clench,
a swallow, ...) in a person the model has never seen? And can we do it with a few sensors, as on a consumer headband?

The approach is deliberately simple: on an open, hand-annotated dataset, 23 hand-made measures per window,
then a standard classifier. Every result is
measured on people held out from training.

**Headline results** (14 artifact types, scored the way the dataset's authors score):
- An SVM on the 23 measures reaches **78.7 % accuracy**. The authors report **79.7 %** for their CNN-Transformer.
- Adding 8 measures designed for tongue and swallow lifts it to **80.2 %** (balanced accuracy 0.711 → 0.748,
  up in 5 of 5 folds). Swallow recall rises from 0.42 to 0.56.
- On the same people and folds, CNN-Transformers trained on the raw signal reach 70.7 % (replica of the authors'
  model) and 75.1–76.0 % (an improved version). The SVM wins in 4–5 of 5 folds.

## Data

[PhysioMotion Artifact](https://openneuro.org/datasets/ds006386) (OpenNeuro ds006386, *Scientific Data* 2026):
- 30 healthy adults, 59 EEG sensors at 1000 Hz, 6 runs each of the same cued protocol (58 h in total).
- Two annotators marked every artifact event: start, stop, type and affected channels.

Annotation coverage is incomplete: swallow is marked in 73 of 180 runs and tongue in 69. An unmarked window is
therefore never used as a "no artifact" class.

**Split.** [`split.json`](split.json) was fixed before any data was read (seed 11): 20 development people and 10 locked
people. The locked test has **not** been run; every number below comes from the 20 development people.

## Method

| Step | What | File |
|---|---|---|
| 1. Signal | 0.1–100 Hz band-pass, 50 Hz notch, resample to 250 Hz, average reference | `prep.py` |
| 2. Windows | 1 s windows, 0.5 s step. A window takes a type if that type covers ≥ 0.2 s of it or a whole event lies inside it; windows that qualify for two types are dropped | `prep.py` |
| 3. Measures | 23 per window: 7 detection measures (frontal amplitude, left–right eye difference, temporal and frontal fast activity, slow power, slow left–right and front–back), band RMS (eye 0.5–15 Hz, muscle 20–100 Hz, slow 0.1–2 Hz) in 5 scalp regions, and frontal skew | `prep.py` |
| 4. Inputs | log(measure ÷ the person's calm level), where calm is the median over eyes-open rest in the same run | `classify.py` |
| 5. Models | Chance; a one-measure rule (baseline); logistic regression; RBF SVM; random forest. All are class-weighted, tuned in an inner loop grouped by person | `classify.py` |
| 6. Evaluation | 5-fold cross-validation grouped by person (StratifiedGroupKFold), balanced accuracy, bootstrap intervals over people | `classify.py` |

Three sensor layouts:
- **cap:** all 59 sensors.
- **six:** Fp1, Fp2, Cz, Pz, T7, T8, a six-sensor headset.
- **muse:** AF7, AF8, TP7, TP8, closest to a Muse 2.

There is no trained-weights file. The models are scikit-learn classifiers that refit in seconds from the measures.

## Results (development people, balanced accuracy)

Tasks:
- **T8:** rest plus 7 common types (blink, eyes left–right, eyes up–down, head turn, head nod, jaw clench, eyebrow raise).
- **T4:** rest, eye, head, jaw.
- **T7:** 7 types (swallow instead of eyebrow, no rest).
- **T14:** all 14 artifact labels, including tongue, swallow and combinations.

| Layout | Task | Chance | Rule | Logistic regression | SVM | Random forest |
|---|---|---|---|---|---|---|
| cap (59) | T8 | 0.13 | 0.46 | **0.88** | 0.88 | 0.86 |
| cap (59) | T4 | 0.25 | 0.59 | 0.90 | **0.91** | 0.89 |
| cap (59) | T7 | 0.14 | 0.42 | **0.83** | 0.83 | 0.80 |
| cap (59) | T14 | 0.07 | 0.27 | **0.67** | 0.66 | 0.63 |
| six | T8 | 0.13 | 0.45 | **0.83** | 0.82 | 0.79 |
| six | T4 | 0.25 | 0.60 | 0.84 | **0.85** | 0.83 |
| six | T7 | 0.14 | 0.41 | **0.76** | 0.76 | 0.72 |
| muse (4) | T8 | 0.13 | 0.36 | **0.73** | 0.72 | 0.69 |
| muse (4) | T4 | 0.25 | 0.54 | 0.83 | **0.84** | 0.82 |
| muse (4) | T7 | 0.14 | 0.39 | 0.67 | **0.69** | 0.66 |

Per-person results, intervals and confusion matrices are in [`results/dev.json`](results/dev.json).

**Where it fails:**
- Full cap, T8: vertical eye movement is confused with blink, and head turn with horizontal eye movement.
- Four sensors: head nod is often called rest, and jaw clench is often called eyebrow raise.

## Comparison with the dataset's authors

The authors report 79.7 % accuracy on 14 types with a CNN-Transformer. Their setup differs from ours in three ways:
- **Windows:** 3 s, cut from the start of each annotated event.
- **Score:** plain accuracy rather than balanced accuracy.
- **Folds:** GroupKFold(5) by person.

`windows_authors.py` recuts the data exactly as their code does (`classification/Preprocess_and_Segment.py` in
[their repo](https://github.com/JiangweiYu221/PhysioMotion_Artifact)). `compare_authors.py` then scores our models with their fold scheme.

| Model | Window | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|---|
| Authors' CNN-Transformer (30 people) | 3 s | **0.797** | not published | not published |
| SVM, 23 measures (20 people) | 3 s | **0.787 ± 0.035** | 0.711 | 0.667 |
| Logistic regression | 3 s | 0.775 ± 0.040 | 0.723 | 0.662 |
| SVM | 1 s | 0.777 ± 0.042 | 0.711 | 0.612 |
| Chance | 3 s | 0.151 | 0.067 | 0.066 |

What this shows:
- The apparent gap between our 0.67 and their 79.7 % came mostly from the metric: plain accuracy is lifted by blink,
  which is 34 % of the windows. Cutting the windows their way adds about 0.05 balanced accuracy.
- Window length barely matters.
- The remaining errors are tongue (recall 0.52), swallow (0.43) and their combinations with eyebrow (0.38–0.45).
  Eye movements (0.96) and blink (0.90) are easy.

## New measures for tongue and swallow

With the 23 measures, tongue (recall 0.52) and swallow (0.43) were the weakest types, and none of the 23 targets them.
[`PROTOCOL_new_measures.md`](PROTOCOL_new_measures.md) fixed 8 new measures from their physiology before they were
computed:
- **Tongue:** slow (0.5–4 Hz) power low on the head, relative to the forehead and the top, and the share of slow
  activity in one broad spatial component.
- **Swallow:** fast (20–100 Hz) muscle power on the lower back of the head, relative to the temples, and how bursty
  and how long the muscle activity is.

`features_v2.py` computes them on the authors' 3-s windows, together with 295 generic band powers (5 bands × 59
sensors) that involve no knowledge of artifacts. `compare_v2.py` scores four input sets on fixed person folds
([`folds.json`](folds.json)):

| Inputs | Model | Accuracy | Balanced accuracy | Macro F1 | Tongue | Swallow | Swallow + eyebrow |
|---|---|---|---|---|---|---|---|
| A: original 23 | SVM | 0.787 ± 0.035 | 0.711 | 0.667 | 0.52 | 0.42 | 0.45 |
| A: original 23 | Logistic regression | 0.775 ± 0.040 | 0.723 | 0.661 | 0.50 | 0.61 | n/a |
| **B: original + 8 new** | SVM | **0.802 ± 0.031** | **0.748** | **0.701** | 0.54 | **0.56** | **0.58** |
| **B: original + 8 new** | Logistic regression | **0.803 ± 0.041** | **0.766** | **0.705** | 0.57 | **0.70** | n/a |
| C: generic 295 band powers | SVM | 0.805 ± 0.039 | 0.737 | 0.700 | 0.56 | 0.42 | 0.47 |
| D: original 23, no calm normalisation | SVM | 0.797 ± 0.052 | 0.731 | 0.687 | 0.49 | 0.42 | 0.36 |

What this shows:
- **The new measures help swallow, and tongue only slightly.** B beats A in balanced accuracy in all 5 folds
  (+0.036 SVM, +0.044 logistic regression). Tongue stalls near 0.55 with every input set. The cap has no neck or
  mastoid sensors, so the limit is probably the signal, not the measures.
- **Expert design is not what drives the overall score.** Generic band powers reach the same accuracy. What the
  targeted measures add is swallow.
- **Calm normalisation makes little difference** on these windows.

## CNN-Transformers on the same data

`cnn_train.py` trains networks on the raw 125 Hz signal (59 sensors), with the same windows, types and test folds.
Early stopping and the learning rate use 3 validation people taken from each fold's training people.
- **Replica:** the authors' `CNNTransformerModel`, their class weights, Adam.
- **Improved:** temporal convolution, then spatial convolution over all sensors, then a 2-layer transformer;
  AdamW, cosine schedule, label smoothing, amplitude and noise augmentation.
- **Improved + calibration:** each sensor divided by its level during the run's eyes-open rest.

| Model | Accuracy | Balanced accuracy | Macro F1 | Accuracy if the epoch is picked on the test people |
|---|---|---|---|---|
| Replica | 0.707 ± 0.036 | 0.629 | 0.589 | 0.730 |
| Improved | 0.751 ± 0.046 | 0.635 | 0.601 | 0.771 |
| Improved + calibration | 0.760 ± 0.037 | 0.636 | 0.606 | 0.763 |
| *SVM, original + 8 new measures* | *0.802 ± 0.031* | *0.748* | *0.701* | n/a |

What this shows:
- **On equal terms the measures win.** The SVM beats the replica in 5 of 5 folds and the improved networks in 4 of 5.
  The gap is largest in balanced accuracy, i.e. on the rare types (eyebrow, swallow and their combinations).
- **Picking the stopping epoch on the test people adds about 2 points.** The authors' final training does this
  (`val_loader=test_loader`), so their 79.7 % probably carries a similar bias.
- **Our replica is below their 79.7 %.** It trains on 13 people per fold (they had about 24), uses a 3-value learning-rate
  grid instead of a 30-trial search, and a 125 Hz copy of the signal decimated without an anti-alias filter instead of
  their bipolar, 0.5–150 Hz input. This does not show their number is wrong. It shows that with this much data the
  measures are the better choice.
- **Fairness:** the SVM fits on all 16 training people per fold, the networks on 13. The networks were run with one
  seed. A larger search could close part of the gap.

Per-fold scores, per-type recalls and training curves are in [`results/compare_v2.json`](results/compare_v2.json) and
[`results/cnn_results.json`](results/cnn_results.json).

## Limits

- The artifacts are cued and exaggerated, recorded in a lab. Everyday artifacts are smaller and overlap.
- Windows are cut where an artifact is already marked. This is type classification, not detection.
- One dataset from one lab, 30 young adults. It is not pooled with other data.
- The authors' 79.7 % is taken from the paper's summary. Their exact averaging was not checked.
- The new measures were designed knowing tongue and swallow were the weak types (but not tuned on scores).
- All numbers are from development people. The 10 locked people are still unseen.

## Reproduce

```bash
pip install -r requirements.txt
python prep.py                 # downloads each run from OpenNeuro, writes data/windows.csv.gz (~25 GB streamed, 220 MB out)
python classify.py dev         # results/dev.json   (all layouts; or: python classify.py dev muse)
python windows_authors.py      # data/windows_authors.csv.gz (development people only)
python compare_authors.py      # results/compare_authors.json
python features_v2.py          # data/features_v2.parquet (new and generic measures, development people only)
python compare_v2.py           # results/compare_v2.json
python cnn_train.py --seeds=1  # results/cnn_results.json (GPU; reads data/raw125 and data/events from prep.py)
```

`prep.py`, `windows_authors.py` and `features_v2.py` stream about 25 GB of raw recordings. They were run on a Kaggle
CPU kernel (`PREP_WORKERS` sets the number of parallel processes). `cnn_train.py` ran on one Kaggle T4 GPU in under an hour
for the three variants. The classification steps take a few minutes on a laptop.

## Files

| File | Purpose |
|---|---|
| `prep.py` | Download, filtering, windowing, labelling, the 23 measures, sensor layouts |
| `classify.py` | Inputs, rule baseline, models, grouped cross-validation, all tasks |
| `windows_authors.py` | Windows cut the authors' way (3 s and 1 s) |
| `compare_authors.py` | Scores our models with the authors' fold scheme and metrics |
| `features_v2.py` | The 8 tongue/swallow measures and 295 generic band powers on the authors' windows |
| `compare_v2.py` | Scores input sets A–D on the fixed folds |
| `cnn_train.py` | Replica and improved CNN-Transformers on the raw signal, same folds |
| `folds.json` | Test people of each of the 5 folds, shared by `compare_v2.py` and `cnn_train.py` |
| `split.json` | Development and locked people |
| `PROTOCOL.md` | Plan written before modelling |
| `PROTOCOL_new_measures.md` | Design of the new measures, written before computing them |
| `results/` | All scores, per-person results and confusion matrices |

## Credits

- Data and reference model: the PhysioMotion Artifact authors ([dataset](https://openneuro.org/datasets/ds006386),
  [code](https://github.com/JiangweiYu221/PhysioMotion_Artifact)).
