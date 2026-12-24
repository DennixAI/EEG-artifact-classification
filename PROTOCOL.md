# Protocol: naming artefacts from hand-made measures (written 22 Dec 2026, before any modelling)

## Question
Can the type of a non-brain signal (blink, eye movement, head movement, jaw, swallow, ...) be recognised from the raw EEG
in people the model has never seen? No signal is split or cleaned.

## Data
PhysioMotion Artifact, OpenNeuro ds006386 (Sci Data 2026, 13:807). 30 healthy adults, 59 EEG sensors (10-10), 1000 Hz,
6 runs each of the same cued protocol. Every artefact event was marked by two annotators (start, stop, label, channels),
in `derivatives/Manual_Annotations`. Processed on a Kaggle CPU kernel (`prep.py`).

## Signal and measures
0.1-100 Hz, 50 Hz notch, 250 Hz, average reference. 1 s windows, 0.5 s step. 23 measures: 7 detection measures
(frontal amplitude, left/right eyes, temporal fast, frontal fast, slow power, slow left/right, slow front/back),
band RMS (eyes 0.5-15 Hz, fast 20-100 Hz, slow 0.1-2 Hz) in 5 regions, frontal skew. Model inputs: log of each measure
divided by the person's calm level (median over the eyes-open rest windows of the same run, `open_base`); skew as is.

Labelling and protocol notes:
- Labels come from the hand-marked events. A window gets a label when events of that
  label cover at least 0.2 s of it, or a whole event lies inside it. Windows that qualify for two labels are dropped.
- Head movements, jaw and swallow were done with eyes closed in this dataset.

## Tasks (updated 22 Dec 2026, before any results: scope widened to more types)
The annotations are not complete: some types were marked in only part of the runs (swallow in 73 of 180 runs and
23 people, tongue in 69 runs and 17 people). Unmarked does not mean absent, so windows without a mark ("none") are never
used as a class. Rest comes from the eyes-closed rest block (`close_base`); the eyes-open block (`open_base`) is only the
calm reference.
- **T8 (main):** rest + 7 types marked in (almost) every person: blink, eyes left-right, eyes up-down, head turn,
  head nod, jaw clench, eyebrow raise. Chance 12.5 %.
- **T4 (broad):** rest, eye (blink and eye movements), head (turn and nod), jaw. These are the classes of the
  consumer-device dataset, so the same model can be tested there later.
- **T7 (comparison):** 7 types (swallow instead of eyebrow, no rest). Chance 14.3 %.
- **T14 (comparison, full cap only):** the dataset's 14 artefact labels. The authors report 79.7 % accuracy
  (CNN-Transformer, subject-wise folds, 3 s windows, bipolar montage); not the same measure as ours.
- Layouts: **cap** (59 sensors), **six** (Fp1 Fp2 Cz Pz T7 T8, a six-sensor headset layout; eye pair T8 - T7),
  **muse** (AF7 AF8 TP7 TP8, closest to a Muse 2: AF7 AF8 TP9 TP10).

## Later phases (not started)
1. A compact network trained from scratch on the 125 Hz signal (no foundation model), compared with the feature-based models
   on the same folds.
2. Outside replication, never pooled: train on PhysioMotion only, test T4 on the consumer- and research-grade
   dataset (Figshare 10.6084/m9.figshare.30162868; Muse 2 and DSI-24; cued blink, jaw, head movement, rest;
   CC-BY-4.0, 1.1 GB, processed on Kaggle).
3. TUAR (clinical, 5 labels), which needs registration.

## Models and scores
Chance (stratified dummy), rule (type decided by the measure that rose most), logistic regression, RBF SVM, random
forest, with small fixed grids, class weighting and nested tuning (participant-grouped). Score: balanced accuracy.

## Split
`split.json`, seed 11, written before any data was read: 20 development participants, 10 locked.
- Development: 5-fold participant-grouped cross-validation (StratifiedGroupKFold).
- Locked test: train on all 20, test once on the 10, after the claims are frozen, exactly once. Intervals: bootstrap over participants.

## Limits known in advance
- Cued, exaggerated artefacts in a lab; spontaneous artefacts are smaller and mixed.
- One dataset, one lab, 30 young adults. Not pooled with any other data.
