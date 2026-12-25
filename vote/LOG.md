# Prototype log (development people only; every attempt recorded, including failures)

Shared setup for every prototype: the authors' 3-s windows, 14 types, the 20 development people, the 5 fixed person
folds in `../folds.json`. Reference: SVM on set B (31 measures) = accuracy 0.802, balanced accuracy 0.748.
Primary score: balanced accuracy, compared fold by fold with the reference. The locked 10 people are not read.

## P1: component detectors (planned 24 Dec 2026, before running)

**Idea.** Five of the 14 types are combinations (blink + head turn, blink + head nod, blink + eyebrow,
tongue + eyebrow, swallow + eyebrow). The multiclass model learns each one from scratch, and at least 520 of its
2,269 errors are a combination confused with one of its parts. Instead, train one yes/no detector per component and
compose: a combination then borrows the training data of its parts.

**Components (9):** blink, hor_eyem, ver_eyem, hor_headm, ver_headm, chew, swallow, tongue, eyebrow.
Each window's label maps to a set (tongue_eyebrow = {tongue, eyebrow}, etc.). Detector c is trained on all windows,
positive when c is in the set.

**Composition.** For each of the 14 allowed sets S: score(S) = sum over components of log p_c if c in S, else
log(1 - p_c). Predict the S with the highest score. Only the 14 sets seen in the protocol are allowed.

**Variants:**
- P1a: logistic-regression detectors, composed.
- P1b: SVM detectors (Platt probabilities), composed.
- P1c: product of experts: multiclass SVM log-probabilities + the P1b composed score, weight 1 each (fixed in advance,
  not tuned).

Inputs are set B (the same 31 calm-normalised measures as the reference). Each detector's C is tuned inside the
training people (GroupKFold 3, ROC AUC), from the same grids as before.

**Success:** balanced accuracy above 0.748 in at least 4 of 5 folds, with fewer combination-vs-part errors.

### P1 result (24 Dec 2026): failed

All 5 folds, development people. Balanced accuracy change is against the multiclass model of the same family.

| Model | Accuracy | Balanced accuracy | Change, folds better | Combination errors |
|---|---|---|---|---|
| SVM multiclass (reference) | 0.802 ± 0.031 | 0.748 | | 944 |
| P1b SVM components | 0.818 ± 0.040 | 0.685 | −0.062, 0/5 | 965 |
| P1c SVM product | **0.832 ± 0.036** | 0.720 | −0.027, 0/5 | 862 |
| LR multiclass | 0.803 ± 0.041 | 0.766 | | 933 |
| P1a LR components | 0.743 ± 0.042 | 0.671 | −0.095, 0/5 | 1694 |
| LR product | 0.796 ± 0.044 | 0.743 | −0.023, 1/5 | 1179 |

- The planned success rule (balanced accuracy up in 4 of 5 folds) is not met by any variant.
- The SVM product reaches the highest plain accuracy so far (0.832), but only by favouring common types:
  swallow recall falls from 0.56 to 0.32 and swallow + eyebrow from 0.58 to 0.33.
- Cause: SVM probabilities follow how common each component is (swallow is positive in 2 % of windows), so the
  composition rarely picks rare components.

### P1d (added after P1a–c failed): frequency-corrected composition, also failed

Each detector's log-odds minus the training log-odds (a balanced likelihood ratio); the multiclass log-probabilities
minus the log class frequency.

| Model | Accuracy | Balanced accuracy | Change, folds better |
|---|---|---|---|
| SVM multiclass, corrected | 0.769 | 0.746 | −0.001, 2/5 |
| SVM components, corrected | 0.789 | 0.720 | −0.028, 0/5 |
| SVM product, corrected | 0.796 | 0.746 | −0.001, 3/5 |

**Reading.** Sharing data between a combination and its parts does not help. Combination errors are not caused by too
few training windows per combination. More likely the weaker part is invisible under the stronger one: tongue under
eyebrow muscle, blink under head motion. Then no label trick can recover it, and gains have to come from a richer
encoding of the signal (timing, spatial pattern, higher frequencies).

Files: `components.py` (with P1d), `p1_components_planned.py` (as planned), `../results/vote/components.json`.

## P2–P3 and fusion (planned 24 Dec 2026, before the 500 Hz windows existed)

New data: `windows500.py` (Kaggle CPU job) saves the raw 3-s windows at 500 Hz, 0.1–240 Hz, notches at
50/100/150/200 Hz. A one-run check (person 2) showed swallow windows carry about 60× the rest power at 120–245 Hz,
eyebrow about 20×, tongue about 5×. The 100 Hz cut used so far threw this away.

Each window is matched to its row in `features_v2.parquet` (same person, run, type, start within 5 ms), so all sets
are scored on the same windows. Inputs are calm-normalised per run as before (log of measure ÷ the run's median over
eyes-open rest windows) unless stated.

| Set | Inputs | Idea |
|---|---|---|
| B | the 31 measures (reference) | |
| P3a | B + high-frequency RMS (105–145, 155–195, 205–240 Hz) in the 5 regions and the lower ring | muscle above 100 Hz |
| P3b | generic 295 band powers + the same 3 high bands per sensor (177) | same, no expert design |
| P2a | Riemannian tangent space of sensor covariance in 6 bands (1–4, 4–8, 8–13, 13–30, 30–100, 105–240 Hz), at the training mean | spatial pattern |
| P2b | as P2a, but each run re-centred on the mean covariance of its own eyes-open rest windows | spatial pattern + per-person calibration |
| F | B + P3a high bands + P2b | fusion of whatever is complementary |

Models: logistic regression for every set, SVM for B and P3a (the tangent sets are too wide for an RBF SVM).
C tuned inside the training people as before. Folds: `folds.json`.

**Success:** balanced accuracy above the same model on B in at least 4 of 5 folds. Logistic regression on B
(0.766) is the reference for logistic-regression rows, SVM on B (0.748) for SVM rows.

### P2–P3 and F results (24 Dec 2026): none meets the rule; covariance raises accuracy but loses rare types

Kaggle CPU job: 120/120 runs, 13,932 windows (11,433 artifact windows used, all matched to features_v2). Reference
reproduced exactly (LR 0.766, SVM 0.748).

| Set | Model | Accuracy | Balanced accuracy | Macro F1 | Change vs B, folds better | Swallow | Tongue + eyebrow | Eyebrow |
|---|---|---|---|---|---|---|---|---|
| B | LR | 0.802 ± 0.040 | 0.766 | 0.704 | | 0.69 | 0.43 | 0.69 |
| B | SVM | 0.802 ± 0.031 | 0.748 | 0.701 | | 0.56 | 0.39 | 0.78 |
| P3a (B + high bands) | LR | 0.804 ± 0.049 | 0.765 | 0.709 | −0.001, 1/5 | 0.68 | 0.48 | 0.68 |
| P3a | SVM | 0.801 ± 0.032 | 0.747 | 0.702 | −0.001, 3/5 | 0.58 | 0.39 | 0.77 |
| P3b (generic + high bands) | LR | 0.790 ± 0.021 | 0.747 | 0.701 | −0.018, 3/5 | 0.45 | 0.29 | 0.76 |
| P2a (tangent, training mean) | LR | 0.823 ± 0.056 | 0.724 | 0.712 | −0.042, 1/5 | 0.23 | 0.41 | 0.91 |
| P2b (tangent, re-centred on rest) | LR | 0.845 ± 0.040 | 0.733 | 0.721 | −0.033, 2/5 | 0.24 | 0.10 | 0.92 |
| F (B + high bands + P2b) | LR | **0.851 ± 0.044** | 0.745 | **0.730** | −0.021, 2/5 | 0.29 | 0.10 | 0.94 |

**Reading.**
- Bands above 100 Hz add nothing beyond the 20–100 Hz measures: muscle that is loud above 100 Hz is loud below it too.
- The covariance tangent space carries information the measures lack: accuracy 0.845–0.851, higher than B in all
  5 folds, eyebrow recall 0.92–0.94. But it costs the rare types (swallow 0.69 → 0.24–0.29): 10,620 inputs against
  153 swallow windows. On balanced accuracy, the primary score, it loses.
- Re-centring each run on its own rest helps the tangent space (0.823 → 0.845 accuracy).

Files: `windows500.py`, `build_encodings.py`, `score_p2p3.py`, `../results/vote/p2p3.json`; the 500 Hz windows (2.4 GB) go to `../data/win500/`, not committed.

## P5–P6 (planned 24 Dec 2026, before running)

**P5a: vote.** Average the per-type probabilities of logistic regression on B and logistic regression on P2b
(re-centred covariance), equal weights, fixed in advance. Each model's C is tuned inside the training people as before.
Why: the two are strong on opposite types (B on swallow and tongue + eyebrow, P2b on eyebrow, blink and head movement),
and unlike P1 they see different information.

**P6: MiniRocket on the time course.** Targets blink vs vertical eye movement, which neither B nor the covariance
encodes (shape over time).
- Input per window, 65 channels at 125 Hz (375 samples): the 59 sensors (anti-alias filtered, decimated from 500 Hz,
  each divided by its RMS over the run's eyes-open rest windows) plus 6 muscle envelopes (20–100 Hz log RMS over 50 ms,
  in the 5 regions and the lower ring, minus the run's rest level).
- MiniRocket (Dempster et al. 2021), own PyTorch implementation: 84 fixed kernels of length 9, dilations spaced
  exponentially, each kernel–dilation pair applied to a random channel subset (1–9 channels), biases from quantiles of
  the convolution output on random training windows, feature = proportion of positive values. About 10,000 features.
  Simplification: all convolutions use same-length padding.
- Classifier: logistic regression, standardised features, C tuned inside the training people.

**P5b: three-way vote.** Average of B, P2b and P6 probabilities, equal weights.

**Success (unchanged):** balanced accuracy above logistic regression on B (0.766) in at least 4 of 5 folds.
Accuracy and per-type recall are reported too.

### P5–P6 results (24 Dec 2026): success; MiniRocket and the three-way vote clear the rule

| Model | Accuracy | Balanced accuracy | Macro F1 | Change vs B LR, folds better | Tongue | Swallow | Tongue + eyebrow | Eyebrow | Ver. eye movement |
|---|---|---|---|---|---|---|---|---|---|
| B (LR, reference) | 0.802 ± 0.040 | 0.766 | 0.704 | | 0.56 | 0.69 | 0.43 | 0.69 | 0.84 |
| P2b covariance | 0.845 ± 0.040 | 0.733 | 0.721 | −0.033, 2/5 | 0.54 | 0.24 | 0.10 | 0.92 | 0.69 |
| **P6 MiniRocket** | 0.871 ± 0.028 | 0.804 | 0.787 | +0.039, 4/5 | 0.77 | 0.76 | 0.40 | 0.85 | 0.88 |
| P5a vote B + P2b | 0.877 ± 0.042 | 0.808 | 0.785 | +0.042, 5/5 | 0.62 | 0.54 | 0.24 | 0.93 | 0.83 |
| **P5b vote B + P2b + P6** | **0.913 ± 0.030** | **0.857** | **0.843** | **+0.091, 5/5** | 0.77 | 0.74 | 0.35 | 0.93 | 0.88 |

Per fold, P5b balanced accuracy: 0.833, 0.886, 0.843, 0.837, 0.886 (B: 0.726, 0.815, 0.783, 0.716, 0.788).

### Leak checks (`leakcheck.py`, `../results/vote/leakcheck.json`)

1. **Shuffled labels** (fold 0, MiniRocket pipeline): balanced accuracy 0.076, chance 0.071. No label leak in the pipeline.
2. **What follows the event inside its window.** For short events much of the window comes after the event ends
   (vertical eye movement 87 %, tongue 72 %, head nod 72 %, swallow 54 %). But in no window is it a *different*
   artifact type: it is either unannotated (rest) or another repetition of the same type (tongue 73 %, vertical eye
   movement 67 %). So the model cannot read the next protocol step. It can use the cued repetition rhythm and the
   quiet after a brief artifact, which is real signal but tied to this cued protocol (the authors' network sees the
   same windows).
3. **Blanking everything after the event ends** raised the scores (MiniRocket 0.804 → 0.842, vote 0.857 → 0.882).
   This is not a cleaner number: the blanking point reveals the annotated event length. It shows the windows hold no
   hidden advantage from after-event content. The honest numbers are the unblanked ones.
   (First attempt used a 1 ms matching tolerance and matched only 75.8 % of windows; fixed to 2.5 ms, rerun, 100 %.)

**Standing caveat:** windows start at the annotated onset (the authors' setup), so this is type classification of
already-segmented artifacts, not detection.

## Locked test (25 Dec 2026, opened once via run_test_vote.sh; FROZEN_vote.md, hashes in TEST_OPENED_vote)

Locked people 1, 3, 5, 12, 15, 16, 19, 20, 22, 29, prepared locally (60/60 runs, 5,173 artifact windows, all
matched). The model was trained once on all 20 development people. Nothing was changed after seeing these numbers.

| Model | Accuracy (95 % CI over people) | Balanced accuracy (95 % CI) | Macro F1 |
|---|---|---|---|
| **Vote (frozen claim)** | **0.922 [0.888, 0.955]** | **0.855 [0.824, 0.888]** | **0.843** |
| MiniRocket alone | 0.859 [0.790, 0.919] | 0.798 [0.734, 0.848] | 0.779 |
| Covariance (P2b) alone | 0.872 [0.820, 0.920] | 0.749 [0.710, 0.807] | 0.727 |
| Logistic regression on B | 0.814 [0.770, 0.860] | 0.719 [0.671, 0.771] | 0.669 |
| SVM on B | 0.820 | 0.702 | 0.676 |

- The development estimate (0.913 / 0.857) holds on unseen people: 0.922 / 0.855.
- The vote beats logistic regression on B in 8 of 10 people (the other two: 0.819 vs 0.823, 0.915 vs 0.940).
- Vote recall: tongue 0.995, hor. eye 1.00, chew 0.97, ver. head 0.97, blink 0.96, eyebrow 0.95, swallow + eyebrow 0.96,
  ver. eye 0.79, swallow 0.51, tongue + eyebrow 0.21. Swallow is worse than B alone (0.67), tongue + eyebrow is poor for
  every model. Rare types have few locked windows, so their recalls are noisy.
- The locked people are now spent for all claims in this repository.
