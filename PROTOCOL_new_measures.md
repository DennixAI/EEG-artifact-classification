# New measures for tongue and swallow (written before computing them)

**Why.** With the 23 original measures, tongue (recall 0.52) and swallow (0.43) are the weakest types: none of the 23
targets them. The question is whether measures built from what these two movements do physically close the gap.
If they do, the original measures were the bottleneck. If they don't, the signal itself is weak at the scalp.

## Physiology

- **Tongue (glossokinetic potential).** The tongue tip is electrically negative relative to its root, so moving the
  tongue shifts a broad, slow potential (below about 4 Hz) across the scalp. The shift is strongest low on the head
  and falls off toward the top. Blinks and eye movements are also slow, but they peak at the forehead poles.
- **Swallow.** A brief burst (about 0.5–1.5 s) of throat and neck muscle activity, plus a small tongue and larynx
  movement. Throat and neck muscle activity reaches the lowest sensors at the side and back of the head. Chewing and
  jaw clenching (temporalis, masseter) peak at the temples, and eyebrow raising at the forehead.

## Eight new measures (per window; the cap has no neck or mastoid sensors, so the lowest ring stands in)

Sensor groups:
- **lower ring:** F7 F8 FT7 FT8 T7 T8 TP7 TP8 P7 P8
- **poles:** Fpz Fp1 Fp2
- **top:** Cz C1 C2 FCz
- **lower back:** TP7 TP8 P7 P8 PO7 PO8 O1 O2
- **temples:** F7 F8 FT7 FT8 T7 T8

| # | Name | Calculation | Aimed at |
|---|---|---|---|
| 1 | `low_delta` | RMS of 0.5–4 Hz on the lower ring | tongue: slow potential strength |
| 2 | `low_vs_pole_delta` | `low_delta` ÷ 0.5–4 Hz RMS at the poles | tongue (broad, low) vs eyes (peak at the poles) |
| 3 | `low_vs_top_delta` | `low_delta` ÷ 0.5–4 Hz RMS at the top | tongue field falls off upward |
| 4 | `delta_field_share` | share of 0.5–4 Hz variance in the first spatial component over all sensors | broad, synchronous field (tongue, swallow) vs local sources |
| 5 | `low_fast` | RMS of 20–100 Hz on the lower back | swallow: throat and neck muscle |
| 6 | `low_vs_temple_fast` | `low_fast` ÷ 20–100 Hz RMS at the temples | swallow (low, back) vs chewing and clenching (temples) |
| 7 | `fast_burst` | max ÷ median of the 100 ms muscle envelope on the lower ring | brief burst (swallow) vs steady muscle (clench, eyebrow hold) |
| 8 | `fast_burst_len` | seconds the same envelope stays above half its window maximum | burst length: swallow about 0.5–1.5 s, chewing repeated, clench sustained |

None of the eight depends on where the event sits inside the window. Model inputs are formed as before:
log(measure ÷ the run's calm level).

## Also computed in the same job (to answer "what made it work")

**Generic measures:** RMS per sensor in 5 standard bands (1–4, 4–8, 8–13, 13–30, 30–100 Hz), 59 × 5 = 295 numbers per
window, calm-normalised the same way. These involve no knowledge of artifacts.

## Comparisons

All use the authors' 3-s windows, 14 types, GroupKFold(5) by person, and the same SVM and logistic regression with the
same grids. Only the 20 development people are used.

| Set | Inputs |
|---|---|
| A | the original 23 (reference: SVM accuracy 0.787, tongue 0.52, swallow 0.43) |
| B | A + the 8 new measures |
| C | generic 295 only |
| D | A without calm normalisation (log of the raw measure) |

## Predictions (written before running)

- B improves tongue and swallow recall over A. Small or no change on the other types.
- If B does not help, the likely reason is weak signal at the scalp (no neck sensors), not the choice of measures.

## Rules

- The design is fixed here. Any change after seeing results will be reported as a change.
- Scores are development scores. Designing on the development people inflates them a little, so the final claim
  must come from the locked 10, tested once after everything is frozen.
