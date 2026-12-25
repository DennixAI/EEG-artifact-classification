# Frozen claim for the locked test (written 25 Dec 2026, before any locked data was read)

**Claim.** On the 10 locked people (split.json, never read so far), the three-way vote classifies the 14 PhysioMotion
artifact types, on the authors' 3-s windows, with the balanced accuracy and accuracy measured here.
Development estimate: accuracy 0.913, balanced accuracy 0.857 (5 person folds); expected lower on locked people.

**Model, fixed.** Trained once on all 20 development people:
1. Logistic regression on set B (31 calm-normalised measures; `compare_v2.calm_log`), C from {0.001, 0.01, 0.1, 1}
   by GroupKFold(3) over people, balanced accuracy.
2. Logistic regression on P2b (per-run rest-re-centred Riemannian tangent space of OAS covariances in 6 bands), same grid.
3. MiniRocket (seed 0, 9,240 PPV features) on 65 channels at 125 Hz (rest-calibrated sensors + 6 muscle envelopes),
   logistic regression, C from {0.001, 0.01, 0.1}.
4. Vote: mean of the three probability vectors, highest wins. Equal weights.

**Primary score:** balanced accuracy over the locked people's windows, 95 % bootstrap interval over people.
**Secondary:** accuracy (the authors' metric), macro F1, per-type recall, each component alone, SVM on B, per-person
comparison of vote vs logistic regression on B.

**Code:** `final_test.py` (checked by `--dry-run`, which reproduced development fold 0 exactly), `locked_prep.py`
(locked people's data, unchanged `features_v2.one` and `windows500.one`), `build_encodings.py`, `build_mr_input.py`,
`score_p2p3.py`, `score_p5p6.py`. SHA-256 of each is in `TEST_OPENED_vote` when the test is opened.

**Rules.** Run once via `run_test_vote.sh`. No change of any kind after the locked numbers are seen; they are reported
as they come, whatever they are. After this, the locked people are spent for all Exp 11 claims.
