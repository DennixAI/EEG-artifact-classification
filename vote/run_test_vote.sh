#!/bin/bash
# Opens the locked test for the frozen vote (FROZEN_vote.md). Works once: TEST_OPENED_vote, committed here, records the run of 25 Dec 2026.
set -e; cd "$(dirname "$0")"; [ -f FROZEN_vote.md ] || { echo "nothing frozen"; exit 1; }; [ -e TEST_OPENED_vote ] && { echo "already opened"; exit 1; }
{ date; shasum -a 256 FROZEN_vote.md final_test.py locked_prep.py build_encodings.py build_mr_input.py score_p2p3.py score_p5p6.py windows500.py ../features_v2.py ../split.json; } > TEST_OPENED_vote
PY=${PYTHON:-python}; export PYTHONWARNINGS=ignore
$PY -u locked_prep.py
$PY -u build_encodings.py ../data/locked ../data/locked/cache
$PY -u build_mr_input.py ../data/locked ../data/locked/cache
$PY -u final_test.py
