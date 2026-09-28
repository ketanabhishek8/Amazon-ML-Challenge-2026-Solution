#!/usr/bin/env bash
# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
# End-to-end pipeline that regenerates output/matching_results.tsv and output/candidate_pairs.tsv:
#   TSV -> normalization -> blocking (retrieve + rerank, relative pruning, extra sources) -> pair features
#   -> LightGBM stage 1 (out-of-fold) -> 3 cross-encoders on the uncertain band -> stage-2 sibling features
#   -> LightGBM stage 2 (3 seeds) -> argmax per S2/S3 record + threshold.
# Usage (from this src/ directory):
#   bash run_all.sh <dataset_dir> <work_dir> <output_dir>
# e.g. bash run_all.sh ../../../student_resource/dataset ../../../work ../../../output
# The third cross-encoder (crossenc_gpu.py) needs a CUDA GPU; set GPU_CMD to run it on another machine by hand
# (see README) and place ce3_train.parquet / ce3_test.parquet in <work_dir> before stage 2.
set -euo pipefail

DATA_DIR=${1:?dataset dir (contains train/ and test/)}
WORK_DIR=${2:?scratch dir for intermediate parquet files}
OUT_DIR=${3:?output dir for the two TSV files}
PY=${PYTHON:-python}
SRC=$(pwd)
RUN_GPU_HERE=${RUN_GPU_HERE:-1}   # 1: run crossenc_gpu.py on this machine (needs CUDA); 0: files are provided

# Final configuration; every value was chosen on 2-fold S1-grouped out-of-fold validation, except the threshold
# for countries without labelled training data, which was calibrated with leaderboard feedback (Documentation 4.6).
export ER_DATA="$DATA_DIR" ER_WORK="$WORK_DIR" ER_VER=""
export ER_REL_MIN=0.8                               # keep candidates scoring >= 0.8 x the record's best
export ER_ADDR_K=1 ER_ADDR_MIN=0.5 ER_NAME_KEY_MAX=2 # extra candidate sources (address-anchored, exact name keys)
export ER_ADDR_CLEAN=1                              # "clean address" similarity features
export ER_WORD_RATE=1                               # word frequency as a share of the country's records
export ER_ADDR_COMP=1                               # exact street+number competition among a record's candidates
export ER_VOCAB_DROPOUT=0.5                         # hide supervised word rates for 50% of training records
export ER_PARAMS='{"learning_rate":0.05}'
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
X_FRAC=0.6; ROUNDS=3000; THRESH=0.7; T_UNSEEN=0.8; TS=0.6,0.65,0.7,0.75,0.8; SEEDS="7 101 202"

$PY io_utils.py                                    # 1. TSV -> parquet (row counts asserted)
$PY normalize.py --learn                           # 2. learn the script map from train matches; normalize
for S in train test; do                            # 3. candidates: top-10 retrieval + exact rerank + pruning,
  $PY blocking.py --split $S                       #    then address-anchored and exact-name-key candidates
  $PY blocking.py --split $S --augment
done
$PY featurize.py --split train                     # 4. pair features (countries discovered from the data)
$PY featurize.py --split test --per-country
# 5. Stage 1: 2-fold S1-grouped out-of-fold predictions (validation + input to the later stages)
$PY train.py --mode oof --x-frac $X_FRAC --rounds $ROUNDS
$PY decide.py --oof oof.parquet --ts $TS
$PY predict.py --stage 1 --scores-only             #    test stage-1 probabilities (average of the 2 fold models)

# 6. Stage 2 without cross-encoders; its test probabilities are used for countries without labelled training data
$PY stage2.py --split train
$PY train.py --mode oof --x-frac $X_FRAC --rounds $ROUNDS --stage 2
$PY stage2.py --split test
$PY predict.py --stage 2 --scores-only
cp "$WORK_DIR/test_pred_stage2.parquet" "$WORK_DIR/test_pred_noce.parquet"

# 7. Cross-encoders on the uncertain band (0.02 < stage-1 p < 0.98), out-of-fold on the same S1-grouped folds.
#    Test pairs are scored only for countries with labelled training data (the others use step 6).
export ER_CE_SEEN_ONLY=1
( export ER_CE_NAME=ce ER_CE_LAYERS=6              #   a) multilingual-e5-small, 6 layers, frozen embeddings
  for S in train test; do $PY crossenc.py export --split $S; done
  for F in 0 1; do $PY crossenc.py train --fold $F; done
  for S in train test; do $PY crossenc.py score --split $S; done )
( export ER_CE_NAME=ce12 ER_CE_LAYERS=12           #   b) multilingual-e5-small, 12 layers, frozen embeddings
  for S in train test; do $PY crossenc.py export --split $S; done
  for F in 0 1; do $PY crossenc.py train --fold $F; done
  for S in train test; do $PY crossenc.py score --split $S; done )
if [ "$RUN_GPU_HERE" = "1" ]; then                 #   c) multilingual-e5-base, fully fine-tuned, 2 epochs (CUDA)
  $PY crossenc_gpu.py --data "$WORK_DIR" --train-file ce12_band_train.parquet --test-file ce12_band_test.parquet --out "$WORK_DIR"
fi

# 8. Final stage 2 with the three cross-encoders (logit, rank and margin among the record's candidates), 3 seeds
export ER_CE=1 ER_CE2=ce12 ER_CE3=ce3
$PY stage2.py --split train
$PY stage2.py --split test
OOFS=""; TESTS=""
for S in $SEEDS; do
  for sp in train test; do ln -sfn "s2feat_$sp.parquet" "$WORK_DIR/s2feat_${sp}_s$S.parquet"; done
  ( export ER_TAG=_s$S ER_PARAMS="{\"learning_rate\":0.05,\"seed\":$S}"
    $PY train.py --mode oof --x-frac $X_FRAC --rounds $ROUNDS --stage 2
    $PY predict.py --stage 2 --scores-only )
  OOFS="$OOFS oof_s2_s$S.parquet"; TESTS="$TESTS test_pred_stage2_s$S.parquet"
done
(cd "$WORK_DIR" && $PY "$SRC/blend_seeds.py" --out-ver "" --oof $OOFS --test $TESTS)   # -> oof_s2.parquet, test_pred.parquet
$PY decide.py --oof oof_s2.parquet --ts $TS        # threshold report (THRESH chosen here)
# 9. Argmax per S2/S3 record; t = 0.7, and t = 0.8 for countries without labelled training data
$PY predict.py --stage 2 --t $THRESH --t-unseen $T_UNSEEN --from-saved --unseen-from test_pred_noce.parquet --out "$OUT_DIR"
