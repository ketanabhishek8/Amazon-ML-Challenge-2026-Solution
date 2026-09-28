# Amazon ML Challenge 2026: Business Entity Resolution

**Team DZ Blood** (Abhishek Joshi, Suryaansh Jain) · 72-hour hackathon, 25–27 September 2026

**Final leaderboard score: 0.98606** macro F0.5, up from 0.978797 on our first submission.

Given business records from three independent sources with noisy names and addresses, the task is to find, for every
record of the clean reference source (Source 1), all records in Sources 2 and 3 that describe the same real-world
business. The metric is F0.5 per Source 1 entity, averaged over all entities, so a wrong merge costs about three
times as much as a missed one.

## Approach at a glance

```
raw TSV → normalize → blocking (candidate generation) → ~60 pair features → LightGBM stage 1
        → 3 cross-encoders on the uncertain pairs → stage-2 LightGBM (sibling evidence, 3 seeds)
        → link each record to its best entity if p > t
```

1. **Normalization.** Cleaning, legal-form splitting, and address canonicalization. A native-script → Latin dictionary
   is learned from the training matches (no external data).
2. **Blocking.**
   - Hashed TF-IDF vectors: name character 3-grams and address word 1–2-grams.
   - Pruned sparse retrieval, then an exact cosine rerank.
   - Relative-score pruning, plus address-anchored and exact-name candidate sources.
   - The result is 98.07% recall with 11.8 candidates per entity on test.
3. **Pair features.** String similarities, house-number agreement, legal forms, distractor-word statistics, and
   competition between a record's candidates.
4. **Stage 1.** A LightGBM classifier with vocabulary dropout, so that it generalizes to an unseen language.
5. **Cross-encoders.** Three multilingual transformers read both records side by side. They run only on pairs with
   stage-1 probability between 0.02 and 0.98, and are trained out-of-fold:

   | Cross-encoder | Setup |
   |---|---|
   | `multilingual-e5-small` | 6 layers and 12 layers, embeddings frozen |
   | `multilingual-e5-base` | fully fine-tuned |

6. **Stage 2.** LightGBM stacks the stage-1 probability, evidence from other copies of the same entity, and the three
   cross-encoder scores. It is averaged over 3 seeds.
7. **Decision.** Each record goes to its best entity if p > 0.7. **Countries without labelled training data** (France,
   test only) are detected from the data. They skip the cross-encoders and use a threshold of 0.8, calibrated with
   leaderboard feedback.

Validation is 2-fold cross-validation **grouped by entity**, so all copies of a business stay in one fold. The final
out-of-fold F0.5 over all 2.2M training entities is 0.98875. Label-free test-side checks (link-count parity,
feature drift, a calibrated leaderboard estimator) gated every submission.

## Results

| Version | Main change | Train (out-of-fold) | Leaderboard |
|---|---|---|---|
| v5 | blocking + features + 2-stage LightGBM + vocabulary dropout | 0.98443 | 0.978797 |
| v8 | extra candidate sources + a per-split word statistic | 0.98599 | 0.976797 (shifted on test) |
| v9b | + cross-encoder (e5-small, 6 layers), all countries | 0.98788 | 0.982552 |
| v9h | cross-encoder only for countries with training labels | 0.98788 | 0.984454 |
| v9h + France 0.8 | calibrated threshold for the unseen country | 0.98788 | 0.984747 |
| v10 | + e5-small, 12 layers | 0.98828 | 0.985377 |
| v11 | + e5-base, fully fine-tuned on an RTX 4060 | 0.98873 | 0.986046 |
| **v11s (final)** | stage 2 averaged over 3 seeds | **0.98875** | **0.98606** |

The full story (every version, what failed and why, the maths) is in [`docs/Project_Guide.pdf`](docs/Project_Guide.pdf)
and [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Repository structure

| Path | What it is |
|---|---|
| `README.md` | This overview |
| `requirements.txt` | Pinned Python dependencies (all MIT / Apache-2.0 / BSD / ISC) |
| `.gitignore` | Keeps data, intermediate files and outputs out of the repository |
| **`src/`** | **The pipeline** |
| `src/run_all.sh` | End-to-end driver with the final configuration: data → candidates → models → output files |
| `src/io_utils.py` | Reads the tab-separated files safely, converts them to parquet, versioned path helpers |
| `src/normalize.py` | Name and address normalization, learned native-script → Latin map, legal forms, number extraction |
| `src/blocking.py` | Candidate generation: TF-IDF vectors, pruned retrieval, exact rerank, relative pruning, extra sources |
| `src/features.py` | The ~60 pair features (string similarity, numbers, legal forms, word statistics, competition) |
| `src/featurize.py` | Computes features in chunks, assigns entity-grouped folds, out-of-fold word match rates |
| `src/train.py` | LightGBM out-of-fold training for stage 1 and stage 2, vocabulary dropout, masked-vocabulary proxy |
| `src/crossenc.py` | Cross-encoders on the uncertain band (export, train per fold, score); Apple GPU, CUDA or CPU |
| `src/crossenc_gpu.py` | Fully fine-tuned multilingual-e5-base cross-encoder for a CUDA GPU (same folds) |
| `src/stage2.py` | Stage-2 features: sibling agreement, shared deviations, cross-encoder scores, ranks and margins |
| `src/blend_seeds.py` | Averages stage-2 predictions over several random seeds |
| `src/decide.py` | Argmax assignment + threshold; exact macro F0.5 on out-of-fold predictions |
| `src/predict.py` | Test scoring, per-country routing (countries without training labels), thresholds, output files |
| `src/metric.py` | Reference implementation of the challenge metric, with a self-test |
| `src/ablation_mini.py` | Ablation of the hand-written normalization tables (in memory, no files written) |
| **`tools/`** | **Analysis and pre-submission checks used during the competition** |
| `tools/estimate_lb.py` | Label-free leaderboard estimator: samples plausible test truths from calibrated probabilities |
| `tools/gate_test.py` | Pre-upload gate: test link-count parity against earlier versions + train→test feature drift |
| `tools/gate_france.py` | Pre-upload gate for the unseen country: link rates on French patterns with known behaviour |
| `tools/france_calib.py` | Fits a 2-parameter recalibration of French probabilities to measured leaderboard differences |
| `tools/variants.py` | Builds policy variants of an output (e.g. a different threshold for unseen countries) |
| `tools/ce3_check.py` | Integrity and quality check of cross-encoder scores computed on another machine |
| **`docs/`** | **Documentation** |
| `docs/METHODOLOGY.md` | The methodology write-up submitted with the solution |
| `docs/Project_Guide.pdf` | A 13-page guide: problem, metric maths, data findings, every stage with its equations, results, lessons |

The competition data and our output files are **not** included (they belong to the organizers). Put the dataset
in `student_resource/dataset/{train,test}/` to run the pipeline.

## How to run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd src
bash run_all.sh <dataset_dir> <work_dir> <output_dir>
```

- **Runtime:**
  - about 2 h for the tree pipeline on an Apple M4;
  - about 4 h 45 min for the two e5-small cross-encoders on its GPU;
  - about 3.5 h for the e5-base cross-encoder on an RTX 4060.
- **Peak RAM:** ~11 GB.
- **GPU step elsewhere:** the e5-base step needs a CUDA GPU. `RUN_GPU_HERE=0` lets it run on another machine (see `src/run_all.sh`).

## Models and licences

| Model | Licence | Size |
|---|---|---|
| LightGBM | MIT | — |
| `intfloat/multilingual-e5-small` | MIT | 118M parameters |
| `intfloat/multilingual-e5-base` | MIT | 278M parameters |

All models are far below the challenge's 8B-parameter limit. No external data, APIs or lookups are used; the only
network access is the one-time download of the pretrained model weights.

## Lessons

- **Train gains need test-side checks.** A per-split statistic improved train but shifted on test (twice as many
  distractors) and cost 0.002 on the leaderboard.
- **Cross-encoders were the biggest lever:** about +0.004 on the leaderboard in total.
- **An unseen country needs its own caution.** The same cross-encoder that helped the US and India hurt France by
  1.3 F0.5 points.
- **F0.5 favours precision.** Link only when roughly 75% sure.
