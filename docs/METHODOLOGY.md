# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** DZ Blood
**Team Members:** Abhishek Joshi, Suryaansh Jain
**Submission Date:** 27 September 2026

---

## 1. Executive Summary
Every Source 2/Source 3 record belongs to **at most one** Source 1 entity (verified on all 7.64M training
links). We therefore treat resolution as an **assignment problem**:
1. For each S2/S3 record, retrieve a small set of candidate S1 entities in the same country.
2. Score every (record, candidate) pair.
3. Link the record to its best-scoring S1 entity only if the probability exceeds a threshold tuned for macro F0.5.

Key ingredients:
- **Normalization** that learns a native-script → Latin dictionary from the training matches.
- **Blocking:**
  - pruned sparse retrieval with an exact rerank;
  - relative-score pruning (5.4× fewer candidates);
  - two extra candidate sources for trade names and generic names.
- **A LightGBM pair model:**
  - about 60 features, including candidate-competition features;
  - distractor-word signals that also work for an unseen language;
  - vocabulary dropout to prepare for that language.
- **Three cross-encoders** (all MIT), fine-tuned on the uncertain pairs only:
  - `multilingual-e5-small` with 6 layers, and with 12 layers (118M parameters, embeddings frozen);
  - `multilingual-e5-base`, fully fine-tuned (278M parameters).
- **A stage-2 LightGBM** (3 seeds averaged) that adds evidence from the other records assigned to the same S1
  entity, together with the three cross-encoder scores.
- **Per-country routing found from the data:** countries without labelled training data (France) use the stage 2
  without cross-encoders and a stricter, calibrated threshold.
- **Label-free test checks** before each leaderboard submission: link-count parity, train→test feature drift,
  a calibrated score estimate, and checks on specific French patterns.

**Validation:** 2-fold, S1-grouped, out-of-fold macro F0.5 over all 2.2M train entities is **0.98875**
(US 0.98936, India 0.98784, singletons 0.996). **Leaderboard: 0.98606** (first submission 0.97880).

---

## 2. Methodology

### 2.1 Problem Analysis
Findings from EDA on the training data (2.21M S1, 5.03M S2 and 5.29M S3 records; 7.64M links):

- **One S1 per S2/S3 record.** No S2/S3 ID appears in two ground-truth lists. Link counts per S1 range from
  0 to 10+ (mostly 2–6). Only **5.6% of S1 entities are singletons**, at the same rate in the US and India.
- **Country always agrees** between an S1 entity and its matches (0 mismatches in 7.64M links). Country is
  used only to restrict comparisons, never as a model feature. France appears only in the test set.
- **Source 1 is clean:** Latin script, no empty addresses. All noise is on the S2/S3 side:
  - **Non-Latin scripts:** about 23% of Indian S2 names and addresses are in native scripts, sometimes mixed
    with Latin ("Raj Investments எல்எல்பி").
  - **Name noise:**
    - typos and OCR-like confusions ("M0nika", "5trategy");
    - stray accents; duplicated words;
    - junk prefixes and suffixes ("--", "<<", "| www…", phone numbers);
    - website-style names ("bigautobody.com");
    - DBA/trade names unrelated to the legal name ("Zetadrexio DBA Espinosa Popular").
  - **Address noise:**
    - missing addresses (~3%) and `null` tokens;
    - reordered components ("OH, Columbus, 5559 Orville Avenue");
    - abbreviations; state names vs codes;
    - ordinals and zero-padded numbers;
    - house-number perturbations;
    - city misspellings and neighbouring-city aliases.
- **Distractors.** About 26% of S2/S3 records match nothing. Many are a real entity's name with an
  **inserted word** (US "northside", "midtown", "greater"; India "sweets", "bakery"; France "holding",
  "international", "participations"). Others shift the house number. Conversely, "dba", "aka", "fka",
  "formerly" and "née" appear almost exclusively in true matches.
- **Generator regularities**, measured label-free and confirmed on train labels:
  - **Inserted distractor words never keep the S1 house number.** Their "keeps the number" rate is exactly 0.
    Harmless noise words keep it 55–80% of the time. Per word, this rate correlates 0.999 with the word's
    true match rate.
  - **Each source seems to carry its own version of an entity.** Two S2 copies often share the same typo or
    the same altered house number ("34232 … BARSTTOW" twice).
- **Test differs from train.**
  - Test has about **2× as many distractors per S1 entity**.
  - Test distractors often come as **groups of copies sharing one shifted house number** ("Straight Edge
    Nails Corp/Co/LTD" at 128 next to the true copies at 127). On train, distractors are one-offs.
  - As a result, test has about twice as many uncertain records per S1 entity (US 0.13 vs 0.07).
- **France (test only)** uses a small vocabulary (École, Club, Groupe, SARL, SAS…) and dense urban
  addresses: several S1 entities often share a street.

### 2.2 Solution Strategy
**Approach Type:** Blocking + pairwise classifiers (gradient boosting + three cross-encoders) + constrained assignment

**Core Innovation:**
1. **Assignment formulation:** each S2/S3 record goes to its argmax S1 entity or to none.
2. **Blocking that maximizes recall at a small candidate set:**
   - an exact rerank after pruned retrieval;
   - relative-score pruning;
   - address-anchored and exact-name-key candidate sources.
3. **Language-agnostic distractor signals,** learned without labels per country, plus vocabulary dropout so
   the model does not over-rely on words it has only seen in training.
4. **Three cross-encoders on the uncertain band,** stacked into a second LightGBM stage together with
   sibling-support features.
5. **A label-free test-side check** before each submission (section 4.7).
6. **Unseen-country handling:** a country without labelled training data is detected from the data and keeps
   the model without cross-encoders, at a threshold calibrated with two leaderboard measurements (section 4.6).

Pipeline: `normalize → block → featurize → LightGBM (stage 1) → 3 cross-encoders (uncertain band) → sibling features → LightGBM (stage 2, 3 seeds) → argmax + threshold`.

---

## 3. Candidate Generation (Blocking)

**Record representation.** Each record becomes a hashed (2^20) TF-IDF vector made of two halves, each
L2-normalized and weighted 0.5:
- **Name:** character 3-grams of the spaceless normalized core name. Removing spaces makes
  "bigautobody" and "big auto body" comparable.
- **Address:** word 1- and 2-grams of the canonical address.

IDF comes from the S1 index of the same country; features with document frequency above 20,000 get weight 0.
The queries are S2/S3 records and the index is the S1 records of the same country. Countries are processed
separately and are discovered from the data, not hard-coded.

**Stage A: retrieval and exact rerank.**
1. Using only features with document frequency ≤ 5,000 in the S1 index, retrieve the top 200 S1 records per
   query with `sparse_dot_topn`.
2. Add back the dot product of the frequent-feature parts (a numba kernel over sorted-index CSR rows), so
   every candidate gets its exact full cosine.
3. Keep the top 10.

For generic names shared by dozens of S1 entities, pruning removes exactly the tokens that single out the
right one. The rerank recovers them: on sampled misses, the median rank of the true S1 was 47 with pruned
scores and 0 with full scores.

**Stage B: relative-score pruning** (meta-blocking). Keep a candidate only if its score is at least
**0.8 × the best score of the same S2/S3 record**. This cuts the candidate set 6× while keeping 99.85% of the
true links that were in the top 10.

**Stage C: extra candidate sources.** These are added to the pruned list, with the same score columns and
the per-record rank recomputed over the union:
- **Address-anchored:** the best S1 by address-only cosine (≥ 0.5). This recovers trade/DBA names at the
  right address, whose name-plus-address score ranks them too low.
- **Exact name keys:** every S1 with the identical spaceless name, or the identical sorted token set, when at
  most 2 S1 entities share that key. This recovers generic names whose name vector is empty after the IDF cap.

| Train (2.21M S1, 10.3M S2/S3) | Pairs | Per S1 | Recall of true links |
|---|---|---|---|
| Stage A: top 10 | 103.1M | 46.7 | 98.01% |
| + Stage B: relative pruning | 17.1M | 7.8 | 97.86% |
| + Stage C: extra sources (**final**) | **19.0M** | **8.6** | **98.07%** |

- **Blocking keys used:** hashed TF-IDF (name char 3-grams + address word 1–2-grams), address-only TF-IDF,
  exact normalized-name keys; always within country.
- **Candidate pairs generated (test):** 20.5M (France 3.7M, India 10.4M, US 6.4M). That is 11.8 per S1
  entity and about 2 per S2/S3 record, a reduction ratio above 99.9996% against the within-country cross
  product.
- **How we ensured true matches were not lost:**
  - Name and address are combined in one vector, and the address-anchored source catches DBA names.
  - Spaceless character n-grams absorb typos, spacing and website-style names.
  - The learned native-script map puts transliterated names into the same space as S1.
  - The exact rerank fixes pruning-induced misses.
  - Exact name keys cover generic names.
  - The remaining misses are mostly records with **no address** whose generic name is shared by many S1
    entities ("oncology physicians" is shared by more than 20). They cannot be resolved from the records.

`candidate_pairs.tsv` is exactly the final candidate set: every pair the models score.

---

## 4. Matching Model

### 4.1 Normalization (applied before blocking and features)
- **Unicode and scripts:** Unicode NFKC. Indic tokens (names) and comma-separated components (addresses) are
  mapped through a dictionary **learned from the training matches**: for each native token, the Latin token
  that almost always co-occurs with it and is closest to its `anyascii` transliteration.
  - Examples: "limitet" → "limited", "praibhet" → "private", "தமிழ்நாடு" → "tn".
  - Coverage: 564 of 664 native name tokens and all 16 native state names. Otherwise it falls back to
    `anyascii`.
- **Names:**
  - lowercased;
  - URLs, phone numbers and "| …" suffixes removed; "&" and "+" become "and";
  - dotted acronyms joined ("S.A.R.L." → "sarl");
  - legal forms canonicalized and split off (pvt, ltd, llc, llp, inc, corp, co, sarl, sas, sasu, eurl, ei,
    snc, sci…);
  - honorifics and stop words dropped.
- **Addresses:**
  - state names → postal codes (US, India);
  - street-type abbreviations canonicalized (US and French: st, rd, ave, blvd, rue, imp, all, rte…);
  - "n°" cleaned; ordinal suffixes and leading zeros stripped;
  - numbers extracted as a set.
- These hand-written tables are generic text-normalization rules, not lookups of any business, address or
  registry database (Appendix C). No external data or service is used anywhere.

### 4.2 Pair features (about 60)
- **Name:**
  - rapidfuzz ratio, token-set, token-sort, partial ratio and Jaro-Winkler on the core name;
  - ratio on the full and the spaceless name; partial ratio on the spaceless name;
  - exact-equality flags; token counts, common tokens and tokens missing on either side;
  - legal-form counts, overlap and conflict; alias marker (dba/aka/fka/formerly/née).
- **Address:**
  - ratio, token-set, token-sort and partial ratio on the canonical address; token-set on its alphabetic part;
  - a **"clean address"** token-set and ratio. These ignore words that are frequent in S2/S3 but almost absent
    from S1 of the same country (added region names, "po box", generator typos); the word list is learned
    without labels.
  - exact-equality flag; missing-address flag.
  - Address similarities are left missing when the S2/S3 address is empty.
- **Numbers:**
  - number-set sizes, overlap, fractions and conflict flag;
  - **fuzzy house numbers** (best ratio, minimum edit distance, containment), because true copies often
    carry a perturbed number (208 vs 2084).
- **Blocking:** combined, name and address cosine; blocking rank.
- **Distractor-word signals** for the tokens in the S2/S3 name that are absent from the candidate's name:
  - **Supervised:** the smoothed historical match rate of those tokens. Computed out-of-fold on train and
    from all train data for test.
  - **Label-free, computed per country on the data at hand:**
    - how often the word occurs in S1 names relative to S2/S3 names (inserted distractor words are frequent
      in S2/S3 but almost never occur in S1);
    - how common it is, **as a share of the country's S2/S3 records**. A share, unlike a count, does not
      change with the size of the dataset.
- **Competition within the record's candidate list:**
  - gaps to the best candidate for 7 key scores; margin to the second-best blocking score; number of candidates;
  - **address competition:** whether the pair is the record's only candidate with the same street and house
    number, the number of such candidates, and the address-score margin to the runner-up. Several French S1
    entities often share a street.
- **S1 side:** how many S2/S3 records rank this S1 first, and how many list it as a candidate.
- **Other:** source (S2/S3) and native-script flags.

**Most important features (gain, stage 1):**
1. Margin to the second-best candidate
2. Best fuzzy house-number ratio
3. Blocking rank
4. Number-overlap fraction
5. Clean-address token-set
6. Distractor-word frequency share
7. Supervised distractor-word match rate

### 4.3 Stage-1 model and vocabulary dropout
- **Model type:** LightGBM binary classifier (MIT licence).
- **Settings:** 127 leaves, learning rate 0.05, feature and bagging fraction 0.8, up to 3,000 trees with
  early stopping on a held-out 10% of records.
- **Training data:** pairs of a 60% sample of S2/S3 records (5.7M pairs per fold).

The supervised word rates exist only for words seen in training. A French word would get the prior. To
prepare the model for that case, **vocabulary dropout** replaces the supervised rates by the prior for a
random 50% of training records, so the model also learns to rely on the label-free word statistics.
- **"Masked" proxy:** re-scoring out-of-fold with the supervised rates hidden for *every* record imitates an
  unseen language.
- Without dropout this proxy falls to 0.928. With dropout it is 0.983, only 0.0005 below the unmasked score.

### 4.4 Three cross-encoders on the uncertain band
Each cross-encoder reads the raw text of both records side by side,
`"S1 name | S1 address" [SEP] "S2/S3 name | S2/S3 address"`, so it sees casing, typos, legal forms, numbers and
aliases directly. It is fine-tuned as a binary match classifier (binary cross-entropy, AdamW, lr 3e-5, linear
warm-up and decay, batch 64).
- **Scope:** only pairs with stage-1 probability between 0.02 and 0.98. That is 1.05M train pairs (39%
  positive) and 0.93M test pairs of the countries with training labels; confident pairs are left to the tree model.
- **Out-of-fold:** the model for fold f is trained on the band pairs of the other fold (the same S1-grouped
  folds as LightGBM) and scores fold f. Test pairs get the average of both fold models.

| Model (all MIT) | Setup | Hardware, training speed | Band log-loss alone | GBDT + all cross-encoders so far |
|---|---|---|---|---|
| — | GBDT stage 1 alone | — | 0.3597 | — |
| a) `multilingual-e5-small`, first 6 of 12 layers | embeddings frozen, 1 epoch, ≤ 64 tokens | Apple M4 GPU, 333 pairs/s | 0.3828 | 0.2873 |
| b) `multilingual-e5-small`, 12 layers | embeddings frozen, 1 epoch, ≤ 64 tokens | Apple M4 GPU, 156 pairs/s | 0.3295 | 0.2624 |
| c) `multilingual-e5-base` (278M) | fully fine-tuned, 2 epochs, ≤ 96 tokens, fp16 | NVIDIA RTX 4060 laptop GPU, 219 pairs/s | **0.2880** | **0.2378** |

- Freezing the 250k-token embedding table (96M of e5-small's 118M parameters) made a) and b) about 3.5× faster
  on a laptop GPU. Model c) is fully fine-tuned and is the strongest single model.
- The models make different errors: with all three, wrong decisions on the band at t = 0.7 fall from 172.9k
  (GBDT alone) to 118.4k.
- **Not used for countries without labelled training data** (France). There, the cross-encoder turned out to
  be harmful (section 4.6).

### 4.5 Stage 2: sibling support (+ cross-encoders)
A real entity usually has several S2/S3 records, and the generator often copies the *same* corrupted variant
into several of them. Stage 1 scores each pair in isolation. Stage 2 adds evidence from the other records
assigned to the same S1 entity. For every pair (x, s), take the records that stage 1 assigns to s with
argmax and p ≥ 0.5 (excluding x) and compute:
- **Stage-1 context:** p, rank, gap to x's best candidate, margin to x's second-best candidate.
- **Sibling counts:** confident siblings of s and the sum of their probabilities; how many records s attracts.
- **Sibling agreement:** best name ratio and address token-set ratio against siblings; exact
  name/address/both matches.
- **Shared deviation:** whether x differs from the S1 record, and whether a sibling carries the *same*
  deviation (a copied typo).
- **Cross-encoders:** for each of the three, its logit plus its rank and margin among x's scored candidates.

Stage 2 is a LightGBM model with the same settings, trained on the same folds, and averaged over three seeds
(7, 101, 202). Its training inputs are all
**out-of-fold**, so no record's own label reaches its features. At test time, both stages use the average of
their two fold models, whose calibration is exactly what the threshold was tuned on.

### 4.6 Decision rule, thresholds and unseen countries
Each S2/S3 record is linked to its highest-probability S1 candidate if p > t, otherwise to nothing. This
enforces the one-S1-per-record structure and naturally yields empty lists for singletons.
- **Countries with labelled training data (US, India): t = 0.7.**
  - Chosen by grid search on out-of-fold predictions for macro F0.5, computed exactly with the challenge
    definition over all 2.2M train S1 entities (singletons included). F0.5 is flat on [0.70, 0.75] (Appendix B).
  - It is also optimal under the label-free test estimate (section 4.7).
- **Countries without labelled training data** are found from the data (present in test, absent from the
  training labels). In this dataset that is France, but no country list is written anywhere in the code. For them:
  - **No cross-encoder.** A submission that used the cross-encoder for France scored 0.00190 lower than one
    that did not, all else equal. That is about 1.3 F0.5 points on France: its extra French links were mostly
    distractors whose patterns (French legal suffixes with a shifted number, organisation-type swaps) never
    appear in the training labels.
  - **Threshold 0.8, calibrated with leaderboard feedback.** We fitted a 2-parameter recalibration
    q = σ(a·logit p + b) of the French probabilities to two measured leaderboard differences, then compared
    thresholds. 0.8 scored +0.00029 over 0.7; a further probe at 0.85 was neutral (−0.000005), so 0.8 is kept.
- **Alternatives tried:**

  | Alternative | Result |
  |---|---|
  | Per-entity expected-F0.5-optimal decision (Poisson-binomial over the entity's link probabilities) | 0.97625 vs 0.97629 for the global threshold (train) |
  | A third stacking round | 0.98547 vs 0.98599 (train) |
  | EM label-shift correction of US/India probabilities (Saerens et al.) for the 2× distractor rate | −0.00011 on the leaderboard: the 18k links it removed were ~77% genuine, so US/India probabilities are already well calibrated near t = 0.7 |
  | Threshold 0.8 for US/India | lower on train (0.98867 vs 0.98875) |

### 4.7 Validation and test-side checks
- **Validation protocol:** 2-fold cross-validation **grouped by S1 entity**.
  - An S2/S3 record belongs to the fold of its true S1 entity; distractors are hashed.
  - Every train record gets an out-of-fold prediction.
  - The challenge metric is computed over all train S1 entities, including competition from all S2/S3 records.

Because test differs from train (2× distractors, an unseen country), every candidate submission also passes
four **label-free** checks:
1. **Link-count parity:** US/India test link counts stay within −0.3%…+1% of the last validated version.
2. **Drift:** the train→test standardized mean difference of every model feature (on each record's top
   candidate) is reviewed, and new features must not add drift.
3. **Calibrated estimate:** plausible test truths are sampled from the model's own calibrated test
   probabilities, and the output is scored against them. The result is corrected by the same estimate's
   error on train.
4. **France patterns:** link rates on French classes with a known expected behaviour.
   - Trade names at their only exact street+number candidate.
   - Words that never keep S1's number.
   - Extra words combined with a different number.

These checks rejected two variants that looked better on train:
- **A per-split "word role" statistic.** Its value shifted on test because of the extra distractors; link
  counts fell 1.6% and the leaderboard score fell.
- **A binary "never keeps the number" word flag.** On train it was nearly perfect (0.03% true), but it made
  the model trust French *mixed* words (groupe, france, developpement: number kept only 18% of the time) and
  added about 27k likely false French links.

---

## 5. Results & Error Analysis

| Version | Main change | Candidate recall | Stage-1 OOF | Stage-2 OOF | Masked proxy | Leaderboard |
|---|---|---|---|---|---|---|
| v1 | single-stage blocking, one model | 97.04% | 0.97629* | – | – | – |
| v2 | exact rerank + stage-2 sibling model | 98.01% | 0.97866 | 0.98199 | – | – |
| v3 | fuzzy house numbers | 98.01% | 0.97966 | 0.98212 | – | – |
| v4 | label-free word statistics | 98.01% | 0.98216 | 0.98442 | 0.92802 | – |
| v5 | + vocabulary dropout | 98.01% | 0.98227 | 0.98443 | 0.98156 | 0.978797 |
| v7 | clean address + relative pruning | 97.86% | 0.98205 | 0.98481 | 0.98137 | – |
| v8 | extra candidate sources, word role, 3× data | 98.07% | 0.98332 | 0.98599 | 0.98323 | 0.976797 |
| v9c | v8 candidates, no role, word share, address competition | 98.07% | 0.98345 | 0.98610 | 0.98292 | – |
| v9b | + cross-encoder a) (6 layers), all countries | 98.07% | 0.98345 | 0.98788 | 0.98292 | 0.982552 |
| v9h | cross-encoder only for countries with training labels | 98.07% | 0.98345 | 0.98788 | 0.98292 | 0.984454 |
| v9h, t = 0.8 for unseen countries | France threshold calibrated | 98.07% | 0.98345 | 0.98788 | 0.98292 | 0.984747 |
| v10 | + cross-encoder b) (12 layers) | 98.07% | 0.98345 | 0.98828 | 0.98292 | 0.985377 |
| v10 + EM label shift | rejected (section 4.6) | 98.07% | 0.98345 | 0.98828 | 0.98292 | 0.985263 |
| v11 | + cross-encoder c) (e5-base, GPU) | 98.07% | 0.98345 | 0.98873 | 0.98292 | 0.986046 |
| v11, t = 0.85 for unseen countries | neutral, not kept | 98.07% | 0.98345 | 0.98873 | 0.98292 | 0.986041 |
| **v11s (final)** | **stage 2 averaged over 3 seeds** | **98.07%** | **0.98345** | **0.98875** | **0.98292** | **0.98606** |

Out-of-fold macro F0.5 on all 2.2M train S1 entities, at t = 0.7 (*v1 at t = 0.6). "Masked proxy" = stage 1
re-scored with the supervised word rates hidden, imitating an unseen language.

- **F0.5 score (macro, out-of-fold, final):** **0.98875**, with US 0.98936, India 0.98784, singletons 0.996.
- **Leaderboard, final:** **0.98606** (from 0.978797 for our first submission).
- **Label-free test estimate** (section 4.7) for the final version: US ≈ 0.986, India ≈ 0.989; France
  ≈ 0.979 is derived from the leaderboard score. For changes affecting US/India, the estimate was within
  0.0001 of the measured leaderboard change every time (e.g. v10 → v11: +0.00075 estimated, +0.00067 measured).
- **Where the train loss comes from** (v7; "oracle" gain if one error class were fixed):

  | Error class | Links | Oracle gain |
  |---|---|---|
  | True S1 never retrieved by blocking | 163.7k | +0.0071 |
  | True S1 ranked first but p < t | 65.9k | +0.0039 |
  | Another S1 ranked first, p < t (65% are addressless exact-name ties) | 47.3k | +0.0020 |
  | Distractor linked | 12.9k | +0.0017 |
  | Linked to the wrong S1 | ~7k | +0.0009 |

  The model's probabilities match the observed true rates in every structural bucket we checked
  (inserted word, number offset, legal form, sibling groups).
- **Common false positives (wrong merges):**
  - distractors whose inserted word also occurs as a harmless noise word ("partners" in the US);
  - records linked to a sibling S1 entity with the same generic name in the same city.
- **Common false negatives (missed matches):**
  1. **Not retrieved:**
     - 42% are records with no address and a generic name shared by many S1 entities;
     - 16% are trade names (partly recovered by the address-anchored source);
     - 15% are records with no address and a noisy name.
  2. **Retrieved but rejected:** heavy typos combined with a shifted house number, which look exactly like
     number-shifted distractors.

**Generalization to France.** No labels exist for France. The pipeline relies on:
- language-agnostic signals: character n-grams, number overlap, candidate and address competition;
- label-free word statistics computed per country;
- vocabulary dropout.

French-specific knowledge is limited to legal forms and street abbreviations (Appendix C). France is detected
from the data as a country without labelled training data and uses the stage 2 without cross-encoders at
threshold 0.8 (section 4.6). On test, the final model:
- links French trade names at their only exact street+number candidate 86% of the time at t = 0.7 (v7: 80%);
- links words that never keep the number only 1.6% of the time (v7: 2.7%);
- keeps France's link count per entity at 3.30 (US 3.39, India 3.35) and its share of entities with no match at
  6.2% (US 5.8%, India 5.9%; train 5.6%).

---

## 6. Conclusion
- **The assignment view carried the design.** Treating the task as "assign each noisy record to at most one
  reference entity", and scoring candidates relative to their competitors, gave a strong, precision-safe matcher.
- **The largest gains came from blocking recall at a small candidate set, and from context.** Blocking used
  an exact rerank, relative pruning and targeted extra sources; context came from sibling records and three
  cross-encoders on the uncertain pairs (+0.0075 on the leaderboard in total, from 0.9788 to 0.9861).
- **The most important lesson concerns the train→test shift.** Statistics computed on each dataset
  separately can change meaning when the distractor rate changes. Label-free checks on the test side
  (link parity, drift, calibrated estimates, targeted class rates) caught two variants that improved train
  but would have hurt the leaderboard.
- **A country without training labels needs its own caution.** The same cross-encoder that helped the US and
  India hurt France, and only a routing rule found from the data (no labels → no cross-encoder, calibrated
  threshold) kept France's score.

---

## Appendix

### A. Code Artefacts
Complete, runnable code is in `code/business_entity_resolution/`:
- `src/run_all.sh <dataset_dir> <work_dir> <output_dir>` regenerates `output/matching_results.tsv` and
  `output/candidate_pairs.tsv` from the raw TSVs. Every final setting is written in the script.
- Steps: `io_utils.py` → `normalize.py` → `blocking.py` → `featurize.py` → `train.py` / `decide.py` →
  `predict.py` (stage 1) → `stage2.py` without cross-encoders (unseen countries) → `crossenc.py` (a, b) and
  `crossenc_gpu.py` (c) → `stage2.py` → `train.py --stage 2` (3 seeds) → `blend_seeds.py` → `predict.py`.
- `README.md` documents each step, its outputs, runtime (≈ 2 h for the tree pipeline, ≈ 4 h 45 min for
  cross-encoders a) and b) on an Apple M4, ≈ 3.5 h for c) on an RTX 4060) and memory (≈ 11 GB peak).
- `requirements.txt` pins all dependencies (MIT, Apache-2.0, BSD or ISC). The models are LightGBM (MIT),
  `intfloat/multilingual-e5-small` (MIT, 118M parameters) and `intfloat/multilingual-e5-base` (MIT, 278M
  parameters), all well under the 8B limit.

### B. Additional Results
- **Threshold sweep (final stage 2, out-of-fold macro F0.5):**

  | t | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 |
  |---|---|---|---|---|---|
  | F0.5 | 0.98859 | 0.98870 | 0.98875 | 0.98875 | 0.98869 |

- **Feature additions, one at a time** (stage 1, 20% sample, t = 0.7; masked = unseen-vocabulary proxy):

  | Configuration | OOF F0.5 | Masked |
  |---|---|---|
  | v8 candidates, v7 features (no word role) | 0.98266 | 0.98197 |
  | + word frequency as a share (size-invariant) | 0.98265 | 0.98195 |
  | + address competition | 0.98284 | 0.98233 |

### C. Hand-Written Normalization Tables (full disclosure)
Apart from the data itself, the only knowledge in the pipeline is the small set of static text-normalization
tables below. They canonicalize spelling variants that the problem statement itself names ("Corp vs.
Corporation, Pvt vs. Private, Ltd vs. Limited", "Rd vs. Road, St vs. Street").
- They contain **no business names, no specific addresses and no record-level information**.
- They are **not** derived from, or looked up in, any external database, registry, geocoder, API or
  internet source.
- They are fixed in the source code.

| # | Table (in `src/normalize.py` unless noted) | Entries | Purpose | Examples |
|---|---|---|---|---|
| 1 | `LEGAL`: legal-form synonyms | 29 → 20 canonical forms | Split the legal form off the name and compare it separately | private/pvt → `pvt`; limited → `ltd`; incorporated → `inc`; company/cie → `co`; sarl, sas, sasu, eurl, ei, snc, sci |
| 2 | `NAME_DROP`: name stop words and honorifics | 22 | Ignore words that carry no identity | the, and, of, de, du, la, www, com, mr, mrs, smt, sri, shri |
| 3 | `US_STATES`: US state names → USPS codes | 51 | Make "Illinois" and "IL" identical | new york → `ny`, texas → `tx` |
| 4 | `IN_STATES`: Indian state/UT names → codes | 39 | Make "Tamil Nadu" and "TN" identical | tamil nadu → `tn`, uttar pradesh → `up`, delhi → `dl` |
| 5 | `ADDR_ABBR`: street-type and direction abbreviations | 56 | Canonicalize address tokens (US, India, France) | street/saint → `st`, road → `rd`, avenue/av → `ave`, boulevard/bd → `blvd`, r → `rue`, impasse → `imp`, first → `1` |
| 6 | `ADDR_DROP`: address filler words | 9 | Ignore prefixes like "Door No", "H.NO" | no, door, hno, number, null, city |
| 7 | `ALIAS_RE` (in `src/features.py`): alias markers | 9 phrases | Flag names such as "X dba Y" | dba, aka, fka, formerly, née, doing business as |

The native-script → Latin dictionary (e.g. "praibhet" → "private", "தமிழ்நாடு" → "tn") is **not** hand-written.
It is learned automatically from the training matches (section 4.1).

**Ablation.** `src/ablation_mini.py` switches all seven tables off (`ER_NO_TABLES=1`), leaving only generic
cleaning, the learned script map and the `anyascii` fallback. It then re-runs normalization and candidate
generation in memory, for every train country, on all S1 records and a random sample of 100,000 S2/S3
records per country (same seed for both runs). It reports the share of true links retrieved at rank 1 and
within the top 10:

| Candidate recall of true links | India, with tables | India, without tables | US, with tables | US, without tables |
|---|---|---|---|---|
| recall@1 | 95.81% | 95.98% | 96.84% | 95.94% |
| recall@10 | 97.62% | 97.72% | 98.32% | 97.72% |

- **India:** removing every hand-written table changes retrieval by +0.1 to +0.2 points. The learned script
  map and character n-grams do all the work.
- **US:** it drops by 0.6 to 0.9 points, mostly from state-name and street-abbreviation canonicalization
  ("Illinois" vs "IL", "Street" vs "St").

The tables are therefore minor normalization aids; the pipeline's quality does not depend on them.
