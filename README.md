# Tonal ASR for Mandarin: implicit vs explicit F0 (AISHELL-1)

Code and results for the manuscript "Phonological Constraints and Acoustic
Variation in Automatic Speech Recognition for Tonal Languages: A Study on
Mandarin Chinese" (PLOS ONE, PONE-D-26-41910).

## Contents
- `notebooks/tonal_asr_kaggle.ipynb` : full pipeline (data discovery, tone-aware
  text, F0 extraction, wav2vec 2.0 + CTC model, training, evaluation, figures).
  Set `condition` to `"A"` (implicit, waveform only) or `"B"` (explicit F0 fusion).
- `scripts/paired_bootstrap.py` : paired bootstrap (2,000 resamples) comparing
  Condition A and B on global and sandhi-context Tone Error Rate.
- `results/` : scores, tone confusion counts, stratified error rates, training
  history (A), test references, hypotheses for both conditions, test manifest,
  vocabulary, and the bootstrap output.
- `figures/` : figures used in the manuscript.

## Data
AISHELL-1 is not redistributed here. Download it from OpenSLR:
http://www.openslr.org/33/ (open access). The notebook was run on a Kaggle copy
that exposes a single pool of training audio, so dev/test were sampled from it
and are NOT speaker disjoint; see Section 5.1 of the paper.

## Reproduce
1. Attach AISHELL-1 on Kaggle (GPU), open the notebook, set `condition`, run all cells (~3 h per condition on a T4).
2. After both conditions finish: `python scripts/paired_bootstrap.py`
   (needs `pypinyin`, `numpy`; uses the files in `results/`).

## Results (500 test utterances, same split for both conditions)
| System | CER % | SegER % | TER % | Sandhi TER % |
|---|---|---|---|---|
| A: implicit | 18.27 | 5.87 | 3.09 | 7.32 |
| B: explicit F0 | 18.80 | 6.08 | 3.26 | 6.06 |

Paired bootstrap: neither difference is statistically significant (global TER
p = 0.33; sandhi TER p = 0.25). See `results/comparison_A_vs_B.json`.

## License
MIT (code). AISHELL-1 has its own license (Apache 2.0, see OpenSLR).
