# arabic-english-text-classification-hf

[![CI](https://github.com/Brahimi-Hachem/arabic-english-text-classification-hf/actions/workflows/ci.yml/badge.svg)](https://github.com/Brahimi-Hachem/arabic-english-text-classification-hf/actions)

Binary sentiment (positive / negative) on Arabic tweets: a TF-IDF + logistic regression baseline against a fine-tuned multilingual transformer (XLM-RoBERTa base, from Hugging Face), with an error analysis by dialect marker.

## Problem
Most Arabic text on social media is informal and mixes dialects, so a model trained on formal text may fail on it. I wanted to know two things: whether a fine-tuned multilingual transformer beats a cheap character n-gram model on short Arabic tweets, and whether the errors cluster around informal or dialect text. The second question matters more to me. A customer-feedback tool that works on news Arabic but not on the way people actually write would look good in a demo and fail in production.

I kept the baseline cheap and standard on purpose. If a transformer only wins by a small margin over a model that trains in seconds on a CPU, the honest answer is that the extra cost has to be justified by something else.

The question: on a de-duplicated, stratified test split, how much does the transformer gain over the baseline in macro-F1, is the gain larger than the uncertainty of the test set, and where do both models fail?

## Data
- Source: `asas-ai/Arabic_Sentiment_Twitter_Corpus` on the Hugging Face Hub, pinned revision `36a4fddb`.
- Licence: CDLA-Sharing-1.0 (stated on the dataset card). Raw data is not committed. Download with `python data/download.py`.
- Size: 56,795 rows as published (45,275 train, 11,520 test). Labels: `pos` and `neg` only, no neutral class.
- Language: Arabic. The card does not state the dialect mix. Most rows look informal to me on reading samples, but I did not label dialect, so I cannot give a share. My marker list flags only about 6% of test rows, so the corpus is not "mostly dialect" by this measure. Treat that claim as unverified.
- Duplicates: 21,041 rows (37%) repeat a text that appears elsewhere, and 2,512 texts appear in both the original train and test files. I removed duplicates and dropped the 122 texts that carry both labels. That leaves 35,629 unique texts.

Details and checksums: `data/README.md`.

## Approach
- **Cleaning (both models).** Remove URLs and `@mentions`, drop `#` signs and Arabic diacritics and tatweel, shorten runs of 3+ identical characters to 2. Letter forms are kept as written.
- **Split.** Stratified 80 / 10 / 10 by label, seed 42: 28,503 train, 3,563 validation, 3,563 test. The test set is used once per model, after all choices are made.
- **Baseline.** TF-IDF on character n-grams (`char_wb`, 2 to 5, min_df 2, sublinear tf), logistic regression. C chosen from {0.3, 1, 3, 10} by validation macro-F1 (C = 3).
- **Transformer.** `xlm-roberta-base` (278M parameters) with a 2-class head, fine-tuned for 3 epochs. AdamW, learning rate 2e-5, weight decay 0.01, batch 32, max length 96 tokens, 6% linear warm-up, bf16 autocast, seed 42. The epoch is chosen by validation macro-F1 (epoch 2). The test set is scored at each epoch for logging only.
- **Metrics.** Macro-F1 as the main score, accuracy, confusion matrix. 95% intervals are percentile bootstrap intervals over the 3,563 test rows (2,000 resamples). The gain of the transformer over the baseline is a paired bootstrap on the same resampled rows.
- **Error analysis.** Error rates per slice: dialect marker present or absent (groups: Maghrebi, Egyptian, Gulf, Levantine), text with Latin letters, short and long texts.

## Results
Numbers come from `results/baseline.json`, `results/transformer.json` and `results/report.json`. Test set: 3,563 rows, de-duplicated, stratified.

| Model | Macro-F1 (95% CI) | Accuracy | Errors |
|---|---|---|---|
| TF-IDF char n-gram + logistic regression (C = 3) | 0.924 (0.915 to 0.933) | 0.925 | 269 |
| XLM-RoBERTa base, fine-tuned (epoch 2 of 3) | 0.932 (0.924 to 0.941) | 0.933 | 240 |

- Transformer minus baseline, macro-F1, paired bootstrap: +0.008 (95% CI +0.0001 to +0.016). The interval only just excludes zero. This is one seed and one split, so the gain is small and fragile.
- Both models are wrong on 146 test rows (4.1%).
- Confusion matrices (rows = true neg, pos; columns = predicted neg, pos): baseline [[1679, 150], [119, 1615]]; transformer [[1760, 69], [171, 1563]]. The transformer makes fewer false positives and more false negatives.
- Validation macro-F1 by epoch for the transformer: 0.933, 0.937, 0.936. The gap between epochs is small.
- Training: 475 s on an NVIDIA RTX 5060 Ti 16 GB, peak GPU memory 5.6 GB.

Error rate by slice (baseline / transformer):

| Slice | n | Baseline | Transformer |
|---|---|---|---|
| All test rows | 3,563 | 7.6% | 6.7% |
| Any dialect marker | 223 | 7.6% | 7.2% |
| No dialect marker | 3,340 | 7.5% | 6.7% |
| Latin letters present | 98 | 5.1% | 6.1% |
| Up to 30 characters | 1,211 | 3.6% | 3.3% |
| Over 100 characters | 629 | 16.1% | 15.3% |
| Egyptian marker | 140 | 10.7% | 10.7% |
| Gulf marker | 66 | 3.0% | 0.0% |
| Levantine marker | 16 | 12.5% | 6.3% |
| Maghrebi marker | 8 | 0.0% | 0.0% |

What this says: errors grow with length, and both models fail more on long texts. The transformer is not clearly worse on marked dialect text. The marker slices are too small to say more, and the Maghrebi slice (8 rows) is no evidence at all.

## Limits
- **Dialect is not measured.** I have no dialect labels. The marker list is hand-written, covers about 6% of test rows, and was not checked by a native speaker. The dialect result is a weak signal, not a finding about Algerian Arabic.
- **Labels.** The card does not say how the labels were made. Without that, I cannot estimate label noise, and an error may be a label error.
- **Single split, single seed.** The bootstrap measures test-set sampling noise only. It does not cover seed or split variation, which for fine-tuning can be larger than the 0.8-point gain.
- **De-duplication changes the task.** Scores on the published split would not be comparable to these numbers.
- **Model size.** I planned a small multilingual model. I used XLM-RoBERTa base (278M parameters) because it is the standard multilingual baseline and fits the time budget. Hyperparameters were fixed, not tuned, beyond the epoch and the baseline C.
- **Binary task.** No neutral class, so results say nothing about mixed or neutral tweets.

## How to run
```powershell
./tasks.ps1 setup                      # venv + package with dev extras (CI-safe, no torch)
./tasks.ps1 test                       # ruff + pytest, no network, no GPU
.\.venv\Scripts\python data/download.py                # downloads the corpus into data/raw/ (about 4 MB)
.\.venv\Scripts\python -m arabic_english_nlp.run baseline
# GPU step: install a CUDA build of torch first (see pyproject extra `gpu`), then:
.\.venv\Scripts\python -m arabic_english_nlp.run transformer --epochs 3
.\.venv\Scripts\python -m arabic_english_nlp.run report
```
Tested on a clean clone: not yet.

## Project structure
```
src/arabic_english_nlp/   package code (data, baseline, transformer, metrics, run)
tests/                    pytest tests (CI: no GPU, no network)
data/                     download script and README; raw and processed data are git-ignored
results/                  metrics json only
figures/                  (none yet)
```

## Next steps
- Run three to five seeds and report the spread, so the transformer gain has a real uncertainty.
- Label a small sample (about 200 rows) for dialect and check the marker list with a native speaker.
- Compare with a smaller multilingual model, as originally planned.

## Licence
Code: MIT (see LICENSE). Data: CDLA-Sharing-1.0, see the Data section.

## Built with AI assistance
Built with AI assistance for scaffolding and review; data choices, analysis and write-up are mine.
