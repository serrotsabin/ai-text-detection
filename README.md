# AI-Generated Text Detection: Accuracy, Efficiency, Robustness, and Transfer

CS 590 Deep Learning final project (Abin Timilsina, Sabin Ghimire).

**Research question.** How closely can compact statistical and neural detectors approach a fine-tuned transformer, and how do their accuracy, computational cost, robustness and cross-domain transfer compare?

**Input → output.** The input is one English text answer. Each model outputs P(AI | text) and a label: `0` = human-written, `1` = AI-generated (this convention is used everywhere; MAGE's opposite convention is inverted during preparation).

> **To run anything, follow [`RUN_GUIDE.md`](RUN_GUIDE.md)** (environment setup, full reproduction and targeted commands).
> `results/FINAL_SUMMARY.md` collects the main result tables after a complete run.

## What is in this package

| Part | Where |
|---|---|
| Saved metrics, predictions, confusion matrices, tables, and figures | `results/` |
| Data preparation and download code | `src/data/` (datasets are not included in this archive) |
| Model and training code | `src/models/`, `src/training/` (checkpoints are not included) |
| Figures (HC3 bars with CIs, ROC/PR curves, efficiency, transfer, robustness, per-domain, held-out-domain, augmentation, broader MAGE) | `results/figures/` |
| Main-study evaluation code | `src/evaluation/` |
| Follow-up experiments (held-out domain, augmentation, broader MAGE) | `src/experiments`, `src/data/prepare_mage_broader.py` |
| One-command runner, environment check, verification, report | `run_all.sh`, `scripts/check_environment.py`, `src/evaluation/verify_results.py`, `src/reporting/final_report.py` |
| Tests (16) | `tests/` |

## Datasets

**HC3** (Guo et al., 2023): 24,322 questions with human and ChatGPT answers in five domains (Reddit ELI5, finance, medicine, open QA, Wikipedia CS/AI). Flattened to 85,431 answers (58,546 human, 26,885 AI); 6,100 exact duplicate texts removed → 79,331. Split **by question** (stratified by domain), verified zero question overlap and zero exact-text overlap; frozen split-manifest SHA-256 `e8872cc801c6c87c42e6c643d6002740e5fb209136dc9712ab12436d77537d5e`.

| Split | Human (0) | AI (1) | Total |
|---|---:|---:|---:|
| Train | 37,149 | 18,349 | 55,498 |
| Validation | 7,973 | 3,957 | 11,930 |
| Test | 7,964 | 3,939 | 11,903 |

**MAGE** (Li et al., ACL 2024), used only for testing, never for training or threshold tuning:
* GPT-4 unseen-domain set (main study): 1,562 texts (762 human, 800 GPT-4), no overlap with HC3.
* Broader subsets (follow-up, downloaded by `src/data/prepare_mage_broader.py`):
  * expanded paraphrase set, 2,362 texts: the same 762 human texts plus 800 GPT-4 texts and 800 human texts paraphrased by GPT-3.5 (MAGE labels every paraphrase machine-generated);
  * main test, 56,819 texts after cleaning (28,741 human, 28,078 AI) from 10 domains and 27 generators, with per-domain and per-generator-family breakdowns.
  Exact duplicates and any text that also appears in HC3 are removed.

## Models

| Representation | Model | Selected setting |
|---|---|---|
| 20 surface features (length, punctuation, whitespace, lexical diversity) | Logistic regression | C = 100, balanced class weights |
| TF-IDF word 1–2-grams (100k) | Logistic regression | C = 10 |
| TF-IDF word 1–2-grams (20k) | MLP | hidden 256, dropout 0.5, LR 5e-4 |
| Learned 128-d embeddings (30k vocab, ≤ 383 tokens) | TextCNN | 128 filters × {3,4,5}, dropout 0.5, LR 5e-4 |
| same | Vanilla RNN | hidden 128, LR 5e-4 |
| same | BiLSTM | hidden 64 per direction, LR 1e-3 |
| WordPiece (≤ 256 tokens) | DistilBERT (fine-tuned) | LR 2e-5, weight decay 0.01, batch 32, 2 epochs, 10% warm-up |

Protocol: one frozen split, seed 42; hyperparameters, early stopping and the decision threshold τ (grid 0.05–0.95) are selected on validation Macro F1 only; the test set is scored once. Neural models use a class-weighted loss.

## Main results (HC3 held-out test)

| Model | Macro F1 [95% CI] | AUROC | Errors | Median s / 11,903 texts (Mac) | Parameters |
|---|---|---:|---:|---:|---:|
| DistilBERT | 0.9954 [0.9940, 0.9966] | 0.9999 | 49 | 113.37 | 66,955,010 |
| TextCNN | 0.9890 [0.9868, 0.9911] | 0.9994 | 116 | 1.84 | 4,037,377 |
| TF-IDF LR | 0.9841 [0.9815, 0.9867] | 0.9986 | 167 | 0.69 | 100,001 |
| TF-IDF MLP | 0.9828 [0.9798, 0.9855] | 0.9986 | 181 | 0.80 | 5,120,513 |
| BiLSTM | 0.9805 [0.9775, 0.9833] | 0.9977 | 205 | 8.80 | 3,939,457 |
| Surface LR | 0.9548 [0.9506, 0.9587] | 0.9899 | 482 | 1.12 | 21 |
| Vanilla RNN | 0.9397 [0.9349, 0.9444] | 0.9776 | 640 | 3.82 | 3,873,153 |

CIs: 10,000 bootstrap resamples of the 3,573 test questions. Timing: same Apple MPS laptop, raw text → probability (feature extraction / tokenization included), 1 warm-up + 5 runs, median. DistilBERT is ~61.8× slower and has ~16.6× the parameters of TextCNN for +0.0064 Macro F1.

**MAGE GPT-4 zero-shot transfer** (frozen models and thresholds), Macro F1 / AUROC: DistilBERT 0.7366 / 0.8828, Vanilla RNN 0.6279 / 0.7881, Surface LR 0.6160 / 0.6729, TextCNN 0.6089 / 0.8144, TF-IDF LR 0.5627 / 0.7865, TF-IDF MLP 0.5337 / 0.7757, BiLSTM 0.4974 / 0.8003.

**Test-time perturbations** (Macro F1 change, frozen models):

| Model | Spacing normalization | Punctuation removed | 5% letter swaps | Uppercase |
|---|---:|---:|---:|---:|
| DistilBERT | 0.0000 | −0.2719 | −0.0002 | 0.0000 |
| Surface LR | −0.0873 | −0.2385 | +0.0001 | −0.1512 |
| TF-IDF LR | 0.0000 | −0.0006 | −0.0002 | 0.0000 |
| TF-IDF MLP | 0.0000 | −0.0008 | −0.0009 | 0.0000 |
| TextCNN | 0.0000 | −0.0327 | −0.0024 | 0.0000 |
| Vanilla RNN | 0.0000 | −0.0505 | −0.0006 | 0.0000 |
| BiLSTM | 0.0000 | −0.0279 | −0.0049 | 0.0000 |

**Held-out-domain test** (train on four HC3 domains, select on their validation data, test on the fifth): held-out Macro F1; in-domain references are in `results/tables/heldout_domain_summary.csv`. All seven models were run (recurrent models and DistilBERT on the GPU server).

| Held-out domain | n | DistilBERT | TextCNN | TF-IDF LR | TF-IDF MLP | BiLSTM | Surface LR | Vanilla RNN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reddit ELI5 | 9,325 | 0.982 | 0.898 | 0.879 | 0.879 | 0.841 | 0.936 | 0.742 |
| Finance | 1,257 | 0.984 | 0.946 | 0.971 | 0.967 | 0.931 | 0.790 | 0.917 |
| Open QA | 697 | 0.935 | 0.783 | 0.764 | 0.776 | 0.651 | 0.728 | 0.564 |
| Medicine | 382 | 0.950 | 0.997 | 0.987 | 0.987 | 0.995 | 0.842 | 0.987 |
| Wiki CS/AI | 242 | 0.827 | 0.855 | 0.796 | 0.874 | 0.875 | 0.456 | 0.795 |
| **Mean held-out F1** | | 0.936 | 0.896 | 0.879 | 0.896 | 0.858 | 0.750 | 0.801 |
| **Mean change vs in-domain** | | −0.047 | −0.076 | −0.080 | −0.062 | −0.100 | −0.103 | −0.088 |

**Broader MAGE subsets** (frozen models and thresholds): on the 27-generator main test every model is near chance (Macro F1 0.420 to 0.527, AUROC 0.468 to 0.628). DistilBERT's AI recall there is 0.69 on OpenAI GPT-3.5 text but 0.06 or less on FLAN-T5, BigScience, OPT and EleutherAI text. On the expanded paraphrase set DistilBERT reaches 0.621 Macro F1; it detects 59.4% of GPT-4 texts paraphrased by GPT-3.5 but only 33.5% of human texts paraphrased by GPT-3.5, which MAGE labels machine-generated.

Augmentation-training and broader-MAGE results are written to `results/tables/augmentation_summary.csv`, `results/tables/mage_broader_*.csv` and `results/FINAL_SUMMARY.md`.

## Reproducing

Everything is driven by `run_all.sh` (details and timings in `RUN_GUIDE.md`). On a clean installation, first use `--from-scratch` to download the datasets, create the processed splits, and train the checkpoints. The quick, verification, and analysis commands require those prepared artifacts.

```bash
./run_all.sh --from-scratch  # first run in a clean clone; downloads data and trains all models
./run_all.sh --quick         # 3–5 min smoke test after data/checkpoints have been prepared
./run_all.sh                 # follow-up experiments + verification + figures + summary
./run_all.sh --rerun     # also retrain held-out-domain folds and augmentation models on this machine
```

Individual entry points:

```bash
python -m src.evaluation.verify_results                 # 73 checks: data, metrics, headline numbers, checkpoints
python -m src.evaluation.per_domain_metrics
python -m src.evaluation.evaluate_capitalization_robustness
python -m src.evaluation.evaluate_distilbert_robustness
python -m src.experiments.heldout_domain [--models ...] [--force]
python -m src.experiments.augmentation_training [--models ...] [--leave-out punctuation]
python -m src.data.prepare_mage_broader                 # downloads from huggingface.co/datasets/yaful/MAGE
python -m src.experiments.mage_broader --include-augmented
python -m src.evaluation.make_figures
python -m src.reporting.final_report
python -m unittest discover -s tests -v
```

Main-study pipeline (already run; outputs included): `src.data.{download_hc3, prepare_hc3, deduplicate_hc3, split_hc3, audit_hc3, prepare_sequences, prepare_mage_ood_gpt}`, `src.training.{train_surface_baseline, train_logistic_regression, train_tfidf_mlp, train_text_cnn, train_recurrent, train_distilbert}`, `src.evaluation.{bootstrap_confidence_intervals, evaluate_formatting_robustness, evaluate_content_robustness, evaluate_mage_transfer, benchmark_end_to_end_efficiency, analyze_detection_errors}` (`./run_all.sh --from-scratch` reruns all of it). DistilBERT was trained on an NVIDIA RTX PRO 6000 Blackwell (`configs/distilbert_server.yaml`, 190 s); `configs/distilbert.yaml` gives the same effective batch on a Mac.

## Reproducibility notes

* Seed 42 everywhere; question-grouped split frozen by SHA-256; features and vocabularies fit on training text only; thresholds from validation only; MAGE never used for training or tuning.
* Follow-up experiments keep the same rules: held-out-domain folds select on source-domain validation only; augmentation uses a different typo seed (2027) from the test perturbations (42).
* Small numeric differences across hardware (MPS / CUDA / CPU) and library versions are expected. After the datasets and checkpoints have been reproduced or copied into the project, `verify_results.py` checks them against the saved result artifacts.

## Limitations

* HC3's AI answers come from one early ChatGPT version and carry dataset formatting artifacts. In the frozen test split, the targeted punctuation-spacing normalization changed 93.0% of human answers and 0.46% of AI answers.
* DistilBERT truncates 18.9% of HC3 test and 54.0% of MAGE GPT-4 texts at 256 tokens; one training seed per model; no calibration analysis.
* All held-out-domain folds are included in `results/`; re-running the recurrent and DistilBERT folds is optional (`--with-recurrent`, `--with-distilbert-heldout`) because of their training time.
* Binary labels cannot represent edited or mixed human/AI text; false flags on polished human writing are an ethical risk.

## References

Guo et al. 2023 (HC3, arXiv:2301.07597); Li et al. 2024 (MAGE, ACL); Gehrmann et al. 2019 (GLTR); Mitchell et al. 2023 (DetectGPT); Hans et al. 2024 (Binoculars); Verma et al. 2024 (Ghostbuster); Solaiman et al. 2019; Liang et al. 2023; Liu et al. 2019 (RoBERTa); Sanh et al. 2019 (DistilBERT); Kim 2014 (TextCNN); Hochreiter & Schmidhuber 1997 (LSTM); Efron & Tibshirani 1993 (bootstrap).
