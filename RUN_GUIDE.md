# Reproduction guide

This archive contains source code and saved result artifacts. Raw/processed datasets and trained checkpoints are intentionally excluded to keep the submission size manageable. The preparation and training scripts recreate them.

On a clean extraction, run the full reproduction command below before using the quick, verification, or analysis commands. Those shorter commands expect prepared data and trained checkpoints to exist.

## Environment

Use Python 3.11 in a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The compact neural models support CPU, CUDA, and Apple MPS. CUDA is strongly recommended for DistilBERT fine-tuning. Small numeric differences across hardware are expected.

## Inspect the submitted results

The consolidated summary is `results/FINAL_SUMMARY.md`. Detailed metrics, predictions, tables, confusion matrices, and figures are under `results/`.

## Run tests

Tests that depend on prepared sequence files require the data pipeline to have been run first.

```bash
python -m unittest discover -s tests -v
```

## Full reproduction

Run from the project root with an internet connection:

```bash
chmod +x run_all.sh
./run_all.sh --from-scratch
```

The command asks for confirmation because it recreates `data/`, `checkpoints/`, and the main-study result directories. It then:

1. downloads and prepares HC3;
2. deduplicates texts and creates question-grouped splits;
3. builds TF-IDF and token-sequence representations;
4. trains Surface LR, TF-IDF LR, TF-IDF MLP, TextCNN, vanilla RNN, BiLSTM, and DistilBERT;
5. runs the main evaluations and follow-up analyses;
6. regenerates figures and `results/FINAL_SUMMARY.md`.

This is a multi-hour run on a laptop. DistilBERT was originally trained on CUDA using `configs/distilbert_server.yaml`; `configs/distilbert.yaml` uses the same effective batch size with lower device memory.

## Useful targeted commands

```bash
python -m src.evaluation.verify_results
python -m src.evaluation.bootstrap_confidence_intervals
python -m src.evaluation.evaluate_content_robustness
python -m src.evaluation.analyze_detection_errors
python -m src.evaluation.make_figures
python -m src.reporting.final_report
```

Follow-up experiments can be run separately:

```bash
python -m src.experiments.heldout_domain --models surface tfidf_lr tfidf_mlp text_cnn
python -m src.experiments.augmentation_training --models surface tfidf_lr text_cnn
python -m src.data.prepare_mage_broader
python -m src.experiments.mage_broader --include-augmented
```

`src.data.prepare_mage_broader` downloads the official MAGE files. The original GPT-4 OOD transfer result remains tied to the frozen processed file used in the main study; a later re-download is audited separately and should not be described as byte-for-byte identical.

## Label and evaluation conventions

- `0` = human-written; `1` = AI-generated.
- Vectorizers and vocabularies are fit on training text only.
- HC3 splits are grouped by question and checked for exact-text overlap.
- Decision thresholds are selected on validation data only.
- MAGE is an external test set; its labels are converted to the project convention and its thresholds are not retuned.
