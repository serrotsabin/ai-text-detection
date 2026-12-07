#!/usr/bin/env bash
# One entry point for every experiment. Run from the project root inside the virtual environment.
#
#   ./run_all.sh --from-scratch       first run in a clean clone: prepare data and train all main models
#   ./run_all.sh --quick              ~5 min smoke test after data/checkpoints exist (writes to quick_check/)
#   ./run_all.sh                      full follow-up run after data/checkpoints exist (skips finished folds / models)
#   ./run_all.sh --only heldout       one stage: check | tests | verify | analyses | heldout | augmentation | mage | figures | report
#
# Options
#   --rerun                     retrain held-out-domain folds and augmentation models even if results exist
#   --with-recurrent            also run vanilla RNN and BiLSTM in held-out-domain and augmentation (slow: ~1-2 h extra on a Mac)
#   --with-distilbert-heldout   also fine-tune DistilBERT five times for held-out-domain (very slow on a laptop: several hours)
#   --skip-mage-download        use MAGE CSVs already placed in data/raw/mage/
#   --mage-sample N             evaluate a stratified N-text sample of the 60k MAGE main test instead of all of it
#   --from-scratch              FIRST re-run the original pipeline (data prep, training of all 7 models, evaluation);
#                               overwrites checkpoints/ and results/ of the main study. Takes hours. Not needed for submission.
set -euo pipefail

PY="${PYTHON:-python}"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

QUICK=0; RERUN=""; RECURRENT=0; DB_HELDOUT=0; MAGE_DL=1; MAGE_SAMPLE=""; ONLY=""; SCRATCH=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick) QUICK=1 ;;
    --rerun) RERUN="--force" ;;
    --with-recurrent) RECURRENT=1 ;;
    --with-distilbert-heldout) DB_HELDOUT=1 ;;
    --skip-mage-download) MAGE_DL=0 ;;
    --mage-sample) MAGE_SAMPLE="--main-test-sample $2"; shift ;;
    --only) ONLY="$2"; shift ;;
    --from-scratch) SCRATCH=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
  shift
done

mkdir -p logs
want() { [[ -z "$ONLY" || "$ONLY" == "$1" ]]; }
stage() { echo; echo "=================== $1 ($(date '+%H:%M:%S')) ==================="; }
run() { local name="$1"; shift; echo "+ $*"; "$@" 2>&1 | tee "logs/${name}.log"; }

if [[ $QUICK -eq 1 ]]; then
  stage "QUICK SMOKE TEST (writes only to quick_check/)"
  run quick_check "$PY" scripts/check_environment.py || true
  run quick_tests "$PY" -m unittest discover -s tests -v
  run quick_heldout "$PY" -m src.experiments.heldout_domain --models surface tfidf_lr tfidf_mlp text_cnn --domains medicine \
      --subsample 2500 --max-epochs 1 --out-root quick_check --force
  run quick_augmentation "$PY" -m src.experiments.augmentation_training --models surface tfidf_lr text_cnn \
      --subsample 2000 --max-epochs 1 --out-root quick_check --force
  run quick_mage "$PY" -m src.experiments.mage_broader --models surface tfidf_lr --out-root quick_check
  echo; echo "Quick smoke test finished: every pipeline ran. Results in quick_check/ are NOT real results (tiny data, 1 epoch)."
  exit 0
fi

if [[ $SCRATCH -eq 1 ]]; then
  stage "FROM SCRATCH: original main-study pipeline"
  read -r -p "This overwrites checkpoints/ and results/ of the main study and takes hours. Type YES to continue: " ok
  [[ "$ok" == "YES" ]] || { echo "aborted"; exit 1; }
  for m in download_hc3 prepare_hc3 deduplicate_hc3 split_hc3 audit_hc3 prepare_sequences prepare_mage_ood_gpt; do
    run "scratch_$m" "$PY" -m "src.data.$m"; done
  run scratch_surface "$PY" -m src.training.train_surface_baseline
  run scratch_lr "$PY" -m src.training.train_logistic_regression
  run scratch_mlp "$PY" -m src.training.train_tfidf_mlp
  run scratch_cnn "$PY" -m src.training.train_text_cnn
  run scratch_rnn "$PY" -m src.training.train_recurrent --config configs/vanilla_rnn.yaml
  run scratch_bilstm "$PY" -m src.training.train_recurrent --config configs/bilstm.yaml
  run scratch_distilbert "$PY" -m src.training.train_distilbert --config configs/distilbert.yaml
  for m in bootstrap_confidence_intervals evaluate_formatting_robustness evaluate_content_robustness evaluate_mage_transfer \
           benchmark_end_to_end_efficiency analyze_detection_errors; do
    run "scratch_$m" "$PY" -m "src.evaluation.$m"; done
fi

if want check; then stage "1/9 environment check"; run check "$PY" scripts/check_environment.py; fi
if want tests; then stage "2/9 unit tests"; run tests "$PY" -m unittest discover -s tests -v; fi
if want verify; then
  stage "3/9 verify data, results and checkpoints"
  run verify "$PY" -m src.evaluation.verify_results
fi

if want analyses; then
  stage "4/9 per-domain metrics, capitalization and DistilBERT robustness"
  run per_domain "$PY" -m src.evaluation.per_domain_metrics
  run capitalization "$PY" -m src.evaluation.evaluate_capitalization_robustness
  if [[ -f checkpoints/distilbert/model.safetensors ]]; then
    run distilbert_robustness "$PY" -m src.evaluation.evaluate_distilbert_robustness
  else echo "DistilBERT checkpoint missing: skipping DistilBERT robustness (saved results are kept)"; fi
fi

if want heldout; then
  stage "5/9 held-out-domain test"
  run heldout "$PY" -m src.experiments.heldout_domain --models surface tfidf_lr tfidf_mlp text_cnn $RERUN
  [[ $RECURRENT -eq 1 ]] && run heldout_recurrent "$PY" -m src.experiments.heldout_domain --models vanilla_rnn bilstm $RERUN
  [[ $DB_HELDOUT -eq 1 ]] && run heldout_distilbert "$PY" -m src.experiments.heldout_domain --models distilbert $RERUN
  true
fi

if want augmentation; then
  stage "6/9 augmentation training"
  run augmentation "$PY" -m src.experiments.augmentation_training --models surface tfidf_lr text_cnn $RERUN
  [[ $RECURRENT -eq 1 ]] && run augmentation_recurrent "$PY" -m src.experiments.augmentation_training --models bilstm $RERUN
  true
fi

if want mage; then
  stage "7/9 broader MAGE subsets"
  if [[ $MAGE_DL -eq 1 ]]; then run mage_prepare "$PY" -m src.data.prepare_mage_broader
  else run mage_prepare "$PY" -m src.data.prepare_mage_broader --no-download; fi
  run mage_eval "$PY" -m src.experiments.mage_broader --include-augmented $MAGE_SAMPLE
fi

if want figures; then stage "8/9 figures"; run figures "$PY" -m src.evaluation.make_figures; fi
if want report; then stage "9/9 final summary"; run report "$PY" -m src.reporting.final_report; echo "Open results/FINAL_SUMMARY.md"; fi
echo; echo "Done at $(date '+%H:%M:%S'). Logs are in logs/."
