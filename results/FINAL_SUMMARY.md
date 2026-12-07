# AI-Generated Text Detection: final results summary

Generated 2026-12-07 08:15. Label convention: 0 = human, 1 = AI. All thresholds chosen on HC3 validation (or source-domain validation for held-out-domain folds).

## Verification

73 of 73 checks passed (results/tables/verification_report.csv).

## Proposal / midpoint / check-in promises

| Promised item | Status | Evidence |
|---|---|---|
| Question-grouped, deduplicated HC3 splits | done | results/tables/data_audit/hc3_cross_split_overlap_counts.csv |
| Six compact models + DistilBERT | done | results/distilbert/hc3_test/metrics.json |
| Macro F1, per-class recall, AUROC, confusion matrices | done | results/text_cnn/hc3_test/confusion_matrix.png |
| Bootstrap confidence intervals | done | results/tables/bootstrap_confidence_intervals.csv |
| ROC / precision-recall curves | done | results/figures/hc3_roc_pr_curves.png |
| Performance by domain | done | results/tables/hc3_per_domain_macro_f1.csv |
| Held-out-domain testing (proposal exp. 02) | done | results/tables/heldout_domain_summary.csv |
| Punctuation / spelling / formatting robustness | done | results/tables/content_robustness_summary.csv |
| Capitalization robustness | done | results/tables/capitalization_robustness.csv |
| DistilBERT robustness | done | results/tables/distilbert_robustness_summary.csv |
| Augmentation training (proposal extension) | done | results/tables/augmentation_summary.csv |
| HC3-to-MAGE transfer | done | results/tables/mage_transfer_summary.csv |
| Broader MAGE subsets (check-in next step) | done | results/tables/mage_broader_summary.csv |
| Computational cost (parameters, end-to-end time) | done | results/tables/end_to_end_efficiency.csv |
| Qualitative error analysis | done | results/tables/error_analysis/representative_errors.csv |

## HC3 held-out test (main study)

| Model | Macro F1 | 95% CI | AUROC | Accuracy | Errors | Median s (Mac) | Parameters |
|---|---|---|---|---|---|---|---|
| DistilBERT | 0.9954 | 0.9940–0.9966 | 0.9999 | 0.9959 | 49 | 113.3715 | 66,955,010 |
| TextCNN | 0.9890 | 0.9868–0.9911 | 0.9994 | 0.9903 | 116 | 1.8351 | 4,037,377 |
| TF-IDF LR | 0.9841 | 0.9815–0.9867 | 0.9986 | 0.9860 | 167 | 0.6876 | 100,001 |
| TF-IDF MLP | 0.9828 | 0.9798–0.9855 | 0.9986 | 0.9848 | 181 | 0.8005 | 5,120,513 |
| BiLSTM | 0.9805 | 0.9775–0.9833 | 0.9977 | 0.9828 | 205 | 8.7988 | 3,939,457 |
| Surface LR | 0.9548 | 0.9506–0.9587 | 0.9899 | 0.9595 | 482 | 1.1225 | 21 |
| Vanilla RNN | 0.9397 | 0.9349–0.9444 | 0.9776 | 0.9462 | 640 | 3.8233 | 3,873,153 |

## HC3 test Macro F1 by domain (in-domain models)

| model | finance | medicine | open_qa | reddit_eli5 | wiki_csai |
|---|---|---|---|---|---|
| BiLSTM | 0.9793 | 0.9921 | 0.9099 | 0.9849 | 0.9249 |
| DistilBERT | 0.9928 | 0.9974 | 0.9844 | 0.9976 | 0.9416 |
| Surface LR | 0.8525 | 0.8587 | 0.8139 | 0.9870 | 0.7551 |
| TF-IDF LR | 0.9896 | 0.9921 | 0.9020 | 0.9888 | 0.9251 |
| TF-IDF MLP | 0.9912 | 0.9921 | 0.8774 | 0.9880 | 0.9462 |
| TextCNN | 0.9896 | 0.9948 | 0.9474 | 0.9921 | 0.9333 |
| Vanilla RNN | 0.9303 | 0.9817 | 0.7961 | 0.9491 | 0.7856 |

## Held-out-domain test (train on 4 HC3 domains, test on the 5th)

In-domain → held-out Macro F1 on the held-out domain's test split.

| held_out_domain | bilstm | distilbert | surface | text_cnn | tfidf_lr | tfidf_mlp | vanilla_rnn |
|---|---|---|---|---|---|---|---|
| finance | 0.979 → 0.931 | 0.993 → 0.984 | 0.852 → 0.790 | 0.990 → 0.946 | 0.990 → 0.971 | 0.991 → 0.967 | 0.930 → 0.917 |
| medicine | 0.992 → 0.995 | 0.997 → 0.950 | 0.859 → 0.842 | 0.995 → 0.997 | 0.992 → 0.987 | 0.992 → 0.987 | 0.982 → 0.987 |
| open_qa | 0.910 → 0.651 | 0.984 → 0.935 | 0.814 → 0.728 | 0.947 → 0.783 | 0.902 → 0.764 | 0.877 → 0.776 | 0.796 → 0.564 |
| reddit_eli5 | 0.985 → 0.841 | 0.998 → 0.982 | 0.987 → 0.936 | 0.992 → 0.898 | 0.989 → 0.879 | 0.988 → 0.879 | 0.949 → 0.742 |
| wiki_csai | 0.925 → 0.875 | 0.942 → 0.827 | 0.755 → 0.456 | 0.933 → 0.855 | 0.925 → 0.796 | 0.946 → 0.874 | 0.786 → 0.795 |

| model | mean_heldout_macro_f1 | mean_change | folds |
|---|---|---|---|
| BiLSTM | 0.8585 | -0.0997 | 5 |
| DistilBERT | 0.9356 | -0.0472 | 5 |
| Surface LR | 0.7504 | -0.1031 | 5 |
| TextCNN | 0.8958 | -0.0757 | 5 |
| TF-IDF LR | 0.8793 | -0.0803 | 5 |
| TF-IDF MLP | 0.8965 | -0.0625 | 5 |
| Vanilla RNN | 0.8010 | -0.0876 | 5 |

## MAGE GPT-4 unseen-domain test (zero-shot, frozen thresholds)

| Model | Macro F1 | AUROC | Human recall | AI recall |
|---|---|---|---|---|
| DistilBERT | 0.7366 | 0.8828 | 0.9488 | 0.5513 |
| TextCNN | 0.6089 | 0.8144 | 0.9777 | 0.3300 |
| TF-IDF LR | 0.5627 | 0.7865 | 0.9829 | 0.2637 |
| TF-IDF MLP | 0.5337 | 0.7757 | 0.9856 | 0.2250 |
| BiLSTM | 0.4974 | 0.8003 | 0.9895 | 0.1787 |
| Surface LR | 0.6160 | 0.6729 | 0.6890 | 0.5487 |
| Vanilla RNN | 0.6279 | 0.7881 | 0.9514 | 0.3738 |

### Broader MAGE subsets (Macro F1)

| model | variant | mage_main_test | mage_ood_gpt4 | mage_ood_gpt4_paraphrased |
|---|---|---|---|---|
| BiLSTM | augmented_all_three | 0.4152 | 0.4814 | 0.3836 |
| BiLSTM | frozen | 0.4204 | 0.4974 | 0.3915 |
| DistilBERT | frozen | 0.5267 | 0.7366 | 0.6206 |
| Surface LR | augmented_all_three | 0.4786 | 0.6183 | 0.4864 |
| Surface LR | frozen | 0.4896 | 0.6160 | 0.5278 |
| TextCNN | augmented_all_three | 0.4524 | 0.6244 | 0.5165 |
| TextCNN | frozen | 0.4569 | 0.6089 | 0.4971 |
| TF-IDF LR | augmented_all_three | 0.4413 | 0.5628 | 0.4930 |
| TF-IDF LR | frozen | 0.4423 | 0.5627 | 0.4943 |
| TF-IDF MLP | frozen | 0.4370 | 0.5337 | 0.4757 |
| Vanilla RNN | frozen | 0.4643 | 0.6279 | 0.5400 |

### Broader MAGE subsets (AUROC)

| model | variant | mage_main_test | mage_ood_gpt4 | mage_ood_gpt4_paraphrased |
|---|---|---|---|---|
| BiLSTM | augmented_all_three | 0.5406 | 0.7795 | 0.7496 |
| BiLSTM | frozen | 0.5356 | 0.8003 | 0.7824 |
| DistilBERT | frozen | 0.6285 | 0.8828 | 0.8598 |
| Surface LR | augmented_all_three | 0.4659 | 0.6999 | 0.6521 |
| Surface LR | frozen | 0.4676 | 0.6729 | 0.6290 |
| TextCNN | augmented_all_three | 0.5632 | 0.8137 | 0.8119 |
| TextCNN | frozen | 0.5575 | 0.8144 | 0.7966 |
| TF-IDF LR | augmented_all_three | 0.5732 | 0.7874 | 0.8231 |
| TF-IDF LR | frozen | 0.5723 | 0.7865 | 0.8227 |
| TF-IDF MLP | frozen | 0.5773 | 0.7757 | 0.8184 |
| Vanilla RNN | frozen | 0.5279 | 0.7881 | 0.7286 |

### MAGE main test: AI recall by generator family

| generator_family | bilstm | distilbert | surface | text_cnn | tfidf_lr | tfidf_mlp | vanilla_rnn |
|---|---|---|---|---|---|---|---|
| BigScience | 0.0223 | 0.0579 | 0.3038 | 0.0327 | 0.0208 | 0.0212 | 0.0631 |
| EleutherAI | 0.0014 | 0.0069 | 0.0069 | 0.0042 | 0.0090 | 0.0049 | 0.0340 |
| FLAN-T5 | 0.0296 | 0.0556 | 0.4421 | 0.0307 | 0.0204 | 0.0260 | 0.0685 |
| GLM | 0.1197 | 0.4124 | 0.3090 | 0.1926 | 0.1882 | 0.1828 | 0.2427 |
| LLaMA | 0.1173 | 0.3453 | 0.3345 | 0.1916 | 0.1698 | 0.1615 | 0.2461 |
| OPT | 0.0114 | 0.0479 | 0.0171 | 0.0451 | 0.0463 | 0.0357 | 0.0755 |
| OpenAI GPT-3 | 0.1843 | 0.5254 | 0.4182 | 0.2830 | 0.2049 | 0.1948 | 0.2871 |
| OpenAI GPT-3.5 | 0.3772 | 0.6882 | 0.5804 | 0.4996 | 0.4143 | 0.3989 | 0.5406 |

### Expanded paraphrase set: AI recall by source of the paraphrased text

MAGE labels every GPT-3.5 paraphrase as machine-generated, including paraphrases of human texts.

| generator_family | bilstm | distilbert | surface | text_cnn | tfidf_lr | tfidf_mlp | vanilla_rnn |
|---|---|---|---|---|---|---|---|
| GPT-4 paraphrased by GPT-3.5 | 0.2213 | 0.5938 | 0.5475 | 0.3550 | 0.3400 | 0.2925 | 0.4725 |
| Human text paraphrased by GPT-3.5 | 0.0775 | 0.3350 | 0.3650 | 0.2050 | 0.2087 | 0.2075 | 0.2225 |

## Test-time perturbations (Macro F1 change, frozen models)

| Model | lowercase | punctuation_removed | spacing_normalized | typo_swap_5pct | uppercase |
|---|---|---|---|---|---|
| BiLSTM | 0.0000 | -0.0279 | 0.0000 | -0.0049 | 0.0000 |
| DistilBERT | 0.0000 | -0.2719 | 0.0000 | -0.0002 | 0.0000 |
| Surface LR | 0.0004 | -0.2385 | -0.0873 | 0.0001 | -0.1512 |
| TF-IDF LR | 0.0000 | -0.0006 | 0.0000 | -0.0002 | 0.0000 |
| TF-IDF MLP | 0.0000 | -0.0008 | 0.0000 | -0.0009 | 0.0000 |
| TextCNN | 0.0000 | -0.0327 | 0.0000 | -0.0024 | 0.0000 |
| Vanilla RNN | 0.0000 | -0.0505 | 0.0000 | -0.0006 | 0.0000 |

## Augmentation training (baseline → augmented Macro F1)

### Run `all_three`

| model | eval_set | augmented | baseline | change |
|---|---|---|---|---|
| BiLSTM | hc3_test_clean | 0.9863 | 0.9805 | 0.0058 |
| BiLSTM | hc3_test_punctuation_removed | 0.9784 | 0.9526 | 0.0258 |
| BiLSTM | hc3_test_spacing_normalized | 0.9863 | 0.9805 | 0.0058 |
| BiLSTM | hc3_test_typo_swap_5pct | 0.9842 | 0.9755 | 0.0087 |
| BiLSTM | mage_ood_gpt4 | 0.4814 | 0.4974 | -0.0160 |
| Surface LR | hc3_test_clean | 0.9482 | 0.9548 | -0.0065 |
| Surface LR | hc3_test_punctuation_removed | 0.8621 | 0.7162 | 0.1459 |
| Surface LR | hc3_test_spacing_normalized | 0.9044 | 0.8675 | 0.0369 |
| Surface LR | hc3_test_typo_swap_5pct | 0.9458 | 0.9548 | -0.0090 |
| Surface LR | mage_ood_gpt4 | 0.6183 | 0.6160 | 0.0023 |
| TextCNN | hc3_test_clean | 0.9890 | 0.9890 | -0.0000 |
| TextCNN | hc3_test_punctuation_removed | 0.9786 | 0.9563 | 0.0223 |
| TextCNN | hc3_test_spacing_normalized | 0.9890 | 0.9890 | -0.0000 |
| TextCNN | hc3_test_typo_swap_5pct | 0.9874 | 0.9866 | 0.0009 |
| TextCNN | mage_ood_gpt4 | 0.6244 | 0.6089 | 0.0155 |
| TF-IDF LR | hc3_test_clean | 0.9846 | 0.9841 | 0.0005 |
| TF-IDF LR | hc3_test_punctuation_removed | 0.9845 | 0.9836 | 0.0009 |
| TF-IDF LR | hc3_test_spacing_normalized | 0.9846 | 0.9841 | 0.0005 |
| TF-IDF LR | hc3_test_typo_swap_5pct | 0.9846 | 0.9839 | 0.0007 |
| TF-IDF LR | mage_ood_gpt4 | 0.5628 | 0.5627 | 0.0001 |


## Figures

- `results/figures/accuracy_efficiency.png`
- `results/figures/augmentation_effect.png`
- `results/figures/hc3_macro_f1_ci.png`
- `results/figures/hc3_per_domain_heatmap.png`
- `results/figures/hc3_roc_pr_curves.png`
- `results/figures/hc3_vs_mage.png`
- `results/figures/heldout_domain_heatmap.png`
- `results/figures/mage_broader.png`
- `results/figures/mage_main_test_by_domain.png`
- `results/figures/robustness_deltas.png`
