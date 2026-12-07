
### Surface LR — augmentation run `all_three` (2026-12-06 19:16)

- Training: 104,068 texts (augmentations spacing, punctuation, typo); threshold 0.51; info {'C': 100.0, 'class_weight': 'None', 'validation_macro_f1': 0.9258271806877876, 'wall_seconds': 24.31651759147644, 'device': 'cpu'}

| Evaluation set | Baseline Macro F1 | Augmented Macro F1 | Change |
|---|---:|---:|---:|
| hc3_test_clean | 0.9548 | 0.9482 | -0.0065 |
| hc3_test_spacing_normalized | 0.8675 | 0.9044 | +0.0369 |
| hc3_test_punctuation_removed | 0.7162 | 0.8621 | +0.1459 |
| hc3_test_typo_swap_5pct | 0.9548 | 0.9458 | -0.0090 |
| mage_ood_gpt4 | 0.6160 | 0.6183 | +0.0023 |

### TF-IDF LR — augmentation run `all_three` (2026-12-06 19:17)

- Training: 104,068 texts (augmentations spacing, punctuation, typo); threshold 0.56; info {'C': 10.0, 'class_weight': 'balanced', 'validation_macro_f1': 0.9844079358238806, 'tfidf_features': 100000, 'wall_seconds': 50.01385998725891, 'device': 'cpu'}

| Evaluation set | Baseline Macro F1 | Augmented Macro F1 | Change |
|---|---:|---:|---:|
| hc3_test_clean | 0.9841 | 0.9846 | +0.0005 |
| hc3_test_spacing_normalized | 0.9841 | 0.9846 | +0.0005 |
| hc3_test_punctuation_removed | 0.9836 | 0.9845 | +0.0009 |
| hc3_test_typo_swap_5pct | 0.9839 | 0.9846 | +0.0007 |
| mage_ood_gpt4 | 0.5627 | 0.5628 | +0.0001 |

### Surface LR — augmentation run `all_three` (2026-12-06 21:06)

- Training: 104,068 texts (augmentations spacing, punctuation, typo); threshold 0.51; info {'C': 100.0, 'class_weight': 'None', 'validation_macro_f1': 0.9258271806877876, 'wall_seconds': 16.063120126724243, 'device': 'cuda'}

| Evaluation set | Baseline Macro F1 | Augmented Macro F1 | Change |
|---|---:|---:|---:|
| hc3_test_clean | 0.9548 | 0.9482 | -0.0065 |
| hc3_test_spacing_normalized | 0.8675 | 0.9044 | +0.0369 |
| hc3_test_punctuation_removed | 0.7162 | 0.8621 | +0.1459 |
| hc3_test_typo_swap_5pct | 0.9548 | 0.9458 | -0.0090 |
| mage_ood_gpt4 | 0.6160 | 0.6183 | +0.0023 |

### TF-IDF LR — augmentation run `all_three` (2026-12-06 21:07)

- Training: 104,068 texts (augmentations spacing, punctuation, typo); threshold 0.56; info {'C': 10.0, 'class_weight': 'balanced', 'validation_macro_f1': 0.9844079358238806, 'tfidf_features': 100000, 'wall_seconds': 28.880850791931152, 'device': 'cuda'}

| Evaluation set | Baseline Macro F1 | Augmented Macro F1 | Change |
|---|---:|---:|---:|
| hc3_test_clean | 0.9841 | 0.9846 | +0.0005 |
| hc3_test_spacing_normalized | 0.9841 | 0.9846 | +0.0005 |
| hc3_test_punctuation_removed | 0.9836 | 0.9845 | +0.0009 |
| hc3_test_typo_swap_5pct | 0.9839 | 0.9846 | +0.0007 |
| mage_ood_gpt4 | 0.5627 | 0.5628 | +0.0001 |

### TextCNN — augmentation run `all_three` (2026-12-06 21:08)

- Training: 104,068 texts (augmentations spacing, punctuation, typo); threshold 0.86; info {'experiment': 'filters128', 'best_epoch': 9, 'training_seconds': 23.157804240996484, 'vocabulary_size': 30000, 'max_length': 380, 'wall_seconds': 29.98043465614319, 'device': 'cuda'}

| Evaluation set | Baseline Macro F1 | Augmented Macro F1 | Change |
|---|---:|---:|---:|
| hc3_test_clean | 0.9890 | 0.9890 | -0.0000 |
| hc3_test_spacing_normalized | 0.9890 | 0.9890 | -0.0000 |
| hc3_test_punctuation_removed | 0.9563 | 0.9786 | +0.0223 |
| hc3_test_typo_swap_5pct | 0.9866 | 0.9874 | +0.0009 |
| mage_ood_gpt4 | 0.6089 | 0.6244 | +0.0155 |

### BiLSTM — augmentation run `all_three` (2026-12-06 21:10)

- Training: 104,068 texts (augmentations spacing, punctuation, typo); threshold 0.66; info {'experiment': 'hidden64', 'best_epoch': 7, 'training_seconds': 102.59929429600015, 'vocabulary_size': 30000, 'max_length': 380, 'wall_seconds': 110.00436782836914, 'device': 'cuda'}

| Evaluation set | Baseline Macro F1 | Augmented Macro F1 | Change |
|---|---:|---:|---:|
| hc3_test_clean | 0.9805 | 0.9863 | +0.0058 |
| hc3_test_spacing_normalized | 0.9805 | 0.9863 | +0.0058 |
| hc3_test_punctuation_removed | 0.9526 | 0.9784 | +0.0258 |
| hc3_test_typo_swap_5pct | 0.9755 | 0.9842 | +0.0087 |
| mage_ood_gpt4 | 0.4974 | 0.4814 | -0.0160 |
