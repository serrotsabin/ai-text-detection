
### surface — held out `reddit_eli5` (2026-12-06 16:50)

- Source: 12,065 train / 2,601 validation texts from the other four domains; config {'C': 1.0, 'class_weight': 'balanced'}; threshold 0.50
- Source validation Macro F1 0.8868; source test Macro F1 0.8755
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.9360 vs in-domain 0.9870 (change -0.0510); AUROC 0.9806; human recall 0.980, AI recall 0.873**
- All reddit_eli5 texts (n=62,087): Macro F1 0.9385, AUROC 0.9817
- Checkpoint: `checkpoints/heldout_domain/surface/reddit_eli5/`; results: `results/heldout_domain/surface/reddit_eli5/`; fold time 13 s

### surface — held out `finance` (2026-12-06 16:50)

- Source: 49,626 train / 10,666 validation texts from the other four domains; config {'C': 100.0, 'class_weight': 'balanced'}; threshold 0.66
- Source validation Macro F1 0.9695; source test Macro F1 0.9715
- **Held-out finance test (n=1,257): Macro F1 0.7895 vs in-domain 0.8525 (change -0.0630); AUROC 0.9243; human recall 0.603, AI recall 0.976**
- All finance texts (n=8,393): Macro F1 0.7961, AUROC 0.9305
- Checkpoint: `checkpoints/heldout_domain/surface/finance/`; results: `results/heldout_domain/surface/finance/`; fold time 15 s

### surface — held out `open_qa` (2026-12-06 16:50)

- Source: 52,214 train / 11,222 validation texts from the other four domains; config {'C': 10.0, 'class_weight': 'balanced'}; threshold 0.70
- Source validation Macro F1 0.9665; source test Macro F1 0.9630
- **Held-out open_qa test (n=697): Macro F1 0.7283 vs in-domain 0.8139 (change -0.0855); AUROC 0.9030; human recall 0.908, AI recall 0.702**
- All open_qa texts (n=4,689): Macro F1 0.7121, AUROC 0.8974
- Checkpoint: `checkpoints/heldout_domain/surface/open_qa/`; results: `results/heldout_domain/surface/open_qa/`; fold time 15 s

### surface — held out `medicine` (2026-12-06 16:50)

- Source: 53,717 train / 11,544 validation texts from the other four domains; config {'C': 100.0, 'class_weight': 'None'}; threshold 0.51
- Source validation Macro F1 0.9601; source test Macro F1 0.9584
- **Held-out medicine test (n=382): Macro F1 0.8423 vs in-domain 0.8587 (change -0.0165); AUROC 0.9467; human recall 0.717, AI recall 0.969**
- All medicine texts (n=2,549): Macro F1 0.8434, AUROC 0.9413
- Checkpoint: `checkpoints/heldout_domain/surface/medicine/`; results: `results/heldout_domain/surface/medicine/`; fold time 15 s

### surface — held out `wiki_csai` (2026-12-06 16:51)

- Source: 54,370 train / 11,687 validation texts from the other four domains; config {'C': 100.0, 'class_weight': 'balanced'}; threshold 0.62
- Source validation Macro F1 0.9637; source test Macro F1 0.9611
- **Held-out wiki_csai test (n=242): Macro F1 0.4557 vs in-domain 0.7551 (change -0.2994); AUROC 0.8618; human recall 0.113, AI recall 0.992**
- All wiki_csai texts (n=1,613): Macro F1 0.4633, AUROC 0.8750
- Checkpoint: `checkpoints/heldout_domain/surface/wiki_csai/`; results: `results/heldout_domain/surface/wiki_csai/`; fold time 17 s

### tfidf_lr — held out `reddit_eli5` (2026-12-06 16:51)

- Source: 12,065 train / 2,601 validation texts from the other four domains; config {'C': 10.0, 'class_weight': 'balanced', 'tfidf_features': 100000}; threshold 0.56
- Source validation Macro F1 0.9684; source test Macro F1 0.9705
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.8786 vs in-domain 0.9888 (change -0.1102); AUROC 0.9574; human recall 0.989, AI recall 0.704**
- All reddit_eli5 texts (n=62,087): Macro F1 0.8795, AUROC 0.9547
- Checkpoint: `checkpoints/heldout_domain/tfidf_lr/reddit_eli5/`; results: `results/heldout_domain/tfidf_lr/reddit_eli5/`; fold time 13 s

### tfidf_lr — held out `finance` (2026-12-06 16:51)

- Source: 49,626 train / 10,666 validation texts from the other four domains; config {'C': 10.0, 'class_weight': 'balanced', 'tfidf_features': 100000}; threshold 0.58
- Source validation Macro F1 0.9823; source test Macro F1 0.9834
- **Held-out finance test (n=1,257): Macro F1 0.9713 vs in-domain 0.9896 (change -0.0183); AUROC 0.9929; human recall 0.986, AI recall 0.958**
- All finance texts (n=8,393): Macro F1 0.9706, AUROC 0.9934
- Checkpoint: `checkpoints/heldout_domain/tfidf_lr/finance/`; results: `results/heldout_domain/tfidf_lr/finance/`; fold time 24 s

### tfidf_lr — held out `open_qa` (2026-12-06 16:52)

- Source: 52,214 train / 11,222 validation texts from the other four domains; config {'C': 10.0, 'class_weight': 'balanced', 'tfidf_features': 100000}; threshold 0.52
- Source validation Macro F1 0.9886; source test Macro F1 0.9870
- **Held-out open_qa test (n=697): Macro F1 0.7635 vs in-domain 0.9020 (change -0.1385); AUROC 0.9374; human recall 0.960, AI recall 0.729**
- All open_qa texts (n=4,689): Macro F1 0.7439, AUROC 0.9409
- Checkpoint: `checkpoints/heldout_domain/tfidf_lr/open_qa/`; results: `results/heldout_domain/tfidf_lr/open_qa/`; fold time 27 s

### tfidf_lr — held out `medicine` (2026-12-06 16:52)

- Source: 53,717 train / 11,544 validation texts from the other four domains; config {'C': 10.0, 'class_weight': 'balanced', 'tfidf_features': 100000}; threshold 0.59
- Source validation Macro F1 0.9826; source test Macro F1 0.9835
- **Held-out medicine test (n=382): Macro F1 0.9869 vs in-domain 0.9921 (change -0.0052); AUROC 0.9971; human recall 0.979, AI recall 0.995**
- All medicine texts (n=2,549): Macro F1 0.9941, AUROC 0.9996
- Checkpoint: `checkpoints/heldout_domain/tfidf_lr/medicine/`; results: `results/heldout_domain/tfidf_lr/medicine/`; fold time 26 s

### tfidf_lr — held out `wiki_csai` (2026-12-06 16:53)

- Source: 54,370 train / 11,687 validation texts from the other four domains; config {'C': 10.0, 'class_weight': 'None', 'tfidf_features': 100000}; threshold 0.35
- Source validation Macro F1 0.9843; source test Macro F1 0.9843
- **Held-out wiki_csai test (n=242): Macro F1 0.7960 vs in-domain 0.9251 (change -0.1291); AUROC 0.9567; human recall 0.617, AI recall 0.976**
- All wiki_csai texts (n=1,613): Macro F1 0.7775, AUROC 0.9600
- Checkpoint: `checkpoints/heldout_domain/tfidf_lr/wiki_csai/`; results: `results/heldout_domain/tfidf_lr/wiki_csai/`; fold time 24 s

### tfidf_mlp — held out `wiki_csai` (2026-12-06 16:54)

- Source: 54,370 train / 11,687 validation texts from the other four domains; config {'experiment': 'hidden256', 'best_epoch': 6, 'training_seconds': 69.57511016300003, 'tfidf_features': 20000}; threshold 0.51
- Source validation Macro F1 0.9845; source test Macro F1 0.9846
- **Held-out wiki_csai test (n=242): Macro F1 0.8511 vs in-domain 0.9462 (change -0.0951); AUROC 0.9663; human recall 0.722, AI recall 0.976**
- All wiki_csai texts (n=1,613): Macro F1 0.8349, AUROC 0.9631
- Checkpoint: `checkpoints/heldout_domain/tfidf_mlp/wiki_csai/`; results: `results/heldout_domain/tfidf_mlp/wiki_csai/`; fold time 86 s

### tfidf_mlp — held out `reddit_eli5` (2026-12-06 16:55)

- Source: 12,065 train / 2,601 validation texts from the other four domains; config {'experiment': 'hidden256', 'best_epoch': 10, 'training_seconds': 21.355951071999982, 'tfidf_features': 20000}; threshold 0.64
- Source validation Macro F1 0.9681; source test Macro F1 0.9658
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.8682 vs in-domain 0.9880 (change -0.1198); AUROC 0.9547; human recall 0.995, AI recall 0.667**
- All reddit_eli5 texts (n=62,087): Macro F1 0.8667, AUROC 0.9518
- Checkpoint: `checkpoints/heldout_domain/tfidf_mlp/reddit_eli5/`; results: `results/heldout_domain/tfidf_mlp/reddit_eli5/`; fold time 36 s

### tfidf_mlp — held out `finance` (2026-12-06 16:56)

- Source: 49,626 train / 10,666 validation texts from the other four domains; config {'experiment': 'hidden256', 'best_epoch': 7, 'training_seconds': 69.166836768, 'tfidf_features': 20000}; threshold 0.64
- Source validation Macro F1 0.9835; source test Macro F1 0.9836
- **Held-out finance test (n=1,257): Macro F1 0.9665 vs in-domain 0.9912 (change -0.0247); AUROC 0.9945; human recall 0.993, AI recall 0.943**
- All finance texts (n=8,393): Macro F1 0.9661, AUROC 0.9944
- Checkpoint: `checkpoints/heldout_domain/tfidf_mlp/finance/`; results: `results/heldout_domain/tfidf_mlp/finance/`; fold time 85 s

### tfidf_mlp — held out `open_qa` (2026-12-06 16:58)

- Source: 52,214 train / 11,222 validation texts from the other four domains; config {'experiment': 'hidden256', 'best_epoch': 12, 'training_seconds': 83.83367179200002, 'tfidf_features': 20000}; threshold 0.45
- Source validation Macro F1 0.9893; source test Macro F1 0.9884
- **Held-out open_qa test (n=697): Macro F1 0.7761 vs in-domain 0.8774 (change -0.1013); AUROC 0.9278; human recall 0.931, AI recall 0.760**
- All open_qa texts (n=4,689): Macro F1 0.7601, AUROC 0.9343
- Checkpoint: `checkpoints/heldout_domain/tfidf_mlp/open_qa/`; results: `results/heldout_domain/tfidf_mlp/open_qa/`; fold time 99 s

### tfidf_mlp — held out `medicine` (2026-12-06 17:00)

- Source: 53,717 train / 11,544 validation texts from the other four domains; config {'experiment': 'hidden256', 'best_epoch': 7, 'training_seconds': 75.227218074, 'tfidf_features': 20000}; threshold 0.57
- Source validation Macro F1 0.9834; source test Macro F1 0.9846
- **Held-out medicine test (n=382): Macro F1 0.9869 vs in-domain 0.9921 (change -0.0052); AUROC 0.9975; human recall 0.979, AI recall 0.995**
- All medicine texts (n=2,549): Macro F1 0.9929, AUROC 0.9995
- Checkpoint: `checkpoints/heldout_domain/tfidf_mlp/medicine/`; results: `results/heldout_domain/tfidf_mlp/medicine/`; fold time 90 s

### text_cnn — held out `reddit_eli5` (2026-12-06 17:07)

- Source: 12,065 train / 2,601 validation texts from the other four domains; config {'experiment': 'filters128', 'best_epoch': 12, 'training_seconds': 347.6167422089999, 'vocabulary_size': 22171, 'max_length': 379}; threshold 0.31
- Source validation Macro F1 0.9713; source test Macro F1 0.9632
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.9127 vs in-domain 0.9921 (change -0.0794); AUROC 0.9720; human recall 0.977, AI recall 0.816**
- All reddit_eli5 texts (n=62,087): Macro F1 0.9087, AUROC 0.9704
- Checkpoint: `checkpoints/heldout_domain/text_cnn/reddit_eli5/`; results: `results/heldout_domain/text_cnn/reddit_eli5/`; fold time 413 s

### text_cnn — held out `wiki_csai` (2026-12-06 17:36)

- Source: 54,370 train / 11,687 validation texts from the other four domains; config {'experiment': 'filters128', 'best_epoch': 9, 'training_seconds': 1682.979914988, 'vocabulary_size': 30000, 'max_length': 381}; threshold 0.55
- Source validation Macro F1 0.9890; source test Macro F1 0.9896
- **Held-out wiki_csai test (n=242): Macro F1 0.8551 vs in-domain 0.9333 (change -0.0782); AUROC 0.9676; human recall 0.722, AI recall 0.984**
- All wiki_csai texts (n=1,613): Macro F1 0.8334, AUROC 0.9709
- Checkpoint: `checkpoints/heldout_domain/text_cnn/wiki_csai/`; results: `results/heldout_domain/text_cnn/wiki_csai/`; fold time 1719 s

### text_cnn — held out `medicine` (2026-12-06 18:04)

- Source: 53,717 train / 11,544 validation texts from the other four domains; config {'experiment': 'filters128', 'best_epoch': 11, 'training_seconds': 1648.733181427, 'vocabulary_size': 30000, 'max_length': 387}; threshold 0.52
- Source validation Macro F1 0.9892; source test Macro F1 0.9879
- **Held-out medicine test (n=382): Macro F1 0.9948 vs in-domain 0.9948 (change +0.0000); AUROC 0.9974; human recall 0.995, AI recall 0.995**
- All medicine texts (n=2,549): Macro F1 0.9969, AUROC 0.9996
- Checkpoint: `checkpoints/heldout_domain/text_cnn/medicine/`; results: `results/heldout_domain/text_cnn/medicine/`; fold time 1685 s

### text_cnn — held out `open_qa` (2026-12-06 18:31)

- Source: 52,214 train / 11,222 validation texts from the other four domains; config {'experiment': 'filters128', 'best_epoch': 11, 'training_seconds': 1603.4508674199997, 'vocabulary_size': 30000, 'max_length': 392}; threshold 0.79
- Source validation Macro F1 0.9929; source test Macro F1 0.9906
- **Held-out open_qa test (n=697): Macro F1 0.7886 vs in-domain 0.9474 (change -0.1588); AUROC 0.9552; human recall 0.983, AI recall 0.754**
- All open_qa texts (n=4,689): Macro F1 0.7674, AUROC 0.9441
- Checkpoint: `checkpoints/heldout_domain/text_cnn/open_qa/`; results: `results/heldout_domain/text_cnn/open_qa/`; fold time 1643 s

### text_cnn — held out `finance` (2026-12-06 18:57)

- Source: 49,626 train / 10,666 validation texts from the other four domains; config {'experiment': 'filters128', 'best_epoch': 10, 'training_seconds': 1473.9639362449998, 'vocabulary_size': 30000, 'max_length': 373}; threshold 0.53
- Source validation Macro F1 0.9887; source test Macro F1 0.9855
- **Held-out finance test (n=1,257): Macro F1 0.9457 vs in-domain 0.9896 (change -0.0439); AUROC 0.9838; human recall 0.942, AI recall 0.949**
- All finance texts (n=8,393): Macro F1 0.9479, AUROC 0.9858
- Checkpoint: `checkpoints/heldout_domain/text_cnn/finance/`; results: `results/heldout_domain/text_cnn/finance/`; fold time 1514 s

### DistilBERT — held out `reddit_eli5` (2026-12-06 20:37)

- Source: 12,065 train / 2,601 validation texts; threshold 0.94; config {'config': 'configs/distilbert_server.yaml', 'checkpoint': 'checkpoints/distilbert_heldout_reddit_eli5'}
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.9820 vs in-domain 0.9976 (change -0.0157); AUROC 0.9983; human recall 0.992, AI recall 0.969**
- Fold time 58 s

### DistilBERT — held out `finance` (2026-12-06 20:40)

- Source: 49,626 train / 10,666 validation texts; threshold 0.95; config {'config': 'configs/distilbert_server.yaml', 'checkpoint': 'checkpoints/distilbert_heldout_finance'}
- **Held-out finance test (n=1,257): Macro F1 0.9840 vs in-domain 0.9928 (change -0.0088); AUROC 0.9992; human recall 0.980, AI recall 0.988**
- Fold time 183 s

### DistilBERT — held out `open_qa` (2026-12-06 20:44)

- Source: 52,214 train / 11,222 validation texts; threshold 0.94; config {'config': 'configs/distilbert_server.yaml', 'checkpoint': 'checkpoints/distilbert_heldout_open_qa'}
- **Held-out open_qa test (n=697): Macro F1 0.9353 vs in-domain 0.9844 (change -0.0492); AUROC 0.9867; human recall 0.960, AI recall 0.947**
- Fold time 194 s

### DistilBERT — held out `medicine` (2026-12-06 20:47)

- Source: 53,717 train / 11,544 validation texts; threshold 0.95; config {'config': 'configs/distilbert_server.yaml', 'checkpoint': 'checkpoints/distilbert_heldout_medicine'}
- **Held-out medicine test (n=382): Macro F1 0.9500 vs in-domain 0.9974 (change -0.0473); AUROC 0.9982; human recall 0.904, AI recall 0.995**
- Fold time 199 s

### DistilBERT — held out `wiki_csai` (2026-12-06 20:50)

- Source: 54,370 train / 11,687 validation texts; threshold 0.92; config {'config': 'configs/distilbert_server.yaml', 'checkpoint': 'checkpoints/distilbert_heldout_wiki_csai'}
- **Held-out wiki_csai test (n=242): Macro F1 0.8267 vs in-domain 0.9416 (change -0.1149); AUROC 0.9927; human recall 0.652, AI recall 1.000**
- Fold time 201 s

### Surface LR — held out `reddit_eli5` (2026-12-06 20:55)

- Source: 12,065 train / 2,601 validation texts; threshold 0.50; config {'C': 1.0, 'class_weight': 'balanced', 'validation_macro_f1': 0.886818002149055, 'wall_seconds': 2.3846731185913086, 'device': 'cuda'}
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.9360 vs in-domain 0.9870 (change -0.0510); AUROC 0.9806; human recall 0.980, AI recall 0.873**
- Fold time 9 s

### Surface LR — held out `finance` (2026-12-06 20:55)

- Source: 49,626 train / 10,666 validation texts; threshold 0.66; config {'C': 100.0, 'class_weight': 'balanced', 'validation_macro_f1': 0.969508576325772, 'wall_seconds': 7.052289962768555, 'device': 'cuda'}
- **Held-out finance test (n=1,257): Macro F1 0.7895 vs in-domain 0.8525 (change -0.0630); AUROC 0.9243; human recall 0.603, AI recall 0.976**
- Fold time 10 s

### Surface LR — held out `open_qa` (2026-12-06 20:55)

- Source: 52,214 train / 11,222 validation texts; threshold 0.70; config {'C': 10.0, 'class_weight': 'balanced', 'validation_macro_f1': 0.966523628163631, 'wall_seconds': 7.688850164413452, 'device': 'cuda'}
- **Held-out open_qa test (n=697): Macro F1 0.7283 vs in-domain 0.8139 (change -0.0855); AUROC 0.9030; human recall 0.908, AI recall 0.702**
- Fold time 10 s

### Surface LR — held out `medicine` (2026-12-06 20:56)

- Source: 53,717 train / 11,544 validation texts; threshold 0.51; config {'C': 100.0, 'class_weight': 'None', 'validation_macro_f1': 0.9600710924388245, 'wall_seconds': 7.863320589065552, 'device': 'cuda'}
- **Held-out medicine test (n=382): Macro F1 0.8423 vs in-domain 0.8587 (change -0.0165); AUROC 0.9467; human recall 0.717, AI recall 0.969**
- Fold time 10 s

### Surface LR — held out `wiki_csai` (2026-12-06 20:56)

- Source: 54,370 train / 11,687 validation texts; threshold 0.62; config {'C': 100.0, 'class_weight': 'balanced', 'validation_macro_f1': 0.9636762044022389, 'wall_seconds': 8.341866493225098, 'device': 'cuda'}
- **Held-out wiki_csai test (n=242): Macro F1 0.4557 vs in-domain 0.7551 (change -0.2994); AUROC 0.8618; human recall 0.113, AI recall 0.992**
- Fold time 11 s

### TF-IDF LR — held out `reddit_eli5` (2026-12-06 20:56)

- Source: 12,065 train / 2,601 validation texts; threshold 0.56; config {'C': 10.0, 'class_weight': 'balanced', 'validation_macro_f1': 0.9683575487501779, 'tfidf_features': 100000, 'wall_seconds': 3.2750909328460693, 'device': 'cuda'}
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.8786 vs in-domain 0.9888 (change -0.1102); AUROC 0.9574; human recall 0.989, AI recall 0.704**
- Fold time 8 s

### TF-IDF LR — held out `finance` (2026-12-06 20:56)

- Source: 49,626 train / 10,666 validation texts; threshold 0.58; config {'C': 10.0, 'class_weight': 'balanced', 'validation_macro_f1': 0.9823168770537192, 'tfidf_features': 100000, 'wall_seconds': 14.199212551116943, 'device': 'cuda'}
- **Held-out finance test (n=1,257): Macro F1 0.9713 vs in-domain 0.9896 (change -0.0183); AUROC 0.9929; human recall 0.986, AI recall 0.958**
- Fold time 17 s

### TF-IDF LR — held out `open_qa` (2026-12-06 20:56)

- Source: 52,214 train / 11,222 validation texts; threshold 0.52; config {'C': 10.0, 'class_weight': 'balanced', 'validation_macro_f1': 0.9886427464676837, 'tfidf_features': 100000, 'wall_seconds': 15.807161331176758, 'device': 'cuda'}
- **Held-out open_qa test (n=697): Macro F1 0.7635 vs in-domain 0.9020 (change -0.1385); AUROC 0.9373; human recall 0.960, AI recall 0.729**
- Fold time 18 s

### TF-IDF LR — held out `medicine` (2026-12-06 20:57)

- Source: 53,717 train / 11,544 validation texts; threshold 0.59; config {'C': 10.0, 'class_weight': 'balanced', 'validation_macro_f1': 0.9826462547612094, 'tfidf_features': 100000, 'wall_seconds': 14.740398645401001, 'device': 'cuda'}
- **Held-out medicine test (n=382): Macro F1 0.9869 vs in-domain 0.9921 (change -0.0052); AUROC 0.9971; human recall 0.979, AI recall 0.995**
- Fold time 17 s

### TF-IDF LR — held out `wiki_csai` (2026-12-06 20:57)

- Source: 54,370 train / 11,687 validation texts; threshold 0.35; config {'C': 10.0, 'class_weight': 'None', 'validation_macro_f1': 0.9842960914039554, 'tfidf_features': 100000, 'wall_seconds': 14.830034971237183, 'device': 'cuda'}
- **Held-out wiki_csai test (n=242): Macro F1 0.7960 vs in-domain 0.9251 (change -0.1291); AUROC 0.9567; human recall 0.617, AI recall 0.976**
- Fold time 17 s

### TF-IDF MLP — held out `reddit_eli5` (2026-12-06 20:57)

- Source: 12,065 train / 2,601 validation texts; threshold 0.55; config {'experiment': 'hidden256', 'best_epoch': 9, 'training_seconds': 2.1977903650258668, 'tfidf_features': 20000, 'wall_seconds': 4.723160028457642, 'device': 'cuda'}
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.8793 vs in-domain 0.9880 (change -0.1087); AUROC 0.9537; human recall 0.990, AI recall 0.704**
- Fold time 10 s

### TF-IDF MLP — held out `finance` (2026-12-06 20:57)

- Source: 49,626 train / 10,666 validation texts; threshold 0.65; config {'experiment': 'hidden256', 'best_epoch': 7, 'training_seconds': 5.544259656977374, 'tfidf_features': 20000, 'wall_seconds': 12.073915004730225, 'device': 'cuda'}
- **Held-out finance test (n=1,257): Macro F1 0.9665 vs in-domain 0.9912 (change -0.0247); AUROC 0.9944; human recall 0.992, AI recall 0.945**
- Fold time 14 s

### TF-IDF MLP — held out `open_qa` (2026-12-06 20:58)

- Source: 52,214 train / 11,222 validation texts; threshold 0.57; config {'experiment': 'hidden256', 'best_epoch': 8, 'training_seconds': 6.490077278984245, 'tfidf_features': 20000, 'wall_seconds': 13.647823333740234, 'device': 'cuda'}
- **Held-out open_qa test (n=697): Macro F1 0.7762 vs in-domain 0.8774 (change -0.1012); AUROC 0.9317; human recall 0.948, AI recall 0.752**
- Fold time 16 s

### TF-IDF MLP — held out `medicine` (2026-12-06 20:58)

- Source: 53,717 train / 11,544 validation texts; threshold 0.62; config {'experiment': 'hidden256', 'best_epoch': 7, 'training_seconds': 5.87788368400652, 'tfidf_features': 20000, 'wall_seconds': 13.061973571777344, 'device': 'cuda'}
- **Held-out medicine test (n=382): Macro F1 0.9869 vs in-domain 0.9921 (change -0.0052); AUROC 0.9977; human recall 0.979, AI recall 0.995**
- Fold time 15 s

### TF-IDF MLP — held out `wiki_csai` (2026-12-06 20:58)

- Source: 54,370 train / 11,687 validation texts; threshold 0.60; config {'experiment': 'hidden256', 'best_epoch': 6, 'training_seconds': 4.81997394899372, 'tfidf_features': 20000, 'wall_seconds': 12.158209085464478, 'device': 'cuda'}
- **Held-out wiki_csai test (n=242): Macro F1 0.8735 vs in-domain 0.9462 (change -0.0727); AUROC 0.9667; human recall 0.774, AI recall 0.969**
- Fold time 14 s

### TextCNN — held out `reddit_eli5` (2026-12-06 20:58)

- Source: 12,065 train / 2,601 validation texts; threshold 0.33; config {'experiment': 'filters128', 'best_epoch': 12, 'training_seconds': 3.3798028220189735, 'vocabulary_size': 22171, 'max_length': 379, 'wall_seconds': 4.250508785247803, 'device': 'cuda'}
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.8984 vs in-domain 0.9921 (change -0.0936); AUROC 0.9691; human recall 0.988, AI recall 0.756**
- Fold time 7 s

### TextCNN — held out `finance` (2026-12-06 20:58)

- Source: 49,626 train / 10,666 validation texts; threshold 0.52; config {'experiment': 'filters128', 'best_epoch': 10, 'training_seconds': 11.159538561012596, 'vocabulary_size': 30000, 'max_length': 373, 'wall_seconds': 14.12890911102295, 'device': 'cuda'}
- **Held-out finance test (n=1,257): Macro F1 0.9457 vs in-domain 0.9896 (change -0.0439); AUROC 0.9837; human recall 0.942, AI recall 0.949**
- Fold time 15 s

### TextCNN — held out `open_qa` (2026-12-06 20:59)

- Source: 52,214 train / 11,222 validation texts; threshold 0.52; config {'experiment': 'filters128', 'best_epoch': 12, 'training_seconds': 12.300672250043135, 'vocabulary_size': 30000, 'max_length': 392, 'wall_seconds': 15.610358476638794, 'device': 'cuda'}
- **Held-out open_qa test (n=697): Macro F1 0.7826 vs in-domain 0.9474 (change -0.1648); AUROC 0.9489; human recall 0.977, AI recall 0.748**
- Fold time 17 s

### TextCNN — held out `medicine` (2026-12-06 20:59)

- Source: 53,717 train / 11,544 validation texts; threshold 0.49; config {'experiment': 'filters128', 'best_epoch': 11, 'training_seconds': 12.493409278977197, 'vocabulary_size': 30000, 'max_length': 387, 'wall_seconds': 15.81830096244812, 'device': 'cuda'}
- **Held-out medicine test (n=382): Macro F1 0.9974 vs in-domain 0.9948 (change +0.0026); AUROC 0.9977; human recall 1.000, AI recall 0.995**
- Fold time 17 s

### TextCNN — held out `wiki_csai` (2026-12-06 20:59)

- Source: 54,370 train / 11,687 validation texts; threshold 0.59; config {'experiment': 'filters128', 'best_epoch': 9, 'training_seconds': 12.697959577024449, 'vocabulary_size': 30000, 'max_length': 381, 'wall_seconds': 16.039693355560303, 'device': 'cuda'}
- **Held-out wiki_csai test (n=242): Macro F1 0.8547 vs in-domain 0.9333 (change -0.0786); AUROC 0.9685; human recall 0.713, AI recall 0.992**
- Fold time 17 s

### Vanilla RNN — held out `reddit_eli5` (2026-12-06 21:00)

- Source: 12,065 train / 2,601 validation texts; threshold 0.16; config {'experiment': 'hidden128', 'best_epoch': 6, 'training_seconds': 7.288685972976964, 'vocabulary_size': 22171, 'max_length': 379, 'wall_seconds': 8.721101999282837, 'device': 'cuda'}
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.7419 vs in-domain 0.9491 (change -0.2072); AUROC 0.8282; human recall 0.813, AI recall 0.711**
- Fold time 12 s

### Vanilla RNN — held out `finance` (2026-12-06 21:00)

- Source: 49,626 train / 10,666 validation texts; threshold 0.79; config {'experiment': 'hidden128', 'best_epoch': 10, 'training_seconds': 29.097751808003522, 'vocabulary_size': 30000, 'max_length': 373, 'wall_seconds': 32.158754110336304, 'device': 'cuda'}
- **Held-out finance test (n=1,257): Macro F1 0.9172 vs in-domain 0.9303 (change -0.0131); AUROC 0.9606; human recall 0.942, AI recall 0.895**
- Fold time 34 s

### Vanilla RNN — held out `open_qa` (2026-12-06 21:01)

- Source: 52,214 train / 11,222 validation texts; threshold 0.88; config {'experiment': 'hidden128', 'best_epoch': 10, 'training_seconds': 30.38118301401846, 'vocabulary_size': 30000, 'max_length': 392, 'wall_seconds': 33.85257863998413, 'device': 'cuda'}
- **Held-out open_qa test (n=697): Macro F1 0.5644 vs in-domain 0.7961 (change -0.2317); AUROC 0.7070; human recall 0.879, AI recall 0.471**
- Fold time 35 s

### Vanilla RNN — held out `medicine` (2026-12-06 21:01)

- Source: 53,717 train / 11,544 validation texts; threshold 0.60; config {'experiment': 'hidden128', 'best_epoch': 10, 'training_seconds': 32.47100517898798, 'vocabulary_size': 30000, 'max_length': 387, 'wall_seconds': 36.00479578971863, 'device': 'cuda'}
- **Held-out medicine test (n=382): Macro F1 0.9869 vs in-domain 0.9817 (change +0.0052); AUROC 0.9967; human recall 0.984, AI recall 0.990**
- Fold time 37 s

### Vanilla RNN — held out `wiki_csai` (2026-12-06 21:02)

- Source: 54,370 train / 11,687 validation texts; threshold 0.44; config {'experiment': 'hidden128', 'best_epoch': 10, 'training_seconds': 31.89003645599587, 'vocabulary_size': 30000, 'max_length': 381, 'wall_seconds': 35.389798402786255, 'device': 'cuda'}
- **Held-out wiki_csai test (n=242): Macro F1 0.7946 vs in-domain 0.7856 (change +0.0089); AUROC 0.8670; human recall 0.713, AI recall 0.874**
- Fold time 37 s

### BiLSTM — held out `reddit_eli5` (2026-12-06 21:02)

- Source: 12,065 train / 2,601 validation texts; threshold 0.14; config {'experiment': 'hidden64', 'best_epoch': 9, 'training_seconds': 12.189485080016311, 'vocabulary_size': 22171, 'max_length': 379, 'wall_seconds': 13.139717102050781, 'device': 'cuda'}
- **Held-out reddit_eli5 test (n=9,325): Macro F1 0.8411 vs in-domain 0.9849 (change -0.1438); AUROC 0.9164; human recall 0.942, AI recall 0.713**
- Fold time 17 s

### BiLSTM — held out `finance` (2026-12-06 21:03)

- Source: 49,626 train / 10,666 validation texts; threshold 0.08; config {'experiment': 'hidden64', 'best_epoch': 10, 'training_seconds': 47.838861865049694, 'vocabulary_size': 30000, 'max_length': 373, 'wall_seconds': 51.09603404998779, 'device': 'cuda'}
- **Held-out finance test (n=1,257): Macro F1 0.9307 vs in-domain 0.9793 (change -0.0485); AUROC 0.9800; human recall 0.959, AI recall 0.906**
- Fold time 53 s

### BiLSTM — held out `open_qa` (2026-12-06 21:04)

- Source: 52,214 train / 11,222 validation texts; threshold 0.19; config {'experiment': 'hidden64', 'best_epoch': 9, 'training_seconds': 50.91187422297662, 'vocabulary_size': 30000, 'max_length': 392, 'wall_seconds': 54.54236078262329, 'device': 'cuda'}
- **Held-out open_qa test (n=697): Macro F1 0.6509 vs in-domain 0.9099 (change -0.2590); AUROC 0.8727; human recall 0.983, AI recall 0.555**
- Fold time 56 s

### BiLSTM — held out `medicine` (2026-12-06 21:05)

- Source: 53,717 train / 11,544 validation texts; threshold 0.50; config {'experiment': 'hidden64', 'best_epoch': 10, 'training_seconds': 52.36600666498998, 'vocabulary_size': 30000, 'max_length': 387, 'wall_seconds': 56.01145553588867, 'device': 'cuda'}
- **Held-out medicine test (n=382): Macro F1 0.9948 vs in-domain 0.9921 (change +0.0026); AUROC 0.9979; human recall 1.000, AI recall 0.990**
- Fold time 58 s

### BiLSTM — held out `wiki_csai` (2026-12-06 21:06)

- Source: 54,370 train / 11,687 validation texts; threshold 0.39; config {'experiment': 'hidden64', 'best_epoch': 10, 'training_seconds': 52.19664214400109, 'vocabulary_size': 30000, 'max_length': 381, 'wall_seconds': 55.89776015281677, 'device': 'cuda'}
- **Held-out wiki_csai test (n=242): Macro F1 0.8750 vs in-domain 0.9249 (change -0.0499); AUROC 0.9567; human recall 0.826, AI recall 0.921**
- Fold time 57 s
