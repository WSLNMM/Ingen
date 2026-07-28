# Week 4 Final Recap

This week I completed the capstone synthesis for a synthetic physical-AI telemetry fault-detection study. I researched how open literature on telemetry anomaly detection, time-series feature engineering, edge inference, and robot decision-making connects to a practical rover-style benchmark. I built a reproducible package that includes the final research report, executive deck, retrospective, final recap, validation report, and an explicit PCA preprocessing audit.

The strongest quantitative result came from the Week 2 benchmark. LightGBM was the best model on the corrected five-fold stratified cross-validation protocol, with AUROC 0.9475 +/- 0.0051, F1 0.6555 +/- 0.0230, and PR-AUC 0.6506 +/- 0.0158. Thresholds were selected from training-only inner folds, and XGBoost class weighting was calculated from training labels only.

The most important ablation result was that raw-only input removed all engineered features and caused the largest overall drop: AUROC changed by -0.0820 (-8.65%). Among individual feature groups, rolling means and standard deviations were the most important, while FFT energy had the smallest marginal contribution. PCA with ten components was reproducible and leakage-controlled, but it lost predictive information compared with the full feature set.

The MLP comparison clarified the deployment trade-off. LightGBM had better predictive performance, while the MLP was faster and smaller in local proxy measurements. The corrected paired test used n = 5 fold-level pairs and found an MLP-minus-LightGBM AUROC difference of -0.0067 (p = 0.0323). I would not treat the MLP as the stronger research baseline without target-device testing and real telemetry validation.

The largest limitation is that all evidence comes from synthetic data with generator-defined fault relationships. The most important next experiment is to repeat the full pipeline on real or public telemetry using time-forward and unit-grouped validation, then measure calibration, false-alert cost, latency, and memory on target hardware.

The main lesson I would carry forward is that reproducibility is not separate from the research claim. The claim is only defensible because the repository now records the data assumptions, feature definitions, fold-level results, PCA fitting checks, statistical comparison units, and final synthesis in one place.
