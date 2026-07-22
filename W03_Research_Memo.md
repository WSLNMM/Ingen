# Week 3 Research Memo: Synthetic Ablation and Neural Baseline

## 1. Executive finding

The Week 3 experiments keep the Week 2 synthetic telemetry setup and use LightGBM as the classical baseline because it was the strongest Week 2 model. The main finding is that `Raw sensor channels only` caused the largest AUROC drop relative to the full LightGBM feature set. The full model reached AUROC 0.9475 +/- 0.0051, F1 0.6555 +/- 0.0230, and PR-AUC 0.6506 +/- 0.0158. The largest ablation reached AUROC 0.8655, an absolute change of -0.0820 and a relative change of -8.65%.

All numerical evidence here is synthetic-data evidence. It should not be read as real InGen robot performance or internal product validation.

## 2. Experimental protocol

I reused the corrected Week 2 feature pipeline and materialized one fixed `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split list. Every ablation and every LightGBM sensitivity run used exactly those same outer folds, so the fold comparisons are paired. The outer test fold was used only for final F1, AUROC, and PR-AUC scoring. LightGBM thresholds were selected from inner 3-fold out-of-fold scores computed only inside the outer training data. For PCA, `StandardScaler` and `PCA(n_components=10)` were fitted inside each training fold only.

The audit checks confirmed that `fault`, `fault_type`, `timestamp`, and `unit_id` were not model inputs; duplicate feature names were absent; rolling and FFT windows use current-or-past observations; fleet-relative z-scores exclude the current rover from its own same-timestamp peer reference; `_25min` feature names are used consistently; and fixed seeds are documented. The Week 2 XGBoost helper was corrected so `scale_pos_weight` is computed from each relevant training split rather than the complete label vector.

## 3. Ablation findings

The ablation results answer which feature groups are responsible for the LightGBM signal. The raw-only configuration is a broad engineered-feature removal rather than an individual feature-group ablation. It caused the largest overall drop: AUROC changed by -0.0820 (-8.65%). Among individual feature groups, rolling statistics were the most important group: `Full without rolling mean/std` changed AUROC by -0.0266 (-2.81%). This supports the Week 2 rationale that recent temporal behavior should carry information beyond raw sensor levels.

The smallest marginal contribution came from `Full without FFT energy` by AUROC distance from the full model. Its AUROC change was -0.0064 (-0.67%). This is not proof that the feature group is useless; it only suggests that, in this synthetic generator and five-fold design, LightGBM could recover similar ranking performance without that group.

The paired AUROC tests are intentionally cautious. A p-value above 0.05 is reported as insufficient evidence to reject equal mean AUROC, not proof of equality. The statistical test table in `week03_ablation_neural/results/ablation_statistical_tests.csv` provides each matched comparison.

## 4. Hyperparameter sensitivity

The 3 by 3 LightGBM grid varied only `n_estimators` in {50, 100, 200} and `max_depth` in {3, 5, 7}. The best mean AUROC in this grid was 0.9561 at `n_estimators=200`, `max_depth=7`. The exact stable configurations, defined as within about 1% of the best mean AUROC, were: n_estimators=200, max_depth=3; n_estimators=100, max_depth=5; n_estimators=200, max_depth=5; n_estimators=100, max_depth=7; n_estimators=200, max_depth=7.

That pattern suggests a parameter range rather than a single fragile optimum. No 50-estimator configuration was inside the stable region. The simplest tested stable configuration was `n_estimators=100`, `max_depth=5`, so I would use that as the conservative starting point before increasing model size. No final test fold was used to select these parameters.

## 5. Neural versus classical comparison

The lightweight MLP used 4417 trainable parameters, two hidden layers with BatchNorm/ReLU/Dropout, `BCEWithLogitsLoss`, Adam, class weighting from training labels only, and early stopping on an inner validation split. The MLP achieved fold-mean AUROC 0.9408 +/- 0.0069, F1 0.6277 +/- 0.0217, and PR-AUC 0.6122 +/- 0.0212. Seed-level mean AUROC varied with standard deviation 0.0016 across the five MLP seeds. LightGBM on the identical held-out folds achieved AUROC 0.9475 +/- 0.0051, F1 0.6555 +/- 0.0230, and PR-AUC 0.6506 +/- 0.0158.

The paired AUROC difference, MLP fold mean minus LightGBM fold score, was -0.0067 (-0.70%). The paired test used n = 5 fold-level pairs and returned t = -3.219, p = 0.0323. My interpretation is: MLP is significantly worse than LightGBM on fold-level mean AUROC. Local CPU batch-size-one latency is only a proxy measured on this machine: median latency was 0.0661 ms for the MLP and 0.3288 ms for LightGBM; p95 latency was 0.0713 ms and 0.3735 ms. Serialized model size averaged 23.7 KB for the MLP checkpoints and 242.7 KB for LightGBM.

## 6. Product implications

For Fari, the cautious recommendation is to treat anomaly scoring as an alert-prioritization layer rather than an autonomous decision layer, because false positives around human routines can create caregiver burden. For Senpai, the result argues for interpretable engineered features as a baseline before moving to larger sequence models, but this experiment does not test social perception. For Sentinel Prime AI, the product hypothesis is that a compact LightGBM-style model may be easier to deploy at the edge than an MLP if accuracy is similar, but target hardware latency and memory must be measured. For Aido Rover, the strongest evidence is directly relevant only to synthetic rover telemetry: temporal/fleet feature engineering improves fault ranking in the simulator. For Aido Humanoid, the cautious recommendation is to separate low-level telemetry fault detection from policy-learning questions; this experiment does not validate humanoid control.

Connectivity matters most for Aido Rover and Sentinel-style edge use. If cloud access is intermittent or latency constrained, local inference and small feature-state buffers are more realistic than cloud-only scoring. The MLP adds PyTorch runtime complexity and checkpoint management; unless it produces a statistically meaningful gain, the simpler LightGBM path is easier to justify.

## 7. Limitations and next experiment

The largest limitation remains synthetic data. The generator encodes plausible drift, noise, contiguous faults, and peer-relative effects, but it cannot prove real robot performance. The second limitation is the random stratified split, which can still be optimistic for time-correlated telemetry. The next experiment should repeat the ablation on real or public robot/IoT telemetry with time-forward and unit-grouped splits, then measure model latency and memory on edge-like hardware.
