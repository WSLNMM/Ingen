# Week 1 Literature Survey

This survey positions Week 2's synthetic Aido Rover telemetry benchmark within open literature on anomaly detection, time-series features, edge ML, and physical AI. It uses the verified paper menu from the prompt, with any additional references marked `[VERIFY]`. It does not assume access to InGen internal telemetry, architectures, customers, or deployment metrics.

## Theme 1: Robot Sensor Data Classification and Anomaly Detection

### Hundman et al. 2018

**Citation:** K. Hundman, V. Constantinou, C. Laporte, I. Colwell, and T. Soderstrom, "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding," KDD 2018. arXiv:1802.04431.

**Core contribution:** Hundman et al. model NASA SMAP and MSL spacecraft telemetry with LSTM forecasting and identify anomalies using nonparametric dynamic thresholding. The paper is valuable for this project because it treats operational telemetry as sequential, noisy, multivariate data rather than independent tabular rows, and it addresses the practical problem that rare anomalies often lack dense labels. The dynamic-threshold idea is especially useful because a fixed global cutoff can fail when a channel's normal operating range shifts across time or operating mode.

**Method family:** Recurrent neural network forecasting plus dynamic thresholding.

**Key limitation:** The method can require careful threshold calibration, and performance depends on whether training telemetry captures the relevant normal operating regimes.

**InGen platform connection:** Aido Rover is the strongest connection because Week 2 will create synthetic multivariate rover telemetry with rare fault labels, fleet heterogeneity, and intermittent connectivity that makes robust local fault scoring important.

### Xu et al. 2022

**Citation:** J. Xu, H. Wu, J. Wang, and M. Long, "Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy," ICLR 2022. arXiv:2110.02642.

**Core contribution:** Xu et al. introduce association discrepancy to detect anomalies in time series by comparing learned temporal associations against a prior association structure. Instead of relying only on reconstruction error or next-step prediction error, the method asks whether a point attends to its temporal context in an unusual way. This is relevant to robotics because faults may appear as dependency changes across time, not just as large raw-value spikes.

**Method family:** Transformer-based unsupervised time-series anomaly detection.

**Key limitation:** Transformer models can be expensive in memory and latency, so direct deployment may be difficult on edge robots without compression, distillation, or careful window sizing.

**InGen platform connection:** Aido Rover and Sentinel Prime AI both face rare-event detection problems, but Rover's intermittent connectivity and Sentinel's 20 ms local inference budget make the compute trade-off central.

### Liu et al. 2008

**Citation:** F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," ICDM 2008. DOI: 10.1109/ICDM.2008.17.

**Core contribution:** Isolation Forest detects anomalies by randomly partitioning feature space and measuring how quickly a point becomes isolated. It is useful as a practical baseline because it avoids strong distributional assumptions, is relatively efficient, and works naturally on engineered tabular features. For an applied benchmark, it provides a semi-supervised contrast to binary classifiers trained with labelled faults.

**Method family:** Tree-based unsupervised anomaly detection.

**Key limitation:** Isolation Forest does not model temporal order directly; time-series structure must first be encoded through rolling, spectral, lagged, or cross-channel features.

**InGen platform connection:** Aido Rover telemetry can be transformed into rolling statistics, inter-unit z-scores, and cross-sensor features, making Isolation Forest a plausible baseline when labelled fault examples are scarce.

### Ruff et al. 2018

**Citation:** L. Ruff et al., "Deep One-Class Classification," ICML 2018. PMLR v80.

**Core contribution:** Ruff et al. introduce Deep SVDD, which learns a neural representation that maps normal samples near the center of a hypersphere while pushing anomalies away from the learned normal region. The method is important because it extends one-class anomaly detection into learned feature spaces, potentially improving over shallow one-class methods when raw inputs are high-dimensional or nonlinear.

**Method family:** Deep one-class classification.

**Key limitation:** The approach depends on representative normal training data and can be harder to interpret or deploy than simpler tree or linear baselines.

**InGen platform connection:** Sentinel Prime AI and Fari both have plausible settings where normal behavior is easier to observe than labelled negative or fault examples, but edge latency and interpretability remain constraints.

**Theme synthesis:** These papers show a practical continuum from efficient feature-based anomaly detection to deep sequential and representation-learning approaches. The central trade-off is temporal expressiveness versus deployment cost: LSTMs and Transformers can capture sequential dependencies, while Isolation Forest and one-class methods become easier to deploy when good telemetry features exist. For InGen platforms, the theme maps most directly to Aido Rover, Sentinel Prime AI, and Fari, where rare events, incomplete labels, and false-alarm costs dominate the research problem.

## Theme 2: Feature Engineering for Time-Series and Multi-Sensor Data

### Christ et al. 2018

**Citation:** M. Christ, N. Braun, J. Neuffer, and A. W. Kempa-Liehr, "Time Series FeatuRe Extraction on basis of Scalable Hypothesis tests (tsfresh – A Python package)," Neurocomputing, vol. 307, pp. 72–77, 2018. DOI: 10.1016/j.neucom.2018.03.067. The underlying FRESH algorithm is described separately in M. Christ, A. W. Kempa-Liehr, and M. Feindt, arXiv:1610.07717.

**Core contribution:** The tsfresh paper formalizes automated extraction and statistical selection of time-series features, including summary statistics, autocorrelation, frequency-domain features, and shape descriptors. Its value for Week 2 is that it legitimizes a feature-first approach: raw sensor channels can be converted into interpretable factors that classical and boosted models can use effectively.

**Method family:** Automated time-series feature extraction and statistical feature selection.

**Key limitation:** Automated feature libraries can produce redundant or spurious predictors, so feature selection and physical interpretation are needed to avoid fragile results.

**InGen platform connection:** Aido Rover is the main connection because the Week 2 dataset will use rolling, spectral, cross-channel, and inter-unit features to make synthetic fleet telemetry usable for classical models and SHAP interpretation.

### Ordóñez and Roggen 2016

**Citation:** F. J. Ordóñez and D. Roggen, "Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition," Sensors, 2016.

**Core contribution:** Ordóñez and Roggen combine convolutional layers for local feature extraction with LSTM layers for temporal sequence modeling across multimodal wearable sensor streams. The paper is useful because it shows how multimodal temporal signals can be jointly modeled when categories depend on both short-term local patterns and longer temporal context.

**Method family:** DeepConvLSTM multimodal time-series classification.

**Key limitation:** The model assumes enough labelled sequence data to train a deep classifier and may be heavier than needed for small, edge-constrained recognition tasks.

**InGen platform connection:** Senpai maps to multi-class gesture or object classification, while Aido Rover and Fari share the broader need to convert multimodal temporal data into robust predictions under noisy physical conditions.

**Theme synthesis:** The feature-engineering literature suggests that Week 2 should not skip directly to deep models. Engineered factors such as rolling mean, rolling standard deviation, spectral energy, and inter-unit z-scores can encode physical hypotheses in a way that is interpretable and suitable for smaller datasets. Deep multimodal models remain important for richer interaction settings such as Senpai, but the Week 2 benchmark should first test whether transparent engineered features plus classical or boosted models provide a strong edge-aware baseline.

## Theme 3: Edge ML and Model Efficiency for Robotics

### Lin et al. 2020

**Citation:** J. Lin, W.-M. Chen, Y. Lin, J. Cohn, C. Gan, and S. Han, "MCUNet: Tiny Deep Learning on IoT Devices," NeurIPS 2020. arXiv:2007.10319.

**Core contribution:** MCUNet combines TinyNAS architecture search with TinyEngine inference optimization to run neural networks on highly constrained microcontrollers. The key contribution for this project is methodological: model selection should treat memory, latency, and deployment hardware as first-class constraints, not as after-the-fact engineering details.

**Method family:** Neural architecture search and inference-system co-design for tiny edge devices.

**Key limitation:** The paper focuses on constrained neural inference and does not by itself solve multimodal robotics perception, telemetry anomaly detection, or policy validation.

**InGen platform connection:** Sentinel Prime AI's 20 ms local inference budget and Aido Rover's intermittent connectivity both make edge-native inference a required benchmark dimension, even though public materials do not specify InGen's internal hardware stack.

**Theme synthesis:** Edge-ML work reframes the Week 2 evaluation: the best AUROC model is not automatically the best deployment model. A useful result must report predictive metrics alongside latency, complexity, and interpretability assumptions. This theme supports the Week 2 hypothesis that engineered features with Logistic Regression, Random Forest, XGBoost, LightGBM, and One-Class SVM deserve careful testing before heavier neural models are recommended.

## Theme 4: Physical AI, Robot Learning, Inverse RL, and Multi-Robot Coordination

### Open X-Embodiment Collaboration 2024

**Citation:** Open X-Embodiment Collaboration, "Open X-Embodiment: Robotic Learning Datasets and RT-X Models," ICRA 2024. arXiv:2310.08864.

**Core contribution:** Open X-Embodiment aggregates robot datasets across many embodiments and trains RT-X models to study transfer across robots with different morphologies, sensors, and tasks. It is central to cross-embodiment research because it asks what can be shared across bodies and what must remain body-specific.

**Method family:** Cross-embodiment robot learning and large-scale multi-robot datasets.

**Key limitation:** Transfer remains uneven and depends heavily on dataset coverage, task similarity, action representation, and the quality of embodiment-specific data.

**InGen platform connection:** PIC 2.0 / Origami AI is the main connection because public materials describe a shared intelligence layer across multiple product bodies; Aido Rover fleet features provide a small Week 2 analogue of cross-unit representation sharing.

### Ho and Ermon 2016

**Citation:** J. Ho and S. Ermon, "Generative Adversarial Imitation Learning," NeurIPS 2016. arXiv:1606.03476.

**Core contribution:** GAIL formulates imitation learning as an adversarial game in which a policy learns to match expert behavior without explicitly recovering a hand-designed reward. This matters for physical AI because many robot tasks are easier to demonstrate than to specify as a dense reward function. In the context of HTD-IRL's stated "hierarchical task / inverse RL" function, GAIL provides an open-literature anchor for learning behavior from demonstrations.

**Method family:** Inverse reinforcement learning and adversarial imitation learning.

**Key limitation:** GAIL can be sample-inefficient, sensitive to demonstration quality, and challenging to deploy safely without strong evaluation and constraint handling.

**InGen platform connection:** Aido Humanoid is the clearest platform connection for demonstrated manipulation or interaction skills, while Aido Rover patrol behaviors could later use imitation-style objectives if demonstration data were publicly available.

### Lowe et al. 2017

**Citation:** R. Lowe et al., "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments," NeurIPS 2017. arXiv:1706.02275.

**Core contribution:** MADDPG introduces a multi-agent actor-critic approach that can train agents in cooperative, competitive, or mixed environments using centralized training with decentralized execution. The paper is relevant because multi-robot systems often need individual units to act locally while benefiting from fleet-level learning or coordination during training.

**Method family:** Multi-agent reinforcement learning.

**Key limitation:** Simulated multi-agent benchmarks can differ substantially from real robot fleets with communication limits, hardware variation, and safety constraints.

**InGen platform connection:** CRL-MRS's stated continual/multi-robot function maps naturally to Aido Rover fleet telemetry and future multi-robot coordination, especially where individual robots have intermittent connectivity and cannot depend on real-time central control.

**Theme synthesis:** Physical-AI papers point toward shared representations, demonstration-driven skill learning, and multi-robot coordination, but they also reveal the cost of generality: more data, more compute, and harder validation. For InGen's public portfolio, these papers are most relevant to PIC 2.0 and Aido Humanoid, while Aido Rover provides the most measurable Week 2 bridge. Fleet-level z-scores, cross-unit normalization, and edge-conscious benchmarks are modest but concrete ways to test the broader cross-body learning idea without claiming access to private InGen systems.

## Cross-Theme Conclusion

Across the four themes, the Week 2 benchmark hypothesis is that engineered time-series features plus classical and boosted models can form a strong, interpretable baseline for rare Aido Rover fault classification under edge constraints. Deep anomaly models, VLA policies, and multi-agent learning are important for the longer physical-AI arc, but Week 2 should first establish whether rolling, spectral, cross-channel, and fleet-normalized features let Logistic Regression, Random Forest, XGBoost, LightGBM, and One-Class SVM achieve competitive F1, AUROC, and PR-AUC with a deployable complexity profile. If classical or boosted models are close to deep baselines, the research result will favor edge practicality; if deep models win significantly, the gain must be weighed against latency, interpretability, and deployment cost.
