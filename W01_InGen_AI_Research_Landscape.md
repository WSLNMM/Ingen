# Week 1: InGen AI Research Landscape

This brief uses only the public source material supplied in the project prompt, the attached internship primer, verified public-facing InGen context from ingendynamics.com, and open research literature. Public materials do not specify InGen internal datasets, detailed model architectures, training metrics, hardware profiles, or production threshold settings; any research framing below is therefore a public, portfolio-safe interpretation rather than a statement about internal implementation.

## Fari

1. **Product context:** Fari is described publicly as a healthcare and eldercare companion robot for health-vitals monitoring, chronic-care support, eldercare assistance, and engagement for older adults.
2. **Target use case:** Fari would support in-home or care-setting monitoring where a companion robot observes wellness-related signals, helps sustain engagement, and surfaces possible changes in condition for caregiver or clinical follow-up.
3. **Primary AI/ML task:** Fari's primary AI/ML task is anomaly detection over personal health, behavior, and interaction streams when labelled negative examples are incomplete or unavailable.
4. **Most important research metric:** Recall at a controlled false-alert rate, because missed deterioration can be costly while excessive false alarms can create caregiver fatigue and reduce trust.
5. **Single most challenging ML problem:** The hardest problem is separating meaningful change from normal person-specific variability across homes, daily routines, sensor placement, and baseline health conditions.
6. **Closest open-literature algorithm family:** Time-series anomaly detection, especially Hundman et al., "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding" (KDD 2018, arXiv:1802.04431), because both settings involve rare abnormal events in sequential telemetry-like streams with incomplete labels.
7. **Product-specific research question:** How can Fari personalize anomaly thresholds to an individual user while still preserving a shared representation that generalizes across homes and care settings?

## Senpai

1. **Product context:** Senpai is described publicly as an educational companion robot for children, designed for personalized, interactive learning at an affordable price point for schools and families.
2. **Target use case:** Senpai would support classroom or home learning interactions where the robot recognizes student gestures, objects, and interaction cues while adapting educational engagement.
3. **Primary AI/ML task:** Senpai's primary AI/ML task is multi-class classification of gesture or object categories from multimodal interaction signals.
4. **Most important research metric:** Macro-F1, because a child-facing educational robot should not only perform well on frequent categories but also maintain reliable recognition for less common gestures or classroom objects.
5. **Single most challenging ML problem:** The hardest problem is robust recognition under child-to-child variation, cluttered environments, occlusion, changing lighting, and affordable hardware constraints.
6. **Closest open-literature algorithm family:** Multimodal temporal classification, represented by Ordóñez and Roggen, "Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition" (Sensors, 2016), because the method combines local temporal feature extraction with sequence modeling across sensor channels.
7. **Product-specific research question:** Which lightweight multimodal features allow Senpai to classify gestures and objects accurately enough for interactive learning while remaining affordable and responsive in school or home settings?

## Sentinel Prime AI

1. **Product context:** Sentinel Prime AI is described publicly as a video-analytics security platform using layered multi-sensor, real-time event and threat detection to distinguish threats from non-threats; the Sentinel Home variant is described as operating locally without cloud dependency, and Sentinel plus Kaiser.Haus is publicly reported to have more than 750,000 hours of field operation.
2. **Target use case:** Sentinel Prime AI targets privacy-preserving physical-security monitoring that detects and prioritizes potential threats in real time while suppressing benign activity.
3. **Primary AI/ML task:** Sentinel Prime AI's primary AI/ML task is binary threat/event classification at the edge, with anomaly detection relevant when labelled negative or threat examples are incomplete.
4. **Most important research metric:** Inference latency under a 20 ms budget, paired with PR-AUC, because security events are rare but the system must still respond locally in real time.
5. **Single most challenging ML problem:** The hardest problem is robust threat/non-threat discrimination across lighting, viewpoint, weather, camera placement, site-specific behavior, and privacy-preserving local inference constraints.
6. **Closest open-literature algorithm family:** Deep one-class and time-series anomaly detection, including Ruff et al., "Deep One-Class Classification" (ICML 2018, PMLR v80) and Xu et al., "Anomaly Transformer" (ICLR 2022, arXiv:2110.02642), because security deployments may have abundant normal data but sparse labelled threat examples.
7. **Product-specific research question:** What model family gives Sentinel Prime AI the best precision-recall behavior while consistently meeting a 20 ms local inference budget?

## Aido Rover

1. **Product context:** Aido Rover is an outdoor or field mobility form factor, such as for agricultural-field patrol, and is publicly described as being in R&D; in this project it is the primary telemetry benchmark anchor.
2. **Target use case:** Aido Rover would support outdoor autonomous patrol and inspection while monitoring its own condition, sensor state, and operating context across terrain and connectivity regimes.
3. **Primary AI/ML task:** Aido Rover's primary AI/ML task is binary rare-fault classification over fleet telemetry, with anomaly detection as the semi-supervised fallback when fault labels are scarce.
4. **Most important research metric:** PR-AUC, because rover faults are expected to be rare and class-imbalanced, making precision-recall behavior more meaningful than accuracy.
5. **Single most challenging ML problem:** The hardest problem is detecting early fault signatures despite fleet heterogeneity, sensor drift, terrain variation, and intermittent connectivity that rules out real-time cloud inference.
6. **Closest open-literature algorithm family:** Telemetry anomaly detection using recurrent models and dynamic thresholds, especially Hundman et al. (KDD 2018, arXiv:1802.04431), because NASA SMAP/MSL telemetry is the closest verified open analogue to rover-style multivariate operational telemetry.
7. **Product-specific research question:** Can engineered rolling, spectral, cross-channel, and inter-unit features paired with classical or boosted models match heavier deep telemetry models for rare Rover fault detection under edge constraints?

## Aido Humanoid

1. **Product context:** Aido Humanoid is a bipedal humanoid research platform publicly described as being in R&D.
2. **Target use case:** Aido Humanoid would support embodied interaction and manipulation research in human environments where locomotion, perception, language, and action must be coordinated.
3. **Primary AI/ML task:** Aido Humanoid's primary AI/ML task is policy learning and regression for perception-conditioned locomotion and manipulation.
4. **Most important research metric:** Task success rate under distribution shift, because a humanoid platform must complete embodied tasks despite changing objects, scenes, instructions, and dynamics.
5. **Single most challenging ML problem:** The hardest problem is learning policies that transfer across tasks and environments while remaining stable and safe on a high-degree-of-freedom bipedal body.
6. **Closest open-literature algorithm family:** Vision-language-action and imitation-learning robot policy models, especially Brohan et al., "RT-2" (2023, arXiv:2307.15818) and Chi et al., "Diffusion Policy" (RSS 2023, arXiv:2303.04137), because they study perception-conditioned action generation for robots.
7. **Product-specific research question:** Which shared representation can let a humanoid platform reuse perception or task knowledge from smaller InGen bodies without assuming identical morphology or action spaces?

## PIC 2.0 / Origami AI

PIC 2.0, externally branded as Origami AI, is described in the supplied public materials as a hardware-agnostic, edge-native, multimodal AI layer deployed across InGen product form factors under the idea "One Brain, Many Bodies." The research interpretation is cross-embodiment transfer under real deployment constraints: local inference for Sentinel, intermittent connectivity for Rover, personalization for Fari and Senpai, and policy learning for Humanoid. Public materials and the internship primer provide one-line functions for six named models, but not detailed architectures.

*"Architectural details of the six models are not public; mappings follow each model's stated one-line function."*

| Model | Stated one-line function | Closest open-literature family | Product research question |
|---|---|---|---|
| GRPO | generalised policy | General robot policy learning and imitation learning. Relevant anchors include Brohan et al., "RT-2" (arXiv:2307.15818) and Chi et al., "Diffusion Policy" (arXiv:2303.04137). The acronym also collides with DeepSeek's Group Relative Policy Optimization, so this brief does not assume they are the same method. | How can policy behavior learned in one InGen body transfer to another without requiring identical sensors, actions, or demonstrations? |
| STUM | state/temporal | State and temporal anomaly modeling. Relevant anchors include Hundman et al. (KDD 2018, arXiv:1802.04431) and Xu et al., "Anomaly Transformer" (arXiv:2110.02642). | What state-window representation best detects Rover telemetry drift or Sentinel event anomalies before failures become obvious? |
| SEOM | semantic/embedding | Semantic representation and cross-embodiment embedding learning. Relevant anchors include Open X-Embodiment Collaboration, "Open X-Embodiment" (arXiv:2310.08864), and Brohan et al., "RT-2" (arXiv:2307.15818). | Which shared embedding space can connect camera, language, object, gesture, and telemetry signals across Senpai, Sentinel, Rover, and Humanoid? |
| AMDC | adaptive decision | Adaptive decision-making under edge and deployment constraints. Relevant anchors include Lin et al., "MCUNet" (arXiv:2007.10319), for efficient on-device inference, and Liu et al., "Isolation Forest" (DOI: 10.1109/ICDM.2008.17), for lightweight anomaly decisions. | How should an InGen system trade off accuracy, latency, compute, and false alarms when operating locally under changing conditions? |
| HTD-IRL | hierarchical task / inverse RL | Hierarchical reinforcement learning and inverse imitation learning. Relevant anchors include the Options framework (R. S. Sutton, D. Precup, and S. Singh, "Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning," Artificial Intelligence, vol. 112, pp. 181–211, 1999), MaxEnt IRL (B. D. Ziebart, A. Maas, J. A. Bagnell, and A. K. Dey, "Maximum Entropy Inverse Reinforcement Learning," AAAI 2008), and Ho and Ermon, "Generative Adversarial Imitation Learning" (arXiv:1606.03476). | Can complex household, patrol, or humanoid tasks be decomposed into reusable sub-skills whose objectives are learned from demonstrations rather than hand-coded rewards? |
| CRL-MRS | continual / multi-robot | Continual and multi-robot learning. Relevant anchors include Lowe et al., "MADDPG" (arXiv:1706.02275) and Open X-Embodiment Collaboration, "Open X-Embodiment" (arXiv:2310.08864). | How can a fleet learn from unit-level differences without letting one robot's local drift degrade the shared model for the rest of the fleet? |

For Week 2, PIC 2.0 is best treated as a research motivation rather than a claim about internal implementation. The synthetic Aido Rover benchmark can test a small, measurable version of the "One Brain, Many Bodies" idea by using inter-unit normalization and edge-conscious model comparison to ask whether fleet telemetry representations remain useful across heterogeneous units.
