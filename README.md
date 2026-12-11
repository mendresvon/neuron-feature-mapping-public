# Acoustic Feature Mapping of Emotion-Selective Neurons

Tests in a preregistered RAVDESS follow-up whether five causally anger-selective audio neurons selectively encode vocal loudness beyond the emotion label compared to random neuron groups.

**Lab:** NCKU CSIE (Prof. Kun-Chan Lan, 2026) · **Paper:** Pre-to-Post NeurIPS 2026 Workshop (3rd author) · **Scope:** Companion study (excluded from final manuscript)

## Findings at a glance

| Measurement | Outcome | Verified detail |
| :--- | :--- | :--- |
| Dataset & splits (RAVDESS, 6 emotions) | `1,888` utterances total | Development `n = 1,503` (`1,352` train + `151` validation); untouched one-time confirmatory Test `n = 385` |
| Candidate neurons & acoustic target | Locked before test eval | Top-5 causal Anger neurons `[15, 20, 23, 9, 49]` in 64-d `a_cls`; actor-standardized, class-residualized eGeMAPS v02 Loudness (`loudness_sma3_amean`) |
| Test Anger causal ablation (`n = 385`) | Causal selectivity confirmed | Anger mean probability drop `+6.74 pp` (`0.0674`); Anger behavioral selectivity `+0.0725` (development gate: `+0.0729`) |
| Test Loudness decodability beyond label | Positive out-of-sample `R²` | `R² = 0.4151` on residualized test Loudness (development gate: `0.4000`) |
| Matched random controls (`2,000` 5-sets) | Did not beat random controls | Control mean `R² = 0.3853` (max `0.5297`); empirical one-sided tail `p = 0.3788` (`37.9%` matched or exceeded candidate) |
| Confirmatory verdict | Mapping not established | Dedicated 5-neuron loudness module is not supported; loudness appears distributed across the layer |

## Experimental setup

Following the negative cross-model alignment result in the twin RML causal-ablation study, exploratory checks on audio and video suggested that controlling for the emotion label removed most apparent links between emotion-selective neurons and physical cues. This preregistered Arm B follow-up tested the audio hypothesis strictly once on the Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS) using a frozen fine-tuned MME2E checkpoint and its 64-dimensional audio CLS vector (`a_cls`).

During development (`n = 1,503`: `1,352` train + `151` validation), single-neuron mean ablations ranked the top-5 causal Anger neurons `[15, 20, 23, 9, 49]` by degradation in Anger true-class probability (`Delta P_true`). The target acoustic cue, eGeMAPS v02 Loudness (`loudness_sma3_amean`, extracted via openSMILE 2.6.0), was standardized within actor and residualized against development emotion-class means. A Ridge probe (`alpha` selected via 5-fold actor-grouped cross-validation) was fit on development rows, paired with `2,000` energy-matched random 5-neuron control groups (sampled from a `100,000`-subset pool using seed `2026082701`), and locked in [docs/protocol.md](docs/protocol.md) before touching the `385`-row test split.

## Results & interpretation

![Causal impact of ablating anger-selective neurons 15, 20, 23, 9, and 49 on true-class probability and accuracy](results/ravdess/figure1_anger_causal_ablation.png)

![Out-of-sample loudness decodability of the five anger-selective neurons versus 2,000 matched random five-neuron controls](results/ravdess/figure2_test_decodability_controls.png)

On the untouched `385`-row test split, mean-ablating neurons `[15, 20, 23, 9, 49]` selectively lowered Anger confidence (`+6.74 pp` true-class probability drop; behavioral selectivity `+0.0725`), reproducing the development causal gate (`+0.0729`). The frozen Ridge probe also decoded class-residualized Loudness out of sample (`R² = 0.4151`, closely matching the `0.4000` development gate).

However, the preregistered specificity test did not pass: **37.9% of 2,000 matched random 5-neuron groups matched or exceeded `R² = 0.4151`** (control mean `R² = 0.3853`, max `0.5297`, empirical one-sided tail `p = 0.3788`). Because random five-neuron subsets predict residualized Loudness nearly as well as the Anger-causal set, a dedicated five-neuron Loudness module is not established. Distributed Loudness encoding across `a_cls` remains a plausible interpretation rather than a confirmed localized module, and no mediation test established that encoded Loudness caused the Anger classification behavior.

## Repository contents

- `README.md`: Study overview, verified test metrics, dataset boundaries, and claim scope.
- `docs/protocol.md`: Locked preregistered Arm B protocol and confirmatory pass criteria.
- `src/ravdess_mapping.py`: Fixed, import-safe analysis logic enforcing selection locking before one-time test evaluation.
- `tests/test_ravdess_mapping_public.py`: Dependency-light unit smoke tests for UID parsing and train-fitted feature preprocessing.
- `requirements.txt`: Python dependencies (`numpy==1.26.4`, `scikit-learn==1.3.2`) for running the smoke tests.
- `results/ravdess/test_result.json`: Authoritative preserved result artifact from the one-time confirmatory test run.
- `results/ravdess/figure1_anger_causal_ablation.png`: Per-emotion probability drop and accuracy shift from ablating `[15, 20, 23, 9, 49]`.
- `results/ravdess/figure2_test_decodability_controls.png`: Out-of-sample Loudness predictions and the `2,000`-control null distribution.

## Reproduction & data boundaries

Original RAVDESS audio and video recordings, the historical MME2E model checkpoint, vendored upstream MME2E source code, full activation tables, and internal provenance bundles are intentionally excluded from this public repository. Consequently, this repository cannot rerun the one-time confirmatory test evaluation from a fresh clone; `results/ravdess/test_result.json` and both figures are preserved derived artifacts, and no original recording is embedded in any figure or test fixture.

Dataset attribution: Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS), Livingstone & Russo (2018):
- Zenodo record: https://zenodo.org/records/1188976
- Paper DOI: https://doi.org/10.1371/journal.pone.0196391
- Dataset licensing: https://affectivedatascience.com/licensing.html

Run the unit smoke tests on Python 3.10+ after installing `requirements.txt`:

```bash
python -m unittest discover -s tests -v
```

## Reference

Companion study prepared for the NCKU CSIE summer research project supervised by Prof. Kun-Chan Lan and submitted to the **Pre-to-Post NeurIPS 2026 Workshop**:

> *"Modality Alignment and Transfer Learning Efficacy in Multimodal Emotion Recognition: A Preliminary Analysis"* (Von Mendres, 3rd author). This neuron-feature mapping study was excluded from the final manuscript.

Twin companion study testing within-model causal reliance and cross-model transfer on RML: [multimodal-causal-ablation-public](https://github.com/mendresvon/multimodal-causal-ablation-public).
