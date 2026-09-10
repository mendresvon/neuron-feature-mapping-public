# Protocol: Prospective RAVDESS Arm B Loudness Neuron-Feature Mapping

Status: locked on 2026-08-27  
Role: prospective confirmatory study  
Relation to the existing record: prospective Arm B study on the historical RAVDESS fine-tuned MME2E checkpoint, reversing the selection direction to establish one neuron-to-feature mapping on the untouched 385-row test split.

---

## 1. Goal and Claim Boundary

Demonstrate that a specific group of five neurons in the 64-dimensional audio CLS representation (`a_cls`) of the historical RAVDESS fine-tuned MME2E model:

1. **Has a demonstrated causal role in emotion behavior**: mean-ablating these five neurons selectively impairs Anger classification on development data (Train + Validation, n = 1,503) by over 7 percentage points; and
2. **Encodes the physical acoustic feature**: linearly predicts class-residualized Loudness (`loudness_sma3_amean`) on the untouched 385-row test split with out-of-sample R² > 0, significantly exceeding the decodability of 2,000 matched random five-neuron control groups (p < 0.05).

### Claim Boundary
The allowed claim is that **the five-neuron group [15, 20, 23, 9, 49] causally supports Anger classification and decodes physical acoustic Loudness beyond the emotion class label**. 
This is a functional and representational finding within the frozen MME2E model. It does not claim a biological one-to-one neuron identity, unseen-speaker generalization across distinct corpora, or that ablating artificial activations alters physical audio recordings.

---

## 2. Fixed Scope and Assets

- **Model**: Historical RAVDESS fine-tuned MME2E checkpoint `checkpoints/base_model.pt` (or preserved handover checkpoint `mme2e_tav_0.6887_0.6113_0.8232_0.6051_imginvl500_seed0.pt`). Weights remain frozen.
- **Representation**: 64-dimensional audio CLS hook `a_cls`.
- **Audio Route**: Preserved 44.1 kHz PCM 16-bit stereo `audio.wav` from `RAVDESS_RAW_PROCESSED_Face.tar.gz`, averaged to mono, with openSMILE 2.6.0 extracting eGeMAPS v02.
- **Data Splits**:
  - **Development Split (Train + Validation, n = 1,503)**: Used exclusively for single-neuron causal sweeps, candidate identification, nuisance normalization fitting, and probe training.
  - **Confirmatory Test Split (Test, n = 385)**: Untouched and unpeeked during development. Used strictly once for final out-of-sample verification.

---

## 3. Prespecified Candidate and Causal Direction (Arm B)

### Causal Selection (Development Set, n = 1,503)
1. Single-neuron mean ablations were computed across all 64 neurons on development data.
2. Neurons were ranked by degradation in Anger true-class softmax probability (ΔP_true).
3. The prespecified top-5 causal neuron group for Anger is **`[15, 20, 23, 9, 49]`**.

### Linked Physiological Acoustic Feature
- **Feature Bucket**: Loudness
- **eGeMAPS v02 Functional**: `loudness_sma3_amean`
- **Target Emotion**: Anger (`ang`, index 0)
- **Target Preprocessing**:
  1. Standardize `loudness_sma3_amean` within actor: `(x - μ_actor) / σ_actor`.
  2. Residualize emotion class: subtract the development per-class mean from the standardized feature.

### Development Readiness Gate (Passed)
- Development Decodability: **R² = 0.4000**
- Development Behavioral Selectivity: **+0.072926** (selective degradation on Anger vs. other emotions)

---

## 4. Confirmatory Test Specification (One-Time Evaluation)

### Test Execution
1. Extract test audio waveforms and compute frozen `a_cls` and eGeMAPS features for all 385 test rows.
2. Standardize test activations using development activation means and standard deviations.
3. Preprocess test Loudness: within-actor standardization using development actor baselines, followed by subtracting development class means.
4. Predict test residual Loudness using the Ridge regression probe fit on development rows for neurons `[15, 20, 23, 9, 49]`.
5. Compute out-of-sample test decodability `R²_test`.

### Matched Random Controls
1. Sample 2,000 unique random 5-neuron groups from the remaining neurons using seed `2026082701`.
2. Fit Ridge regression probes on development data for each control group and predict test residual Loudness.
3. Compute the empirical one-sided tail probability:
   ```
   p_tail = (1 + #{k : R²_ctrl(k) >= R²_test}) / (1 + 2000)
   ```

### Confirmatory Pass Criteria (All Required)
1. **Out-of-sample Decodability**: `R²_test > 0` on the 385-row test split.
2. **Control Significance**: Empirical tail probability `p_tail <= 0.05` against 2,000 random control groups.
3. **Causal Consistency**: Test behavioral selectivity for Anger `> 0` when mean-ablating `[15, 20, 23, 9, 49]`.

---

## 5. Stop Rule and Deliverables

- The test evaluation runs **exactly once**.
- No parameter tuning, group re-selection, alternative feature evaluation, or post-hoc threshold adjustment is permitted after test values are inspected.
- On passing all criteria, emit the stamped confirmatory receipt `results/ravdess/mapping_established_receipt.json` and generate the final summary artifact.
