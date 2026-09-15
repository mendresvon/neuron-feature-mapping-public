# Neuron-to-feature mapping: public release draft

Status: public draft, not a final release.

This repository is a small, history-free release of the analysis core and final artifacts
from a prospective RAVDESS Arm B study of a historical multimodal emotion model. It is
intended to make the method and the result inspectable without redistributing recordings,
model weights, private provenance, or the internal research archive.

## Result

The five-neuron group had test Loudness decodability of R² = 0.4151 and selective Anger
behavioral selectivity of +0.0725 on the untouched 385-row test split. However, 37.9% of
2,000 matched random control groups equaled or exceeded the candidate group (control-tail
p = 0.3788). The preregistered neuron-to-feature mapping was therefore not established.

Distributed Loudness encoding remains a plausible candidate interpretation, not an
established discrete module. No mediation test established that encoded Loudness caused the
Anger behavior.

## Contents

- `src/ravdess_mapping.py`: fixed analysis logic used by the study.
- `tests/test_ravdess_mapping_public.py`: small dependency-light smoke tests for the public
  analysis core.
- `docs/protocol.md`: locked study protocol and claim boundary.
- `results/ravdess/test_result.json`: authoritative test result artifact.
- `results/ravdess/figure*.png`: result figures.
- `DATA_AND_CODE_RIGHTS.md`: redistribution and attribution boundary.
- `RELEASE_STATUS.md`: checklist that must pass before publication.

## Reproduction boundary

The historical checkpoint, original RAVDESS recordings, full activation tables, and internal
provenance bundle are intentionally absent. Consequently, this repository does not claim to
rerun the one-time test evaluation from a fresh clone. The result JSON is a preserved artifact,
not a new computation.

The smoke tests can be run with Python 3.10 or newer after installing `requirements.txt`:

```bash
python -m unittest discover -s tests -v
```

## Rights and citation

Do not add RAVDESS recordings, checkpoint weights, or other excluded artifacts to this
repository. Review `DATA_AND_CODE_RIGHTS.md` and `RELEASE_STATUS.md` before treating this
draft as a final release. Author and citation metadata remain intentionally pending
confirmation.
