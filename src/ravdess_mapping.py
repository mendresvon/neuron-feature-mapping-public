"""Fixed analysis logic for the RAVDESS confirmation study.

This module contains no implicit file discovery and performs no work at import time.  The
protocol-owned notebook supplies UID-joined arrays and calls the stages in order.  Test
arrays are accepted only by :func:`run_one_time_test`, after a validated selection lock
exists.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np

PROTOCOL_PATH = "docs/protocol.md"
PROVENANCE_PATH = "results/ravdess/provenance_preflight.json"
NOTEBOOK_PATH = "notebooks/ravdess-mapping.ipynb"

FEATURES = (
    ("F0 variation", "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2"),
    ("Loudness", "loudness_sma3_amean"),
    ("Jitter", "jitterLocal_sma3nz_amean"),
    ("Shimmer", "shimmerLocaldB_sma3nz_amean"),
    ("Harmonicity", "HNRdBACF_sma3nz_amean"),
    ("Spectral slope", "slopeV0-500_sma3nz_amean"),
)
LABELS = ("ang", "dis", "fea", "hap", "sad", "sur")
EMOTION_CODE_TO_INDEX = {"03": 3, "04": 4, "05": 0, "06": 2, "07": 1, "08": 5}
EXPECTED_SPLIT_COUNTS = {"train": 1352, "validation": 151, "test": 385}

N_NEURONS = 64
GROUP_SIZE = 5
GROUPED_FOLDS = 5
LASSO_ALPHAS = np.logspace(-4.0, 1.0, 100)
RIDGE_ALPHAS = np.logspace(-4.0, 4.0, 81)
LASSO_MAX_ITER = 100_000
CONTROL_COUNT = 2_000
CONTROL_POOL_SIZE = 100_000
BOOTSTRAP_DRAWS = 10_000
SEEDS = {
    "control_pool": 2026082501,
    "actor_bootstrap": 2026082502,
}

IMPLEMENTATION_SPEC = {
    "activation_dimension": N_NEURONS,
    "candidate_group_size": GROUP_SIZE,
    "candidate_feature_count": len(FEATURES),
    "actor_grouped_folds": GROUPED_FOLDS,
    "lasso_alphas": [float(v) for v in LASSO_ALPHAS],
    "lasso_max_iter": LASSO_MAX_ITER,
    "ridge_alphas": [float(v) for v in RIDGE_ALPHAS],
    "ridge_cv_score": "one pooled actor-grouped out-of-fold R^2",
    "scikit_learn_version": "1.3.2",
    "control_count": CONTROL_COUNT,
    "control_pool_size": CONTROL_POOL_SIZE,
    "bootstrap_draws": BOOTSTRAP_DRAWS,
    "seeds": SEEDS,
}

_UID_RE = re.compile(r"^(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})$")


def sha256_file(path: os.PathLike[str] | str, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def repository_commit(repo: os.PathLike[str] | str) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=os.fspath(repo), text=True
    ).strip()


def read_json(path: os.PathLike[str] | str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json_atomic(path: os.PathLike[str] | str, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def parse_uid(uid: str) -> dict:
    """Parse the canonical seven-field RAVDESS identifier."""
    value = Path(str(uid)).stem
    match = _UID_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"unparseable RAVDESS UID: {uid!r}")
    fields = match.groups()
    emotion_code = fields[2]
    if emotion_code not in EMOTION_CODE_TO_INDEX:
        raise ValueError(f"ineligible RAVDESS emotion code {emotion_code!r} in {uid!r}")
    label_index = EMOTION_CODE_TO_INDEX[emotion_code]
    return {
        "uid": value,
        "actor": f"Actor_{fields[6]}",
        "emotion_code": emotion_code,
        "label_index": label_index,
        "label": LABELS[label_index],
    }


def validate_split_uids(split_uids: dict[str, list[str]]) -> dict[str, list[dict]]:
    if set(split_uids) != set(EXPECTED_SPLIT_COUNTS):
        raise AssertionError(f"split keys must be {sorted(EXPECTED_SPLIT_COUNTS)}")
    parsed = {}
    seen = {}
    for split in ("train", "validation", "test"):
        uids = [str(value) for value in split_uids[split]]
        if len(uids) != EXPECTED_SPLIT_COUNTS[split]:
            raise AssertionError(
                f"{split}: expected {EXPECTED_SPLIT_COUNTS[split]} UIDs, got {len(uids)}"
            )
        if len(set(uids)) != len(uids):
            raise AssertionError(f"{split}: duplicate UID")
        parsed[split] = [parse_uid(uid) for uid in uids]
        seen[split] = set(uids)
    for left, right in itertools.combinations(("train", "validation", "test"), 2):
        overlap = seen[left] & seen[right]
        if overlap:
            raise AssertionError(f"{left}/{right}: {len(overlap)} overlapping UIDs")
    if len(set().union(*seen.values())) != sum(EXPECTED_SPLIT_COUNTS.values()):
        raise AssertionError("canonical split union is not 1,888 unique UIDs")
    train_actors = {row["actor"] for row in parsed["train"]}
    for split in ("validation", "test"):
        missing = sorted({row["actor"] for row in parsed[split]} - train_actors)
        if missing:
            raise AssertionError(f"{split}: actors without train rows: {missing}")
    return parsed


def load_and_validate_splits(repo: os.PathLike[str] | str, provenance: dict) -> dict:
    root = Path(repo)
    split_record = provenance["splits"]
    directory = root / split_record["canonical_directory"]
    split_uids = {}
    for split in ("train", "validation", "test"):
        record = split_record[split]
        path = directory / record["filename"]
        if sha256_file(path) != record["sha256"]:
            raise AssertionError(f"{split}: split SHA-256 mismatch")
        split_uids[split] = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    parsed = validate_split_uids(split_uids)
    return {"uids": split_uids, "parsed": parsed}


def validate_provenance(repo: os.PathLike[str] | str, *, hash_large_inputs: bool = True) -> dict:
    """Recheck the value-blind preflight before any data-bearing stage."""
    root = Path(repo)
    provenance = read_json(root / PROVENANCE_PATH)
    if provenance.get("status") != "passed" or not provenance.get("implementation_authorized"):
        raise AssertionError("RAVDESS amendment-resolution preflight does not authorize implementation")
    if provenance.get("activation_values_inspected") or provenance.get("acoustic_feature_values_inspected"):
        raise AssertionError("preflight unexpectedly records inspected experiment values")
    protocol = provenance["protocol"]
    if protocol["path"] != PROTOCOL_PATH or sha256_file(root / protocol["path"]) != protocol["sha256"]:
        raise AssertionError("active protocol path or SHA-256 differs from the preflight")
    source_records = (
        provenance["protocol_amendment_record"],
        provenance["blocked_preflight_audit_record"],
        {
            "path": provenance["runtime_environment"]["historical_requirements_path"],
            "sha256": provenance["runtime_environment"]["historical_requirements_sha256"],
        },
        {
            "path": provenance["class_index_mapping"]["source_path"],
            "sha256": provenance["class_index_mapping"]["source_sha256"],
        },
        {
            "path": provenance["amended_audio_route"]["preprocessing_source"],
            "sha256": provenance["amended_audio_route"]["preprocessing_source_sha256"],
        },
        {
            "path": provenance["audio_cls_hook"]["capture_reference"].split(":", 1)[0],
            "sha256": provenance["audio_cls_hook"]["capture_source_sha256"],
        },
        {
            "path": provenance["acoustic_extractor"]["extractor_source"],
            "sha256": provenance["acoustic_extractor"]["extractor_source_sha256"],
        },
        {
            "path": "model/src/models/e2e.py",
            "sha256": provenance["audio_cls_hook"]["model_source_sha256"],
        },
    )
    for record in source_records:
        if sha256_file(root / record["path"]) != record["sha256"]:
            raise AssertionError(f"provenance source SHA-256 mismatch: {record['path']}")
    split_info = load_and_validate_splits(root, provenance)
    if hash_large_inputs:
        for key in ("checkpoint",):
            record = provenance[key]
            if sha256_file(root / record["path"]) != record["sha256"]:
                raise AssertionError(f"{key} SHA-256 mismatch")
        route = provenance["amended_audio_route"]
        if sha256_file(root / route["archive"]) != route["archive_sha256"]:
            raise AssertionError("source archive SHA-256 mismatch")
    if provenance["class_index_mapping"]["model_labels"] != {
        label: index for index, label in enumerate(LABELS)
    }:
        raise AssertionError("class-index mapping differs from fixed label order")
    if provenance["audio_cls_hook"]["expected_shape"] != "[B, 64]":
        raise AssertionError("audio CLS hook is not the fixed 64-dimensional representation")
    return {"provenance": provenance, **split_info}


def _as_2d(values, columns: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != columns:
        raise AssertionError(f"{name}: expected [N, {columns}], got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise AssertionError(f"{name}: non-finite values")
    return array


def _as_vector(values, length: int, name: str, dtype=None) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    if array.ndim != 1 or len(array) != length:
        raise AssertionError(f"{name}: expected [{length}], got {array.shape}")
    return array


def fit_feature_preprocessor(train_raw, train_actors, train_labels) -> dict:
    """Fit actor normalization and class residualization on train rows only."""
    raw = _as_2d(train_raw, len(FEATURES), "train raw features")
    actors = _as_vector(train_actors, len(raw), "train actors").astype(str)
    labels = _as_vector(train_labels, len(raw), "train labels", int)
    if np.any((labels < 0) | (labels >= len(LABELS))):
        raise AssertionError("train labels outside fixed class mapping")
    actor_stats = {}
    for actor in sorted(set(actors.tolist())):
        rows = raw[actors == actor]
        mean = rows.mean(axis=0)
        sd = rows.std(axis=0, ddof=0)
        if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(sd)) or np.any(sd <= 0):
            raise AssertionError(f"actor {actor}: unusable train feature mean or SD")
        actor_stats[actor] = {"mean": mean.tolist(), "sd": sd.tolist(), "n": len(rows)}
    actor_normalized = np.empty_like(raw)
    for actor, stats in actor_stats.items():
        keep = actors == actor
        actor_normalized[keep] = (raw[keep] - stats["mean"]) / stats["sd"]
    class_means = np.empty((len(LABELS), len(FEATURES)), dtype=float)
    for label in range(len(LABELS)):
        rows = actor_normalized[labels == label]
        if not len(rows):
            raise AssertionError(f"train has no rows for {LABELS[label]}")
        class_means[label] = rows.mean(axis=0)
    return {
        "feature_order": [functional for _, functional in FEATURES],
        "actor_stats": actor_stats,
        "class_means": class_means.tolist(),
        "sd_ddof": 0,
        "fit_split": "train",
    }


def transform_features(raw_values, actors, labels, fitted: dict) -> dict[str, np.ndarray]:
    raw = _as_2d(raw_values, len(FEATURES), "raw features")
    actors = _as_vector(actors, len(raw), "actors").astype(str)
    labels = _as_vector(labels, len(raw), "labels", int)
    actor_normalized = np.empty_like(raw)
    for actor in sorted(set(actors.tolist())):
        if actor not in fitted["actor_stats"]:
            raise AssertionError(f"actor {actor} has no train-fitted normalization")
        stats = fitted["actor_stats"][actor]
        keep = actors == actor
        actor_normalized[keep] = (raw[keep] - stats["mean"]) / stats["sd"]
    class_means = np.asarray(fitted["class_means"], dtype=float)
    if np.any((labels < 0) | (labels >= len(class_means))):
        raise AssertionError("labels outside fixed class mapping")
    residualized = actor_normalized - class_means[labels]
    if not np.all(np.isfinite(residualized)):
        raise AssertionError("non-finite transformed feature values")
    return {"raw": raw, "actor_normalized": actor_normalized, "residualized": residualized}


def fit_activation_scaler(train_activations) -> dict:
    values = _as_2d(train_activations, N_NEURONS, "train activations")
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=0)
    if np.any(sd <= 0) or np.any(~np.isfinite(sd)):
        raise AssertionError("train activation dimensions have zero or non-finite SD")
    return {"mean": mean.tolist(), "sd": sd.tolist(), "sd_ddof": 0, "fit_split": "train"}


def transform_activations(values, fitted: dict) -> np.ndarray:
    array = _as_2d(values, N_NEURONS, "activations")
    transformed = (array - np.asarray(fitted["mean"])) / np.asarray(fitted["sd"])
    if not np.all(np.isfinite(transformed)):
        raise AssertionError("non-finite standardized activations")
    return transformed


def grouped_folds(groups, n_splits: int = GROUPED_FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = np.asarray(groups).astype(str)
    unique, counts = np.unique(groups, return_counts=True)
    if len(unique) < n_splits:
        raise AssertionError(f"need at least {n_splits} actor groups")
    # Fix fold construction independently of scikit-learn version.  Largest actor groups
    # are assigned first to the currently smallest fold; actor name and fold index break
    # exact ties.  No actor can appear on both sides of a fold.
    fold_groups = [[] for _ in range(n_splits)]
    fold_sizes = [0] * n_splits
    ordered = sorted(zip(unique.tolist(), counts.tolist()), key=lambda item: (-item[1], item[0]))
    for group, count in ordered:
        fold = min(range(n_splits), key=lambda index: (fold_sizes[index], index))
        fold_groups[fold].append(group)
        fold_sizes[fold] += count
    folds = []
    all_rows = np.arange(len(groups))
    for validation_groups in fold_groups:
        valid = np.flatnonzero(np.isin(groups, validation_groups))
        train = all_rows[~np.isin(groups, validation_groups)]
        if not len(train) or not len(valid):
            raise AssertionError("actor-grouped fold is empty")
        folds.append((train, valid))
    return folds


def pooled_r2(actual, predicted) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.ndim != 1:
        raise AssertionError("R^2 inputs must be same-length vectors")
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    if denominator <= 0:
        raise AssertionError("R^2 target is constant")
    return float(1.0 - np.sum((actual - predicted) ** 2) / denominator)


def _ridge_coefficients(X: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return one centered Ridge fit per alpha as [features, alphas] plus intercepts."""
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    centered_x = X - x_mean
    centered_y = y - y_mean
    eigenvalues, eigenvectors = np.linalg.eigh(centered_x.T @ centered_x)
    projected = eigenvectors.T @ (centered_x.T @ centered_y)
    coefficients = eigenvectors @ (projected[:, None] / (eigenvalues[:, None] + alphas[None, :]))
    intercepts = y_mean - x_mean @ coefficients
    return coefficients, intercepts


def fit_ridge_probe(X, y, groups, neurons) -> dict:
    values = np.asarray(X, dtype=float)[:, list(neurons)]
    target = _as_vector(y, len(values), "Ridge target", float)
    folds = grouped_folds(groups)
    oof = np.empty((len(values), len(RIDGE_ALPHAS)), dtype=float)
    for train, valid in folds:
        coefficients, intercepts = _ridge_coefficients(values[train], target[train], RIDGE_ALPHAS)
        oof[valid] = values[valid] @ coefficients + intercepts
    scores = np.array([pooled_r2(target, oof[:, index]) for index in range(len(RIDGE_ALPHAS))])
    best = int(np.flatnonzero(scores == scores.max())[0])
    coefficients, intercepts = _ridge_coefficients(values, target, RIDGE_ALPHAS[[best]])
    return {
        "neurons": [int(value) for value in neurons],
        "alpha": float(RIDGE_ALPHAS[best]),
        "coefficient": coefficients[:, 0].tolist(),
        "intercept": float(intercepts[0]),
        "train_oof_r2": float(scores[best]),
    }


def predict_ridge(probe: dict, standardized_activations) -> np.ndarray:
    X = np.asarray(standardized_activations, dtype=float)[:, probe["neurons"]]
    return X @ np.asarray(probe["coefficient"], dtype=float) + float(probe["intercept"])


def linked_target_emotion(actor_normalized_target, labels) -> dict:
    values = np.asarray(actor_normalized_target, dtype=float)
    labels = np.asarray(labels, dtype=int)
    grand_mean = float(values.mean())
    class_means = np.array([values[labels == index].mean() for index in range(len(LABELS))])
    within_ss = sum(
        float(np.sum((values[labels == index] - class_means[index]) ** 2))
        for index in range(len(LABELS))
    )
    denominator = len(values) - len(LABELS)
    pooled_sd = math.sqrt(within_ss / denominator) if denominator > 0 else 0.0
    if not np.isfinite(pooled_sd) or pooled_sd <= 0:
        raise AssertionError("pooled within-class SD is unusable")
    deviations = np.abs(class_means - grand_mean) / pooled_sd
    winner = int(np.flatnonzero(deviations == deviations.max())[0])
    return {
        "index": winner,
        "label": LABELS[winner],
        "standardized_absolute_deviation": float(deviations[winner]),
        "class_means": class_means.tolist(),
        "grand_mean": grand_mean,
        "pooled_within_class_sd": pooled_sd,
    }


def fit_candidate(
    standardized_train,
    residualized_target,
    actor_normalized_target,
    train_actors,
    train_labels,
    feature_index: int,
) -> dict:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LassoCV

    X = _as_2d(standardized_train, N_NEURONS, "standardized train activations")
    y = _as_vector(residualized_target, len(X), "residualized target", float)
    folds = grouped_folds(train_actors)
    estimator = LassoCV(
        alphas=LASSO_ALPHAS,
        cv=folds,
        max_iter=LASSO_MAX_ITER,
        selection="cyclic",
        fit_intercept=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(X, y)
    convergence_warnings = sum(issubclass(item.category, ConvergenceWarning) for item in caught)
    coefficients = np.asarray(estimator.coef_, dtype=float)
    nonzero = np.flatnonzero(coefficients != 0.0)
    ordered = nonzero[np.argsort(-np.abs(coefficients[nonzero]), kind="stable")]
    reason = None
    if convergence_warnings:
        reason = "lasso_convergence_warning"
    elif not np.all(np.isfinite(coefficients)) or not np.isfinite(estimator.alpha_):
        reason = "lasso_non_finite"
    elif len(ordered) < GROUP_SIZE:
        reason = "fewer_than_five_nonzero_coefficients"
    bucket, functional = FEATURES[feature_index]
    candidate = {
        "table_index": int(feature_index),
        "bucket": bucket,
        "functional": functional,
        "eligible": reason is None,
        "ineligible_reason": reason,
        "lasso": {
            "alpha": float(estimator.alpha_),
            "convergence_warnings": int(convergence_warnings),
            "n_nonzero": len(nonzero),
            "coefficient": coefficients.tolist(),
        },
        "target_emotion": linked_target_emotion(actor_normalized_target, train_labels),
    }
    if reason is None:
        neurons = ordered[:GROUP_SIZE]
        candidate["neurons"] = [int(value) for value in neurons]
        candidate["coefficient_signs"] = [int(np.sign(coefficients[value])) for value in neurons]
        candidate["ridge_probe"] = fit_ridge_probe(X, y, train_actors, neurons)
    return candidate


def softmax(logits) -> np.ndarray:
    values = np.asarray(logits, dtype=float)
    shifted = values - values.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def logits_after_mean_ablation(
    clean_logits,
    activations,
    train_means,
    audio_head_weight,
    fusion_audio_weight: float,
    neurons,
) -> np.ndarray:
    clean = _as_2d(clean_logits, len(LABELS), "clean logits")
    X = _as_2d(activations, N_NEURONS, "activations")
    means = _as_vector(train_means, N_NEURONS, "train activation means", float)
    head = np.asarray(audio_head_weight, dtype=float)
    if head.shape != (len(LABELS), N_NEURONS):
        raise AssertionError(f"audio head weight: expected {(len(LABELS), N_NEURONS)}, got {head.shape}")
    group = np.asarray(neurons, dtype=int)
    if len(group) != GROUP_SIZE or len(np.unique(group)) != GROUP_SIZE:
        raise AssertionError("ablation group must contain five unique neurons")
    delta_audio = (means[group] - X[:, group]) @ head[:, group].T
    return clean + float(fusion_audio_weight) * delta_audio


def behavioral_metrics(clean_logits, ablated_logits, labels, target_index: int) -> dict:
    clean = _as_2d(clean_logits, len(LABELS), "clean logits")
    ablated = _as_2d(ablated_logits, len(LABELS), "ablated logits")
    labels = _as_vector(labels, len(clean), "labels", int)
    rows = np.arange(len(labels))
    delta = softmax(clean)[rows, labels] - softmax(ablated)[rows, labels]
    target = labels == int(target_index)
    if not target.any() or not (~target).any():
        raise AssertionError("behavioral selectivity needs target and non-target rows")
    per_class = {}
    clean_prediction = clean.argmax(axis=1)
    ablated_prediction = ablated.argmax(axis=1)
    for index, label in enumerate(LABELS):
        keep = labels == index
        per_class[label] = {
            "n": int(keep.sum()),
            "mean_delta_p_true": float(delta[keep].mean()),
            "clean_accuracy": float(np.mean(clean_prediction[keep] == labels[keep])),
            "ablated_accuracy": float(np.mean(ablated_prediction[keep] == labels[keep])),
        }
    return {
        "target_mean_delta_p_true": float(delta[target].mean()),
        "other_mean_delta_p_true": float(delta[~target].mean()),
        "selectivity": float(delta[target].mean() - delta[~target].mean()),
        "clean_accuracy": float(np.mean(clean_prediction == labels)),
        "ablated_accuracy": float(np.mean(ablated_prediction == labels)),
        "per_class": per_class,
        "row_delta_p_true": delta,
    }


def evaluate_validation_candidate(candidate: dict, standardized_validation, residualized_target,
                                  validation_activations, clean_logits, labels,
                                  train_activation_means, audio_head_weight,
                                  fusion_audio_weight: float) -> dict:
    if not candidate["eligible"]:
        return {"r2": None, "behavioral_selectivity": None, "ready": False}
    predicted = predict_ridge(candidate["ridge_probe"], standardized_validation)
    feature_r2 = pooled_r2(np.asarray(residualized_target, dtype=float), predicted)
    ablated = logits_after_mean_ablation(
        clean_logits,
        validation_activations,
        train_activation_means,
        audio_head_weight,
        fusion_audio_weight,
        candidate["neurons"],
    )
    behavior = behavioral_metrics(
        clean_logits, ablated, labels, candidate["target_emotion"]["index"]
    )
    behavior.pop("row_delta_p_true")
    return {
        "r2": feature_r2,
        "behavioral_selectivity": behavior["selectivity"],
        "behavior": behavior,
        "ready": bool(feature_r2 > 0 and behavior["selectivity"] > 0),
    }


def choose_validation_winner(candidates: list[dict]) -> dict | None:
    ready = [candidate for candidate in candidates if candidate["validation"]["ready"]]
    if not ready:
        return None
    return min(
        ready,
        key=lambda candidate: (
            -candidate["validation"]["behavioral_selectivity"],
            -candidate["validation"]["r2"],
            candidate["table_index"],
        ),
    )


def train_ablation_energy(train_activations, train_means) -> np.ndarray:
    values = _as_2d(train_activations, N_NEURONS, "train activations")
    means = _as_vector(train_means, N_NEURONS, "train activation means", float)
    return np.mean((values - means) ** 2, axis=0)


def matched_random_groups(neuron_energy, selected_group) -> dict:
    energy = _as_vector(neuron_energy, N_NEURONS, "neuron energy", float)
    selected = tuple(sorted(int(value) for value in selected_group))
    if len(selected) != GROUP_SIZE or len(set(selected)) != GROUP_SIZE:
        raise AssertionError("selected group must contain five unique neurons")
    rng = np.random.default_rng(SEEDS["control_pool"])
    pool = set()
    while len(pool) < CONTROL_POOL_SIZE:
        group = tuple(sorted(rng.choice(N_NEURONS, GROUP_SIZE, replace=False).tolist()))
        if group != selected:
            pool.add(group)
    selected_energy = float(energy[list(selected)].sum())
    ranked = sorted(
        pool,
        key=lambda group: (abs(float(energy[list(group)].sum()) - selected_energy), group),
    )
    controls = ranked[:CONTROL_COUNT]
    return {
        "selected_energy": selected_energy,
        "pool_size": CONTROL_POOL_SIZE,
        "count": CONTROL_COUNT,
        "seed": SEEDS["control_pool"],
        "groups": [list(group) for group in controls],
        "absolute_energy_difference": [
            abs(float(energy[list(group)].sum()) - selected_energy) for group in controls
        ],
    }


def empirical_tail(observed: float, controls) -> float:
    values = np.asarray(controls, dtype=float)
    if len(values) != CONTROL_COUNT or not np.all(np.isfinite(values)):
        raise AssertionError(f"random-control statistic must contain {CONTROL_COUNT} finite values")
    return float((1 + np.sum(values >= observed)) / (1 + CONTROL_COUNT))


def actor_clustered_selectivity_interval(row_delta, labels, actors, target_index: int) -> dict:
    delta = np.asarray(row_delta, dtype=float)
    labels = np.asarray(labels, dtype=int)
    actors = np.asarray(actors).astype(str)
    unique = np.unique(actors)
    rng = np.random.default_rng(SEEDS["actor_bootstrap"])
    estimates = []
    for _ in range(BOOTSTRAP_DRAWS):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(actors == actor) for actor in sampled])
        target = labels[indices] == target_index
        if target.any() and (~target).any():
            estimates.append(float(delta[indices][target].mean() - delta[indices][~target].mean()))
    if not estimates:
        raise AssertionError("actor bootstrap retained no usable draws")
    return {
        "seed": SEEDS["actor_bootstrap"],
        "draws_requested": BOOTSTRAP_DRAWS,
        "draws_retained": len(estimates),
        "actors": len(unique),
        "ci_95": [float(value) for value in np.percentile(estimates, [2.5, 97.5])],
    }


def validate_selection_lock(payload: dict) -> None:
    if payload.get("artifact_kind") != "selection_lock" or payload.get("status") != "locked":
        raise AssertionError("selection lock kind/status invalid")
    if payload.get("test_values_inspected") is not False:
        raise AssertionError("selection lock must state that test values were not inspected")
    selected = payload.get("selected", {})
    if len(selected.get("neurons", [])) != GROUP_SIZE:
        raise AssertionError("selection lock does not freeze five neurons")
    controls = payload.get("matched_random_controls", {})
    groups = [tuple(group) for group in controls.get("groups", [])]
    if len(groups) != CONTROL_COUNT or len(set(groups)) != CONTROL_COUNT:
        raise AssertionError("selection lock does not freeze 2,000 unique controls")
    if tuple(sorted(selected["neurons"])) in {tuple(sorted(group)) for group in groups}:
        raise AssertionError("selected group appears in random controls")
    if payload.get("implementation_spec") != IMPLEMENTATION_SPEC:
        raise AssertionError("selection lock implementation settings differ from fixed code")


def run_one_time_test(
    selection_lock: dict,
    standardized_train,
    standardized_test,
    train_actors,
    residualized_train_target,
    residualized_test_target,
    actor_normalized_train_target,
    actor_normalized_test_target,
    test_activations,
    clean_test_logits,
    test_labels,
    test_actors,
    audio_head_weight,
    fusion_audio_weight: float,
) -> dict:
    """Evaluate the frozen winner and controls once, after lock validation."""
    validate_selection_lock(selection_lock)
    selected = selection_lock["selected"]
    selected_probe = selected["ridge_probe"]
    selected_prediction = predict_ridge(selected_probe, standardized_test)
    selected_r2 = pooled_r2(residualized_test_target, selected_prediction)
    raw_probe = fit_ridge_probe(
        standardized_train, actor_normalized_train_target, train_actors, selected["neurons"]
    )
    raw_r2 = pooled_r2(
        actor_normalized_test_target, predict_ridge(raw_probe, standardized_test)
    )
    ablated = logits_after_mean_ablation(
        clean_test_logits,
        test_activations,
        selection_lock["train_activation_means"],
        audio_head_weight,
        fusion_audio_weight,
        selected["neurons"],
    )
    behavior = behavioral_metrics(
        clean_test_logits, ablated, test_labels, selected["target_emotion"]["index"]
    )
    interval = actor_clustered_selectivity_interval(
        behavior["row_delta_p_true"],
        test_labels,
        test_actors,
        selected["target_emotion"]["index"],
    )
    behavior.pop("row_delta_p_true")

    controls = []
    for group in selection_lock["matched_random_controls"]["groups"]:
        probe = fit_ridge_probe(
            standardized_train, residualized_train_target, train_actors, group
        )
        feature_r2 = pooled_r2(
            residualized_test_target, predict_ridge(probe, standardized_test)
        )
        random_ablated = logits_after_mean_ablation(
            clean_test_logits,
            test_activations,
            selection_lock["train_activation_means"],
            audio_head_weight,
            fusion_audio_weight,
            group,
        )
        random_behavior = behavioral_metrics(
            clean_test_logits,
            random_ablated,
            test_labels,
            selected["target_emotion"]["index"],
        )
        controls.append(
            {
                "neurons": list(group),
                "ridge_probe": probe,
                "residualized_test_r2": feature_r2,
                "behavioral_selectivity": random_behavior["selectivity"],
            }
        )
    r2_tail = empirical_tail(selected_r2, [row["residualized_test_r2"] for row in controls])
    behavior_tail = empirical_tail(
        behavior["selectivity"], [row["behavioral_selectivity"] for row in controls]
    )
    feature_pass = bool(selected_r2 > 0 and r2_tail <= 0.05)
    behavior_pass = bool(behavior["selectivity"] > 0 and behavior_tail <= 0.05)
    established = feature_pass and behavior_pass
    return {
        "artifact_kind": "confirmatory_test_result",
        "study": "RAVDESS confirmation study",
        "selection_lock_sha256": selection_lock["artifact_sha256"],
        "selected": {
            "bucket": selected["bucket"],
            "functional": selected["functional"],
            "neurons": selected["neurons"],
            "target_emotion": selected["target_emotion"],
            "residualized_test_r2": selected_r2,
            "raw_actor_normalized_test_r2": raw_r2,
            "raw_probe": raw_probe,
            "behavior": behavior,
            "actor_clustered_selectivity": interval,
        },
        "random_controls": controls,
        "gates": {
            "feature": {
                "r2_greater_than_zero": bool(selected_r2 > 0),
                "one_sided_tail_area": r2_tail,
                "tail_at_most_0_05": bool(r2_tail <= 0.05),
                "passed": feature_pass,
            },
            "behavior": {
                "selectivity_greater_than_zero": bool(behavior["selectivity"] > 0),
                "one_sided_tail_area": behavior_tail,
                "tail_at_most_0_05": bool(behavior_tail <= 0.05),
                "passed": behavior_pass,
            },
        },
        "mapping_established": established,
        "paper_wording": (
            "The prespecified neuron-to-acoustic-feature mapping was established."
            if established
            else "The prespecified mapping was not established."
        ),
        "implementation_spec": IMPLEMENTATION_SPEC,
    }


def stamp_artifact(payload: dict) -> dict:
    """Return a copy with a SHA-256 over its canonical unstamped JSON representation."""
    result = dict(payload)
    result.pop("artifact_sha256", None)
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    result["artifact_sha256"] = hashlib.sha256(encoded).hexdigest()
    return result


def validate_stamped_artifact(payload: dict) -> None:
    expected = payload.get("artifact_sha256")
    if not expected or stamp_artifact(payload)["artifact_sha256"] != expected:
        raise AssertionError("artifact self-hash mismatch")
