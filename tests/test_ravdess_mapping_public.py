#!/usr/bin/env python3
"""Dependency-light smoke tests for the public RAVDESS analysis core."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ravdess_mapping as mapping


class PublicMappingTests(unittest.TestCase):
    def test_uid_parser_recovers_actor_and_anger_label(self) -> None:
        parsed = mapping.parse_uid("03-01-05-01-02-01-24")
        self.assertEqual(parsed["actor"], "Actor_24")
        self.assertEqual(parsed["label"], "anger")

    def test_feature_preprocessing_uses_fitted_actor_statistics(self) -> None:
        raw = np.array([[2.0] * len(mapping.FEATURES)])
        fitted = {
            "feature_order": [functional for _, functional in mapping.FEATURES],
            "actor_stats": {
                "Actor_01": {
                    "mean": [1.0] * len(mapping.FEATURES),
                    "sd": [1.0] * len(mapping.FEATURES),
                    "n": 2,
                }
            },
            "class_means": [[0.0] * len(mapping.FEATURES)] * len(mapping.LABELS),
            "sd_ddof": 0,
            "fit_split": "train",
        }
        transformed = mapping.transform_features(raw, ["Actor_01"], [0], fitted)
        np.testing.assert_allclose(transformed["residualized"], raw - 1.0)


if __name__ == "__main__":
    unittest.main()
