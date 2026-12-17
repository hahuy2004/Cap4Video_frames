"""Inference-time query augmentation and score aggregation (ported from MUSE).

Variant zero is always the original query. Weighted RRF uses the *executable*
MUSE weights (1, 0.5/1, ..., 0.5/k), not its outdated fixed-weight docstring.
"""

import json

import numpy as np


def load_query_variants(data, aug_json_path=None, fqs_k=2):
    """Return video IDs and query-major variants, with strict query alignment."""
    if not isinstance(data, dict) or not data:
        raise ValueError("Evaluation JSON must be a nonempty video_id -> {gt, titles} object.")
    if aug_json_path is not None and fqs_k < 1:
        raise ValueError("--fqs_k must be >= 1 when --aug_json_path is supplied.")
    augmentation = None
    if aug_json_path is not None:
        with open(aug_json_path, encoding="utf-8-sig") as stream:
            augmentation = json.load(stream)
        if not isinstance(augmentation, dict):
            raise ValueError("Augmentation JSON must be an object keyed by video ID.")

    video_ids, queries = [], []
    for video_id, item in data.items():
        original = item.get("gt") if isinstance(item, dict) else None
        if not isinstance(original, str) or not original.strip():
            raise ValueError("Missing/non-string gt for {}.".format(video_id))
        variants = [original]
        if augmentation is not None:
            entry = augmentation.get(video_id)
            if isinstance(entry, list):
                augmented = entry
            elif isinstance(entry, dict):
                # Do not fall back to an unrelated cap_1 if the query differs.
                matches = [cap for cap in entry.values()
                           if isinstance(cap, dict) and cap.get("original") == original]
                if len(matches) != 1:
                    raise ValueError(
                        "{}: expected exactly one caption with original == gt, found {}."
                        .format(video_id, len(matches)))
                augmented = matches[0].get("augment")
            else:
                raise ValueError("Missing augmentation for {}.".format(video_id))
            if (not isinstance(augmented, list) or len(augmented) < fqs_k
                    or any(not isinstance(text, str) or not text.strip()
                           for text in augmented[:fqs_k])):
                raise ValueError("{}: need at least {} nonempty augmented strings."
                                 .format(video_id, fqs_k))
            variants.extend(augmented[:fqs_k])
        video_ids.append(video_id)
        queries.append(variants)
    return video_ids, queries


class Aggregator:
    """MUSE's four strategies; input shape is (variants, queries, videos)."""

    def __init__(self, strategy=1):
        if strategy not in (1, 2, 3, 4):
            raise ValueError("aggregation_strategy must be 1, 2, 3 or 4.")
        self.strategy = strategy

    def aggregate(self, sim_matrices):
        scores = np.asarray(sim_matrices)
        if scores.ndim != 3 or any(size == 0 for size in scores.shape):
            raise ValueError("Expected nonempty (variants, queries, videos) scores.")
        if not np.isfinite(scores).all():
            raise ValueError("Similarity scores contain NaN or infinity.")
        if self.strategy == 2:
            return scores.mean(axis=0)
        if self.strategy == 4:
            return scores.max(axis=0)
        result = np.zeros(scores.shape[1:], dtype=np.float64)
        for index, matrix in enumerate(scores):
            if self.strategy == 1:
                ranks = np.argsort(np.argsort(-matrix, axis=1), axis=1)
                weight = 1.0 if index == 0 else 0.5 / index
                result += weight * (1.0 / (ranks + 2.0))
            else:
                result[np.arange(matrix.shape[0]), matrix.argmax(axis=1)] += 1
        if self.strategy == 3:
            result += 1e-4 * scores[0]
        return result


def aggregate_branch(raw_scores, n_queries, n_variants, strategy):
    """Undo query-major flattening without adding duplicate gallery videos."""
    scores = np.asarray(raw_scores)
    if scores.shape != (n_queries * n_variants, n_queries):
        raise ValueError("Unexpected score shape {}; expected ({}, {}).".format(
            scores.shape, n_queries * n_variants, n_queries))
    if not np.isfinite(scores).all():
        raise ValueError("Similarity scores contain NaN or infinity.")
    stacked = scores.reshape(n_queries, n_variants, n_queries).transpose(1, 0, 2)
    if n_variants == 1:
        return stacked[0]
    return Aggregator(strategy).aggregate(stacked)
