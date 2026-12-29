"""Constrained CTC Viterbi path with explicit blank states."""

import numpy as np


def token_frames(log_probs, tokens, blank):
    """Return one half-open frame span per target token, or None if impossible."""
    x = np.asarray(log_probs, dtype=np.float64)
    ids = np.asarray(tokens, dtype=np.int64)
    if x.ndim != 2 or ids.ndim != 1 or not 0 <= blank < x.shape[1]:
        raise ValueError("Invalid emissions or blank")
    if np.isnan(x).any() or np.isposinf(x).any():
        raise ValueError("Invalid log probabilities")
    if not len(ids):
        return []
    if (ids < 0).any() or (ids >= x.shape[1]).any() or (ids == blank).any():
        raise ValueError("Invalid target label")
    if len(x) < len(ids) + np.count_nonzero(ids[1:] == ids[:-1]):
        return None
    labels = np.full(len(ids) * 2 + 1, blank, dtype=np.int64)
    labels[1::2] = ids
    # A two-state advance may bypass a blank only for distinct labels.
    skip = np.zeros(len(labels), dtype=bool)
    skip[3::2] = ids[1:] != ids[:-1]
    score = np.full(len(labels), -np.inf)
    score[0] = 0.0
    jumps = np.zeros((len(x), len(labels)), dtype=np.uint8)
    for t, row in enumerate(x):
        prev = np.stack((score, np.roll(score, 1), np.roll(score, 2)))
        prev[1, 0] = -np.inf
        prev[2, ~skip] = -np.inf
        jumps[t] = prev.argmax(axis=0)
        score = prev.max(axis=0) + row[labels]
    state = len(labels) - 2 + int(np.argmax(score[-2:]))
    if not np.isfinite(score[state]):
        return None
    path = np.empty(len(x), dtype=np.int64)
    for t in reversed(range(len(x))):
        path[t] = state
        state -= int(jumps[t, state])
    left = np.searchsorted(path, np.arange(1, len(labels), 2))
    right = np.searchsorted(path, np.arange(1, len(labels), 2), side="right")
    return list(zip(left.tolist(), right.tolist()))
