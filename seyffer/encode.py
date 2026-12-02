# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-point encoding of real vectors into field elements, and decoding of scores.

A unit-length vector x becomes round(x * 2^s) modulo p (negative numbers wrap to p - |.|). The inner product of an encoded
row and an encoded query is then 2^(2s) times the real inner product, which must stay below p/2 in size to decode with
the right sign; `check_scale` enforces this for unit-length vectors.
"""
import numpy as np

from .field import PRIME

DEFAULT_SCALE = 12


def check_scale(dim, scale):
    """Raise if scores of unit-length vectors could overflow the field at this scale and dimension."""
    bound = (2.0 ** scale + 0.5 * np.sqrt(dim)) ** 2
    if bound >= (PRIME - 1) / 2:
        raise ValueError(f"scale {scale} is too large for {dim} dimensions (scores could wrap around)")


def encode(X, scale=DEFAULT_SCALE):
    """Real array (any shape, entries in [-1, 1]) -> field elements."""
    X = np.asarray(X, dtype=np.float64)
    if X.size and np.abs(X).max() > 1.0 + 1e-9:
        raise ValueError("entries must lie in [-1, 1] (use unit-length vectors)")
    return np.rint(X * (2 ** scale)).astype(np.int64) % PRIME


def decode_scores(S, scale=DEFAULT_SCALE):
    """Field elements holding products of two encoded vectors -> real numbers (signed)."""
    S = np.asarray(S, dtype=np.int64)
    signed = np.where(S > PRIME // 2, S - PRIME, S).astype(np.float64)
    return signed / (2.0 ** (2 * scale))
