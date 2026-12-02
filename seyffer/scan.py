# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
"""Exact inner products modulo p = 2^31 - 1 with floating-point matrix products.

Each entry is split into a high and a low 16-bit part, so every partial product and sum stays below 2^53 and float64
matrix multiplication is exact. Since 2^32 = 2 modulo 2^31 - 1, the parts recombine as 2*hh + 65536*mid + ll.
Valid for up to 2^20 columns (checked).
"""
import numpy as np

from .field import PRIME, check_field

MAX_DIM = 1 << 20


def matmul_mod(X, Y):
    """(m x k) @ (k x c) modulo p, exact."""
    X, Y = check_field(X, "X"), check_field(Y, "Y")
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[0]:
        raise ValueError("shapes do not match")
    if X.shape[1] > MAX_DIM:
        raise ValueError("inner dimension too large for exact float64 arithmetic")
    Xh, Xl = (X >> 16).astype(np.float64), (X & 0xFFFF).astype(np.float64)
    Yh, Yl = (Y >> 16).astype(np.float64), (Y & 0xFFFF).astype(np.float64)
    hh = (Xh @ Yh).astype(np.int64)
    mid = (Xh @ Yl + Xl @ Yh).astype(np.int64)
    ll = (Xl @ Yl).astype(np.int64)
    return (2 * (hh % PRIME) + (mid % PRIME) * 65536 + ll) % PRIME


def inner_products(rows, vec):
    """Inner product of every row of `rows` (m x k) with the vector `vec` (k,), modulo p. Returns shape (m,)."""
    vec = check_field(vec, "vector")
    return matmul_mod(rows, vec.reshape(-1, 1))[:, 0]
