# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
"""Arithmetic modulo the prime p = 2^31 - 1 and Shamir secret sharing.

Everything in Seyffer works on whole numbers modulo p. Values are numpy int64 arrays with entries in [0, p).
Inputs are checked: an out-of-range or non-integer input raises an error instead of giving a silently wrong answer.
"""
import numpy as np

PRIME = 2_147_483_647  # 2**31 - 1


def check_field(a, name="value"):
    """Return `a` as an int64 array after checking it holds integers in [0, p)."""
    a = np.asarray(a)
    if a.dtype.kind not in "iu":
        raise TypeError(f"{name} must be an integer array, got dtype {a.dtype}")
    if a.size and (int(a.min()) < 0 or int(a.max()) >= PRIME):
        raise ValueError(f"{name} has entries outside [0, p)")
    return a.astype(np.int64, copy=False)


def modinv(a):
    a = int(a) % PRIME
    if a == 0:
        raise ZeroDivisionError("0 has no inverse modulo p")
    return pow(a, PRIME - 2, PRIME)


def _check_points(points):
    points = [int(x) for x in points]
    if len(set(points)) != len(points):
        raise ValueError("evaluation points must be distinct")
    return points


def lagrange_weights(points, x=0):
    """Weights w_j with f(x) = sum_j w_j f(points[j]) for every polynomial f of degree < len(points)."""
    points = _check_points(points)
    out = []
    for j in points:
        num, den = 1, 1
        for m in points:
            if m != j:
                num = num * ((x - m) % PRIME) % PRIME
                den = den * ((j - m) % PRIME) % PRIME
        out.append(num * modinv(den) % PRIME)
    return out


def interpolate_at(points, values, x=0):
    """Value at `x` of the polynomial through (points[j], values[j]); values are int64 arrays of equal shape."""
    values = [check_field(v, "share") for v in values]
    acc = np.zeros_like(values[0])
    for wj, v in zip(lagrange_weights(points, x), values):
        acc = (acc + (v * wj) % PRIME) % PRIME
    return acc


def share(M, n, deg, rng):
    """Shamir-share every entry of M among servers 1..n with a random polynomial of degree `deg`.

    Any `deg` servers together see only uniformly random numbers; `deg + 1` can reconstruct.
    Returns a list of n arrays; entry j-1 is server j's share. Server points are 1..n (never 0, which would be the secret).
    """
    M = check_field(M, "secret")
    if deg < 1:
        raise ValueError("deg must be at least 1")
    if not (deg < n < PRIME):
        raise ValueError("need deg < n < p")
    coef = [rng.integers(0, PRIME, size=M.shape, dtype=np.int64) for _ in range(deg)]
    out = []
    for j in range(1, n + 1):
        acc = M.copy()
        for k, c in enumerate(coef, start=1):
            acc = (acc + (c * pow(j, k, PRIME)) % PRIME) % PRIME
        out.append(acc)
    return out


def reconstruct(points, values):
    """Secret (the polynomial's value at 0) from shares at the given server points."""
    return interpolate_at(points, values, 0)
