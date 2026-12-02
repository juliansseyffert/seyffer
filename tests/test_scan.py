# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from seyffer.field import PRIME
from seyffer.scan import inner_products, matmul_mod


def reference(X, y):
    return ((X * y[None, :]) % PRIME).sum(1) % PRIME     # integers only, exact


@pytest.mark.parametrize("dim", [1, 24, 768, 4096])
def test_inner_products_exact(dim):
    rng = np.random.default_rng(dim)
    X = rng.integers(0, PRIME, size=(200, dim), dtype=np.int64)
    y = rng.integers(0, PRIME, size=dim, dtype=np.int64)
    assert np.array_equal(inner_products(X, y), reference(X, y))


def test_extreme_values_exact():
    dim = 768
    X = np.full((10, dim), PRIME - 1, dtype=np.int64)
    y = np.full(dim, PRIME - 1, dtype=np.int64)
    assert np.array_equal(inner_products(X, y), reference(X, y))
    assert np.array_equal(inner_products(np.zeros((3, dim), dtype=np.int64), y), np.zeros(3, dtype=np.int64))


def test_matmul_matches_integer_product():
    rng = np.random.default_rng(7)
    X = rng.integers(0, PRIME, size=(30, 50), dtype=np.int64)
    Y = rng.integers(0, PRIME, size=(50, 9), dtype=np.int64)
    ref = np.zeros((30, 9), dtype=np.int64)
    for k in range(50):
        ref = (ref + (X[:, [k]] * Y[[k], :]) % PRIME) % PRIME
    assert np.array_equal(matmul_mod(X, Y), ref)


def test_out_of_range_input_is_rejected():
    with pytest.raises(ValueError):
        inner_products(np.full((2, 3), PRIME, dtype=np.int64), np.zeros(3, dtype=np.int64))
