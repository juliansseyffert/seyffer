# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from seyffer.field import PRIME, check_field, interpolate_at, modinv, reconstruct, share


def test_roundtrip_with_threshold_plus_one():
    rng = np.random.default_rng(1)
    secret = rng.integers(0, PRIME, size=(5, 7), dtype=np.int64)
    sh = share(secret, 10, 3, rng)
    assert np.array_equal(reconstruct([2, 5, 7, 9], [sh[1], sh[4], sh[6], sh[8]]), secret)


def test_fewer_than_threshold_plus_one_do_not_reconstruct():
    rng = np.random.default_rng(2)
    secret = rng.integers(0, PRIME, size=(50,), dtype=np.int64)
    sh = share(secret, 10, 3, rng)
    wrong = reconstruct([1, 2, 3], [sh[0], sh[1], sh[2]])   # only 3 shares of a degree-3 sharing
    assert not np.array_equal(wrong, secret)


def test_shares_are_fresh_each_time():
    rng = np.random.default_rng(3)
    s = np.array([5], dtype=np.int64)
    assert not np.array_equal(share(s, 5, 2, rng)[0], share(s, 5, 2, rng)[0])


def test_large_degree_does_not_overflow():
    rng = np.random.default_rng(4)
    secret = rng.integers(0, PRIME, size=(10,), dtype=np.int64)
    sh = share(secret, 40, 20, rng)
    assert np.array_equal(reconstruct(list(range(1, 22)), sh[:21]), secret)


def test_bad_inputs_raise_instead_of_giving_wrong_answers():
    rng = np.random.default_rng(5)
    with pytest.raises(ValueError):
        share(np.array([PRIME]), 5, 2, rng)             # not a field element
    with pytest.raises(ValueError):
        share(np.array([-1]), 5, 2, rng)
    with pytest.raises(TypeError):
        share(np.array([0.5]), 5, 2, rng)
    with pytest.raises(ValueError):
        share(np.array([1]), 2, 2, rng)                 # fewer servers than the degree needs
    with pytest.raises(ValueError):
        interpolate_at([1, 1, 2], [np.array([1])] * 3)  # repeated point
    with pytest.raises(ZeroDivisionError):
        modinv(0)
    with pytest.raises(ValueError):
        check_field(np.array([2 ** 40]))
