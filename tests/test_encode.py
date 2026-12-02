# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from seyffer import decode_scores, encode
from seyffer.encode import check_scale
from seyffer.scan import inner_products


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_scores_match_real_inner_products():
    rng = np.random.default_rng(1)
    X, q = unit(rng.normal(size=(300, 768))), unit(rng.normal(size=(1, 768)))
    got = decode_scores(inner_products(encode(X), encode(q)[0]))
    assert np.abs(got - (X @ q[0])).max() < 2e-3


def test_top10_agrees_with_floating_point_search():
    rng = np.random.default_rng(2)
    centres = unit(rng.normal(size=(8, 128)))
    X = unit(centres[rng.integers(0, 8, size=2000)] + 0.6 * rng.normal(size=(2000, 128)))
    Q = unit(centres[rng.integers(0, 8, size=40)] + 0.6 * rng.normal(size=(40, 128)))
    agree = []
    for q in Q:
        real = set(np.argsort(-(X @ q))[:10])
        enc = set(np.argsort(-decode_scores(inner_products(encode(X), encode(q[None])[0])))[:10])
        agree.append(len(real & enc) / 10)
    assert np.mean(agree) >= 0.97


def test_negative_scores_keep_their_sign():
    a, b = np.array([[0.5, 0.5]]), np.array([[0.5, -0.9]])
    assert decode_scores(inner_products(encode(a), encode(b)[0]))[0] == pytest.approx(-0.2, abs=1e-2)


def test_overflow_guard():
    check_scale(768, 12)
    with pytest.raises(ValueError):
        check_scale(768, 16)
    with pytest.raises(ValueError):
        encode(np.array([2.0]))
