# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
import numpy as np

from seyffer import PRIME
from seyffer.fetch import client_open, client_query, server_answer, to_cube


def test_private_fetch_returns_the_requested_payloads():
    rng = np.random.default_rng(5)
    N, L, n, deg = 250, 6, 7, 2
    payloads = rng.integers(0, PRIME, size=(N, L), dtype=np.int64)
    cube, n1, n2 = to_cube(payloads)
    idx = np.array([0, 17, 249, 100])
    Ea, Eb = client_query(idx, n1, n2, n, deg, rng)
    answers = {j: server_answer(cube, Ea[j - 1], Eb[j - 1], n2, L) for j in range(1, n + 1)}
    got, ok = client_open(answers, deg, n)
    assert ok
    assert np.array_equal(got, payloads[idx])


def test_a_lying_custodian_is_detected():
    rng = np.random.default_rng(6)
    N, L, n, deg = 100, 4, 7, 2
    payloads = rng.integers(0, PRIME, size=(N, L), dtype=np.int64)
    cube, n1, n2 = to_cube(payloads)
    Ea, Eb = client_query([42], n1, n2, n, deg, rng)
    answers = {j: server_answer(cube, Ea[j - 1], Eb[j - 1], n2, L) for j in range(1, n + 1)}
    answers[7] = (answers[7] + 1) % PRIME
    assert not client_open(answers, deg, n)[1]
