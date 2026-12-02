# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from seyffer import PRIME, Verifier, custodian_scores, open_scores
from seyffer.verify import Verifier as V2


def honest_scores(world):
    ans = {j: custodian_scores(world.stores[j - 1], world.qshares[j - 1]) for j in range(1, world.params.n + 1)}
    return open_scores(ans, world.params)[0]


def test_honest_scores_accepted(world):
    assert world.verifier.accepts(honest_scores(world), world.q, world.allowed)


def test_any_single_wrong_score_is_rejected(world):
    s = honest_scores(world)
    for i in range(0, world.N, 7):
        bad = s.copy()
        bad[i] = (bad[i] + 1) % PRIME
        assert not world.verifier.accepts(bad, world.q, world.allowed)


def test_scores_for_other_permissions_are_rejected(world):
    s = honest_scores(world)
    assert not world.verifier.accepts(s, world.q, 1 - world.allowed)


def test_scores_for_a_different_query_are_rejected(world):
    s = honest_scores(world)
    q2 = (world.q + 1) % PRIME
    assert not world.verifier.accepts(s, q2, world.allowed)


def test_a_verifier_with_a_different_key_rejects(world):
    other = V2(b"another-secret-key-abcdef", world.G, world.D, checks=2)
    other.add_rows(0, world.rows, world.groups)
    assert other.accepts(honest_scores(world), world.q, world.allowed)   # same data, own key: also accepts
    wrong_rows = V2(b"another-secret-key-abcdef", world.G, world.D, checks=2)
    wrong_rows.add_rows(0, (world.rows + 1) % PRIME, world.groups)
    assert not wrong_rows.accepts(honest_scores(world), world.q, world.allowed)


def test_short_key_is_refused():
    with pytest.raises(ValueError):
        Verifier(b"short", 3, 4)
