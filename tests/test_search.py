# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from seyffer import Params, custodian_scores, open_scores


def answers_of(world, servers=None):
    servers = servers or range(1, world.params.n + 1)
    return {j: custodian_scores(world.stores[j - 1], world.qshares[j - 1]) for j in servers}


def test_scores_are_exact_and_rows_not_permitted_score_zero(world):
    scores, consistent = open_scores(answers_of(world), world.params)
    assert consistent
    assert np.array_equal(scores, world.expected)
    assert np.all(scores[world.visible == 0] == 0)
    assert world.visible.sum() > 0 and (world.visible == 0).sum() > 0


def test_opens_from_any_sufficient_set_of_servers(world):
    p = world.params
    chosen = [9, 2, 6, 4, 7, 1, 5, 3, 8][: p.need]           # the 9 servers needed, in any order
    scores, _ = open_scores(answers_of(world, chosen), p)
    assert np.array_equal(scores, world.expected)


def test_too_few_answers_raise(world):
    with pytest.raises(ValueError):
        open_scores(answers_of(world, range(1, world.params.need)), world.params)


def test_parameters_enforce_the_server_count():
    assert Params(10, 2).need == 9 and Params(10, 2).may_fail == 1 and Params(10, 2).colluders_that_can_read == 3
    assert Params(9, 2).may_fail == 0 and Params(7, 1).may_fail == 2
    with pytest.raises(ValueError):
        Params(8, 2)                                          # 2*deg+1 servers would silently give wrong scores
    with pytest.raises(ValueError):
        Params(5, 0)


def test_a_lying_extra_server_is_flagged(world):
    if world.params.may_fail == 0:
        pytest.skip("no spare server in this deployment")
    ans = answers_of(world)
    last = world.params.n
    ans[last] = (ans[last] + 1) % (2 ** 31 - 1)
    _, consistent = open_scores(ans, world.params)
    assert not consistent


def test_one_server_alone_does_not_hold_the_scores(world):
    one = custodian_scores(world.stores[0], world.qshares[0])
    assert not np.array_equal(one, world.expected)


def test_changing_the_permission_changes_the_scores(world):
    from seyffer import share_query
    other = 1 - world.allowed
    qs = share_query(world.q, other, world.params, world.rng)
    ans = {j: custodian_scores(world.stores[j - 1], qs[j - 1]) for j in range(1, world.params.n + 1)}
    scores, _ = open_scores(ans, world.params)
    assert np.all(scores[world.visible == 1] == 0)
