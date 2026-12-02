# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
"""A cheating custodian must not be able to learn the hidden layout from the gateway's reaction.

The first design of this project (not included here) multiplied by hidden group tags AFTER a cheater could still tamper, so an
error survived only for rows in the tested group; the gateway's check then failed only in that case, and the retry revealed the
layout. In the no-talk search every error is a function of the cheater's own shares, so it is rejected whether or not the row
is permitted. These tests check that the gateway's reaction is the same in both cases, for several kinds of cheating.
"""
import numpy as np
import pytest

from seyffer import PRIME, custodian_scores, open_scores
from seyffer.scan import inner_products

TRIALS = 40


def answers(world, cheat):
    """cheat: {server: (kind, row)}. Returns the answer vector of every custodian, with the cheaters' tampering applied."""
    out = {}
    for j in range(1, world.params.n + 1):
        st, qs = world.stores[j - 1], world.qshares[j - 1]
        rows = st.rows
        if j in cheat and cheat[j][0] == "stored":
            rows = rows.copy()
            rows[cheat[j][1], 0] = (rows[cheat[j][1], 0] + 1) % PRIME
        A = inner_products(rows, qs.q)
        B = inner_products(st.tags, qs.u)
        if j in cheat and cheat[j][0] == "pre_A":
            A = A.copy(); A[cheat[j][1]] = (A[cheat[j][1]] + 1) % PRIME
        if j in cheat and cheat[j][0] == "pre_B":
            B = B.copy(); B[cheat[j][1]] = (B[cheat[j][1]] + 1) % PRIME
        S = (A * B) % PRIME
        if j in cheat and cheat[j][0] == "final":
            S = S.copy(); S[cheat[j][1]] = (S[cheat[j][1]] + 1) % PRIME
        out[j] = S
    return out


def gateway_rejects(world, cheat):
    scores, consistent = open_scores(answers(world, cheat), world.params, use=list(range(1, world.params.need + 1)))
    return (not consistent) or (not world.verifier.accepts(scores, world.q, world.allowed))


@pytest.mark.parametrize("kind", ["pre_A", "pre_B", "final", "stored"])
def test_single_cheater_is_rejected_whatever_the_hidden_bit(world, kind):
    rng = np.random.default_rng(11)
    permitted = np.where(world.visible == 1)[0]
    denied = np.where(world.visible == 0)[0]
    rejected = {1: 0, 0: 0}
    for t in range(TRIALS):
        bit = t % 2
        row = int(rng.choice(permitted if bit else denied))
        server = int(rng.integers(1, world.params.need + 1))     # the cheater is one of the servers used to open
        rejected[bit] += int(gateway_rejects(world, {server: (kind, row)}))
    assert rejected[1] == TRIALS // 2 and rejected[0] == TRIALS // 2   # always rejected, in both cases: no information


def test_a_coalition_of_deg_cheaters_is_rejected_in_both_cases(world):
    rng = np.random.default_rng(12)
    permitted = np.where(world.visible == 1)[0]
    denied = np.where(world.visible == 0)[0]
    for bit, pool in ((1, permitted), (0, denied)):
        for _ in range(TRIALS // 2):
            row = int(rng.choice(pool))
            who = [int(x) for x in rng.choice(np.arange(1, world.params.need + 1), size=world.params.deg, replace=False)]
            cheat = {who[0]: ("pre_A", row), who[1]: ("pre_B", row)}
            assert gateway_rejects(world, cheat)


def test_honest_run_is_accepted(world):
    assert not gateway_rejects(world, {})
