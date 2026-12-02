# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from seyffer import PRIME, Params, Verifier, share_database, share_query


class World:
    """A small random deployment: 10 custodians, degree 2, 120 rows of 24 numbers, 6 groups, the user may see half of them."""

    def __init__(self, seed=29, n=10, deg=2, N=120, D=24, G=6):
        self.rng = np.random.default_rng(seed)
        self.params = Params(n, deg)
        self.N, self.D, self.G = N, D, G
        self.rows = self.rng.integers(0, PRIME, size=(N, D), dtype=np.int64)
        self.groups = self.rng.integers(0, G, size=N)
        self.q = self.rng.integers(0, PRIME, size=D, dtype=np.int64)
        self.allowed = np.zeros(G, dtype=np.int64)
        self.allowed[: G // 2] = 1
        self.allowed = self.rng.permutation(self.allowed)
        self.stores = share_database(self.rows, self.groups, G, self.params, self.rng)
        self.qshares = share_query(self.q, self.allowed, self.params, self.rng)
        self.verifier = Verifier(b"test-key-0123456789abcdef", G, D, checks=2)
        self.verifier.add_rows(0, self.rows, self.groups)
        # the true scores in the clear
        A = ((self.rows * self.q[None, :]) % PRIME).sum(1) % PRIME
        self.visible = self.allowed[self.groups]          # B_i: 1 if the user may see row i
        self.expected = (A * self.visible) % PRIME


@pytest.fixture(params=[10, 9], ids=["10-servers-one-spare", "9-servers-no-spare"])
def world(request):
    """With 9 servers there is no spare answer to compare against, so only the gateway's secret check can catch a cheater."""
    return World(n=request.param)
