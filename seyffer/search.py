# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
"""Search on secret shares with no messages between custodians (the "no-talk" search).

The score of stored row i for a user is  score_i = B_i * A_i  where
    A_i = <row_i, q>      how well the row matches the query q,
    B_i = <tag_i, u>      1 if the user may see the row's group, else 0 (tag_i is the row's one-hot group, u the user's permissions).
Rows, tags, the query and the permission vector are all Shamir-shared among n custodians (polynomial degree `deg`).
Each custodian multiplies its own shares locally and sends back ONE vector. Because a product of two degree-`deg` sharings has
degree 2*deg, and the score multiplies two such products, the score is a sharing of degree 4*deg: the user's gateway opens it from
4*deg + 1 answers. Custodians never send anything to each other, so a cheating custodian has no step at which it can tamper
depending on hidden data: whatever error it adds is a function of its own shares, which are uniformly random.

Every stored row is scored on every query. Scanning only some rows (for example the nearest clusters) was tested and rejected:
it reveals what the query is about.

Costs of this choice: with n custodians and degree `deg`, n >= 4*deg + 1 are needed, any deg + 1 colluding custodians can read the
stored rows, and n - (4*deg + 1) custodians may fail or lie before an answer is lost.
"""
from dataclasses import dataclass

import numpy as np

from .field import PRIME, check_field, interpolate_at, share
from .scan import inner_products


@dataclass(frozen=True)
class Params:
    n: int      # number of custodians
    deg: int    # sharing degree; any `deg` custodians learn nothing, `deg + 1` can read stored rows

    def __post_init__(self):
        if self.deg < 1:
            raise ValueError("deg must be at least 1")
        if self.n < 4 * self.deg + 1:
            raise ValueError(f"the no-talk search needs n >= 4*deg + 1 = {4 * self.deg + 1} custodians")

    @property
    def need(self):
        return 4 * self.deg + 1

    @property
    def colluders_that_can_read(self):
        return self.deg + 1

    @property
    def may_fail(self):
        return self.n - self.need


@dataclass
class Store:
    """What one custodian holds: its shares of every row and of every row's group tag."""
    rows: np.ndarray   # N x D
    tags: np.ndarray   # N x G


@dataclass
class QueryShare:
    """What one custodian receives for one query: its shares of the query vector and of the permission vector."""
    q: np.ndarray      # D
    u: np.ndarray      # G


def share_database(rows, groups, num_groups, params, rng):
    """Owner side. rows: N x D field elements; groups[i] in [0, num_groups). Returns one Store per custodian."""
    rows = check_field(rows, "rows")
    groups = np.asarray(groups)
    if rows.ndim != 2 or groups.shape != (rows.shape[0],):
        raise ValueError("rows must be N x D and groups of length N")
    if groups.size and (groups.min() < 0 or groups.max() >= num_groups):
        raise ValueError("group out of range")
    tags = np.zeros((rows.shape[0], num_groups), dtype=np.int64)
    tags[np.arange(rows.shape[0]), groups] = 1
    R = share(rows, params.n, params.deg, rng)
    T = share(tags, params.n, params.deg, rng)
    return [Store(R[j], T[j]) for j in range(params.n)]


def share_query(q, allowed, params, rng):
    """Gateway side. q: D field elements; allowed: 0/1 per group (the groups this user may search)."""
    q, allowed = check_field(q, "query"), check_field(allowed, "allowed")
    if allowed.size and allowed.max() > 1:
        raise ValueError("allowed must be 0 or 1 per group")
    Q = share(q.reshape(1, -1), params.n, params.deg, rng)
    U = share(allowed.reshape(1, -1), params.n, params.deg, rng)
    return [QueryShare(Q[j][0], U[j][0]) for j in range(params.n)]


def custodian_scores(store, qs):
    """One custodian's answer: its share of B_i * A_i for every row. Purely local."""
    if store.rows.shape[1] != qs.q.shape[0] or store.tags.shape[1] != qs.u.shape[0]:
        raise ValueError("query does not match the stored data")
    A = inner_products(store.rows, qs.q)
    B = inner_products(store.tags, qs.u)
    return (A * B) % PRIME


def open_scores(answers, params, use=None):
    """Gateway side. answers: {server number (1..n): answer vector}. Opens from `params.need` servers (`use`, default the
    first ones present); every other answer is checked against the opened polynomial.
    Returns (scores, consistent). consistent is False if any extra answer disagrees. Raises if too few answers."""
    servers = sorted(answers)
    use = list(use) if use is not None else servers[: params.need]
    if len(use) < params.need or any(s not in answers for s in use):
        raise ValueError(f"need answers from {params.need} custodians")
    use = use[: params.need]
    scores = interpolate_at(use, [answers[s] for s in use], 0)
    others = [s for s in servers if s not in use]
    consistent = all(np.array_equal(interpolate_at(use, [answers[z] for z in use], s), answers[s]) for s in others)
    return scores, consistent


def top_k(scores_real, k):
    """Indices of the k largest real-valued scores, best first. Rows the user may not see score 0."""
    k = min(k, len(scores_real))
    idx = np.argpartition(-scores_real, k - 1)[:k]
    return idx[np.argsort(-scores_real[idx])]
