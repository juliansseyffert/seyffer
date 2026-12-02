# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
"""Toy end-to-end run on synthetic vectors: share a small 'database' across 10 custodians, search it as a user who may see only some
groups, check the answer with the gateway's secret key, and show that a cheating custodian is caught.

    python examples/demo.py
"""
import numpy as np

from seyffer import (PRIME, Params, Verifier, custodian_scores, decode_scores, encode, open_scores, share_database,
                     share_query, top_k)
from seyffer.encode import check_scale
from seyffer.scan import inner_products

rng = np.random.default_rng(29)
N, D, G = 500, 64, 5                      # 500 rows, 64 dimensions, 5 groups (for example departments)
params = Params(n=10, deg=2)              # 10 custodians; any 2 learn nothing; any 3 could read stored rows; 9 answers open a search
check_scale(D, 12)


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


# Synthetic "meanings": rows cluster around 8 centres; each row belongs to one group.
centres = unit(rng.normal(size=(8, D)))
X = unit(centres[rng.integers(0, 8, size=N)] + 0.5 * rng.normal(size=(N, D)))
groups = rng.integers(0, G, size=N)

# Owner: encode to field elements, share across the custodians, and keep a secret check key at the gateway.
rows = encode(X)
stores = share_database(rows, groups, G, params, rng)
verifier = Verifier(b"demo-key-change-me-0123456789", G, D, checks=2)
verifier.add_rows(0, rows, groups)

# A user who may search groups 0, 1 and 2 only.
allowed = np.array([1, 1, 1, 0, 0], dtype=np.int64)
query = unit(centres[3:4] + 0.3 * rng.normal(size=(1, D)))
qshares = share_query(encode(query)[0], allowed, params, rng)

# Each custodian answers locally; the gateway opens, checks and ranks.
answers = {j: custodian_scores(stores[j - 1], qshares[j - 1]) for j in range(1, params.n + 1)}
scores, consistent = open_scores(answers, params)
print("answers consistent:", consistent, "| gateway check accepts:", verifier.accepts(scores, encode(query)[0], allowed))

real = decode_scores(scores)
best = top_k(real, 5)
plain = np.where(allowed[groups] == 1, X @ query[0], 0.0)
print("top 5 rows from shares :", best.tolist())
print("top 5 rows in the clear:", top_k(plain, 5).tolist())
print("groups of the top 5    :", groups[best].tolist(), "(all in 0..2; other groups score zero)")
print("rows the user may not see that scored above zero:", int(((real != 0) & (allowed[groups] == 0)).sum()))

# A cheating custodian adds 1 to one of its scores before the answer is sent.
cheat = dict(answers)
cheat[4] = answers[4].copy()
cheat[4][7] = (cheat[4][7] + 1) % PRIME
bad_scores, bad_consistent = open_scores(cheat, params)
print("with one cheater -> consistent:", bad_consistent, "| gateway check accepts:",
      verifier.accepts(bad_scores, encode(query)[0], allowed))
