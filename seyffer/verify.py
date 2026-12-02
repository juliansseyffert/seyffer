# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
"""The gateway's secret check on the opened scores (a Freivalds-style check; the technique is not ours, see Slalom,
arXiv 1806.03287).

Scores have the form  s_i = sum_g T_ig <A_i, Q_g>  where T_ig is 1 if row i is in group g and Q_g = u_g * q.
For a secret vector r that never leaves the gateway:  r . s = sum_g <W_g, Q_g>  with  W_g = sum over rows i of group g of r_i A_i.
The gateway keeps W (G x D numbers per check) and the key that generates r. A wrong score vector passes only if the error
is orthogonal to r: probability 1/p per check, whatever the custodians know or do, because they never see r or W.
Use at least two checks (probability about 2^-62).
"""
import hashlib

import numpy as np

from .field import PRIME, check_field


def _prf(key, label, n):
    raw = hashlib.shake_256(key + label).digest(8 * n)
    return (np.frombuffer(raw, dtype=np.uint64) % np.uint64(PRIME)).astype(np.int64)


class Verifier:
    def __init__(self, key: bytes, num_groups, dim, checks=2):
        if len(key) < 16:
            raise ValueError("key must be at least 16 bytes of secret randomness")
        self.key, self.G, self.dim, self.checks = key, num_groups, dim, checks
        self.W = np.zeros((checks, num_groups, dim), dtype=np.int64)
        self.n_rows = 0

    def _r(self, j, n):
        return _prf(self.key, b"r%d" % j, n)

    def add_rows(self, first_id, rows, groups):
        """rows: m x D field values (the plain encoded rows), groups: group of each row; ids are first_id, first_id + 1, ..."""
        rows, groups = check_field(rows, "rows"), np.asarray(groups)
        m = rows.shape[0]
        for j in range(self.checks):
            r = self._r(j, first_id + m)[first_id:]
            for g in np.unique(groups):
                sel = groups == g
                self.W[j, g] = (self.W[j, g] + ((r[sel][:, None] * rows[sel]) % PRIME).sum(0)) % PRIME
        self.n_rows = max(self.n_rows, first_id + m)

    def accepts(self, scores, q, allowed):
        """True if `scores` (field elements, one per row id 0..len-1) are consistent with query q and permissions `allowed`."""
        scores, q, allowed = check_field(scores, "scores"), check_field(q, "query"), check_field(allowed, "allowed")
        Qfield = (allowed[:, None] * q[None, :]) % PRIME
        n = len(scores)
        for j in range(self.checks):
            r = self._r(j, n)
            lhs = int(((r * scores) % PRIME).sum() % PRIME)
            rhs = int(((self.W[j] * Qfield) % PRIME).sum() % PRIME)
            if lhs != rhs:
                return False
        return True
