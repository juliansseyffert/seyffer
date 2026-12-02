# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
"""Private fetch: get a stored payload without the custodians learning WHICH one.

The payloads (for example documents already encrypted by their owner) are stored in full at every custodian. The client hides
which row it wants by sending Shamir shares of a two-coordinate one-hot index (row = a * n2 + b). Up to `deg` colluding
custodians see only random numbers. No degree reduction is needed because the payloads are not secret from the custodians:
step 1 is linear in the shares (degree deg), step 2 multiplies two shared vectors (degree 2*deg); the client opens from
2*deg + 1 answers and checks the rest. Timing and volume are not hidden.
"""
import numpy as np

from .field import PRIME, check_field, interpolate_at, share
from .scan import matmul_mod


def make_cube(N):
    n1 = int(np.ceil(np.sqrt(N)))
    n2 = int(np.ceil(N / n1))
    return n1, n2


def to_cube(payloads):
    """payloads: N x L field elements -> (n1 x (n2*L) matrix, n1, n2), zero-padded."""
    payloads = check_field(payloads, "payloads")
    N, L = payloads.shape
    n1, n2 = make_cube(N)
    padded = np.zeros((n1 * n2, L), dtype=np.int64)
    padded[:N] = payloads
    return padded.reshape(n1, n2 * L), n1, n2


def client_query(idx, n1, n2, n, deg, rng):
    """Shares of the one-hot coordinates for the row ids `idx`. Returns (list of Ea shares, list of Eb shares), one per custodian."""
    idx = np.asarray(idx)
    if idx.size and (idx.min() < 0 or idx.max() >= n1 * n2):
        raise ValueError("row id out of range")
    m = len(idx)
    a, b = idx // n2, idx % n2
    Ea = np.zeros((m, n1), dtype=np.int64)
    Ea[np.arange(m), a] = 1
    Eb = np.zeros((m, n2), dtype=np.int64)
    Eb[np.arange(m), b] = 1
    return share(Ea, n, deg, rng), share(Eb, n, deg, rng)


def server_answer(cube, Ea_j, Eb_j, n2, L):
    """One custodian's answer share (m x L) from its shares of the two one-hot vectors."""
    U = matmul_mod(Ea_j, cube)                     # m x (n2*L)
    m = U.shape[0]
    U = U.reshape(m, n2, L)
    return ((Eb_j[:, :, None] * U) % PRIME).sum(1) % PRIME


def client_open(answers, deg, n):
    """answers: {server 1..n: answer}. Opens from 2*deg + 1 and checks the others. Returns (payloads, consistent)."""
    use = list(range(1, 2 * deg + 2))
    out = interpolate_at(use, [answers[z] for z in use], 0)
    ok = all(np.array_equal(interpolate_at(use, [answers[z] for z in use], j), answers[j])
             for j in range(1, n + 1) if j not in use)
    return out, ok
