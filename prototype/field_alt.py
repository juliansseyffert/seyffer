"""Second, independently written implementation of the node-side maths
(N-version programming). Same results, different algorithm, so a bug in one
implementation does not sit on every node.

Primary (field.py): both operands split into two 16-bit pieces, four float64 products.
This one: only the stored matrix is split, into three 11-bit pieces; the query
stays whole. Each piece product is below 2^11 * 2^31 = 2^42, a 768-term sum
below 2^52, so float64 stays exact. Three products, recombined with 2^11 and 2^22.
"""
import numpy as np

PRIME = 2147483647
M11 = (1 << 11) - 1


def _validate(X, label):
    X = np.asarray(X)
    if X.dtype.kind not in "iu" or (X.size and (int(X.min()) < 0 or int(X.max()) >= PRIME)):
        raise ValueError(f"{label}: entries must be integers in [0, p)")
    return X.astype(np.int64, copy=False)


def matmul_mod_alt(A, B):
    A = _validate(A, "stored"); B = _validate(B, "query")
    if A.shape[-1] >= (1 << 10) * 2:
        raise ValueError("inner dimension too large for exact 11-bit pieces")
    Bf = B.astype(np.float64)
    acc = np.zeros(A.shape[:-1] + B.shape[1:], dtype=np.int64)
    for k, shift in enumerate((0, 11, 22)):
        piece = ((A >> shift) & (M11 if shift < 22 else (1 << 9) - 1)).astype(np.float64)
        part = (piece @ Bf).astype(np.int64) % PRIME
        acc = (acc + part * pow(2, shift, PRIME)) % PRIME
    return acc


def ni_server_alt(R_share, T_share, q_share, u_share):
    """What one v2-NI node computes, written independently of v2_search.py."""
    A = matmul_mod_alt(R_share, q_share)
    B = matmul_mod_alt(T_share, u_share)
    return (A * B) % PRIME
