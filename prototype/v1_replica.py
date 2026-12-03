"""Replica of the v1 hidden-layout search, rebuilt from the project documents
(security-argument.md, notebook-15/16 results). Not the original code.

Data flow per query (n servers, sharing degree d, G groups):
  client  : shares one query vector per group (zero vector for groups the user
            may not search)                                   Q_g, degree d
  round 1 : server j computes S_j = R_j @ Q_j^T  (all G group scores per row)
                                                              degree 2d
  [check] : optional digest before degree reduction (notebook 16, part A2)
  round 2 : degree reduction by resharing, answering set of 2d+1 servers
                                                              degree d
  round 3 : server k computes s_k = sum_g T_k[:, g] * S'_k[:, g]
                                                              degree 2d
  client  : rebuilds s from 2d+1 shares, Freivalds check, retries other
            server sets if the check fails.
"""
import itertools
import numpy as np
from field import P, share, reconstruct, lagrange_at_zero, matmul_mod, mul, consistent, rand_field


def one_hot(groups, G):
    T = np.zeros((len(groups), G), dtype=np.int64)
    T[np.arange(len(groups)), groups] = 1
    return T


class Owner:
    def __init__(self, R_int, groups, G, n, d, rng):
        self.N, self.D = R_int.shape
        self.G, self.n, self.d = G, n, d
        self.xs = np.arange(1, n + 1, dtype=np.int64)
        T = one_hot(groups, G)
        self.R_sh = share(R_int, n, d, rng)          # (n, N, D)
        self.T_sh = share(T, n, d, rng)              # (n, N, G)


class ClientKey:
    """Freivalds check with preprocessing (Slalom-style), k independent checks."""

    def __init__(self, R_int, groups, G, rng, k=2):
        N = R_int.shape[0]
        self.r = rand_field(rng, (k, N))
        T = one_hot(groups, G)
        # W[c, g] = sum_{i in g} r[c, i] * R_i
        self.W = np.stack([matmul_mod(mul(T.T, self.r[c][None, :]), R_int) for c in range(k)])

    def check_v1(self, s, Qmat):
        for c in range(self.r.shape[0]):
            lhs = int(matmul_mod(self.r[c][None, :], s)[0])
            rhs = 0
            for g in range(Qmat.shape[0]):
                rhs = (rhs + int(matmul_mod(self.W[c, g][None, :], Qmat[g])[0])) % P
            if lhs != rhs:
                return False
        return True


def v1_query(owner, Qmat, key, rng, cheat=None, precheck=False, answer_set=None):
    """Run one query. Returns dict with scores, whether the first attempt was
    rejected (visible to servers as a retry), number of attempts, precheck result."""
    n, d, xs = owner.n, owner.d, owner.xs
    Q_sh = share(Qmat, n, d, rng)                                   # (n, G, D)
    S = [matmul_mod(owner.R_sh[j], Q_sh[j].T) for j in range(n)]    # (N, G), deg 2d

    pre_ok = None
    if precheck:
        c = rand_field(rng, S[0].shape)
        digests = [int(np.sum(mul(c, S[j])) % P) for j in range(n)]   # honest digests
        pre_ok = consistent([np.array(x) for x in digests], xs, 2 * d)

    A = list(answer_set) if answer_set is not None else list(range(2 * d + 1))
    lamA = lagrange_at_zero(xs[A])
    S_red = [np.zeros_like(S[0]) for _ in range(n)]
    for idx, j in enumerate(A):
        val = S[j]
        if cheat and cheat.get("stage") == "reshare" and cheat["server"] == j:
            val = val.copy()
            i, g = cheat["i"], cheat["g"]
            val[i, g] = (val[i, g] + cheat["delta"]) % P
        sub = share(val, n, d, rng)                                   # (n, N, G)
        for k in range(n):
            S_red[k] = (S_red[k] + int(lamA[idx]) * sub[k]) % P

    out = [np.sum(mul(owner.T_sh[k], S_red[k]), axis=1) % P for k in range(n)]   # deg 2d
    if cheat and cheat.get("stage") == "output":
        k = cheat["server"]
        out[k] = out[k].copy()
        out[k][cheat["i"]] = (out[k][cheat["i"]] + cheat["delta"]) % P

    attempts = 0
    for B in itertools.combinations(range(n), 2 * d + 1):
        attempts += 1
        s = reconstruct([out[k] for k in B], xs[list(B)])
        if key.check_v1(s, Qmat):
            return {"scores": s, "rejected_first": attempts > 1, "attempts": attempts,
                    "precheck_ok": pre_ok, "accepted": True}
        if attempts >= 200:
            break
    return {"scores": None, "rejected_first": True, "attempts": attempts,
            "precheck_ok": pre_ok, "accepted": False}
