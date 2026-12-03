"""Seyffer v2 search: one query vector plus a hidden access bit per row.

score_i = B_i * A_i,  A_i = <row_i, q>,  B_i = <tag_i, u>  (1 if the user may
search row i's group, else 0). u is the user's group-permission vector,
secret-shared like everything else, so servers learn neither the layout nor
the permissions. Compared with v1 this computes N*(D+G) products per query
instead of N*D*G.

Two variants:
  NI  (no interaction): each server multiplies locally (degree 4d) and sends
      one vector to the client. Servers never talk to each other.
      Needs n >= 4d + 1.  Privacy against d malicious servers follows directly
      from Shamir hiding: their whole view is shares, so anything they do is a
      function of data-independent values.
  MAC (checked resharing): A and B are reduced to degree d by resharing, with
      every value also computed under secret MAC keys r (SPDZ-wise Shamir,
      Chida et al. CRYPTO 2018). Before any output is released, the servers
      check a random combination of the MACs; any tampering fails the check
      with probability >= 1 - 1/p per key, whatever the hidden data is.
      Needs n >= 2d + 1 (same thresholds as v1).
The client keeps the Freivalds key from v1 for result integrity.
"""
import numpy as np
from field import P, share, reconstruct, lagrange_at_zero, matmul_mod, mul, rand_field, decode_order
from v1_replica import one_hot


def matmul_rows(A, b, chunk=20000):
    """matmul_mod over row chunks to bound memory."""
    if A.shape[0] <= chunk:
        return matmul_mod(A, b)
    return np.concatenate([matmul_mod(A[s:s + chunk], b) for s in range(0, A.shape[0], chunk)])


class OwnerV2:
    def __init__(self, R_int, groups, G, n, d, rng, mac_keys=0):
        self.N, self.D = R_int.shape
        self.G, self.n, self.d, self.K = G, n, d, mac_keys
        self.xs = np.arange(1, n + 1, dtype=np.int64)
        T = one_hot(groups, G)
        self.R_sh = share(R_int, n, d, rng)
        self.T_sh = share(T, n, d, rng)
        if mac_keys:
            rmac = rand_field(rng, mac_keys)           # owner deletes rmac after setup
            self._rmac_for_tests_only = rmac
            self.r_sh = share(rmac, n, d, rng)         # (n, K)
            self.rR_sh = [share(mul(int(rmac[c]), R_int), n, d, rng) for c in range(mac_keys)]
            self.rT_sh = [share(mul(int(rmac[c]), T), n, d, rng) for c in range(mac_keys)]


def check_v2(key, s, q_int, allowed):
    for c in range(key.r.shape[0]):
        lhs = int(matmul_mod(key.r[c][None, :], s)[0])
        Wsum = np.zeros(key.W.shape[2], dtype=np.int64)
        for g in np.flatnonzero(allowed):
            Wsum = (Wsum + key.W[c, g]) % P
        rhs = int(matmul_mod(Wsum[None, :], q_int)[0])
        if lhs != rhs:
            return False
    return True


def client_decode(out, xs, degree, key, q_int, allowed, max_attempts=300, order=None):
    n = len(out)
    attempts = 0
    combos = order if order is not None else decode_order(n, degree + 1)
    for B in combos:
        attempts += 1
        s = reconstruct([out[k] for k in B], xs[list(B)])
        if check_v2(key, s, q_int, allowed):
            return s, attempts, list(B)
        if attempts >= max_attempts:
            break
    return None, attempts, None


def rerandomise(out, n, degree, xs, rng):
    """Add a fresh random sharing of zero of the output degree before the
    client sees the answers, so the opened polynomial reveals only its value at
    zero (standard before opening an MPC output). Prototype: a dealer makes the
    zero sharing. Deployment: each server derives its part locally from
    pseudo-random secret sharing set up once (Cramer, Damgard, Ishai 2005),
    e.g. sum_j x^j * r_j(x) over PRSS-shared random r_j; to be confirmed by a
    cryptographer."""
    z = share(np.zeros_like(out[0]), n, degree, rng, xs=xs, zero_constant=True)
    return [(o + z[k]) % P for k, o in enumerate(out)]


# ---------------------------------------------------------------- NI variant
def v2_ni_query(owner, q_int, allowed, key, rng, cheat=None):
    n, d, xs = owner.n, owner.d, owner.xs
    if n < 4 * d + 1:
        raise ValueError("NI variant needs n >= 4d + 1")
    q_sh = share(q_int, n, d, rng, xs=xs)
    u_sh = share(allowed.astype(np.int64), n, d, rng, xs=xs)
    out = []
    for k in range(n):
        A = matmul_rows(owner.R_sh[k], q_sh[k])
        B = matmul_mod(owner.T_sh[k], u_sh[k])
        if cheat and k in cheat["servers"]:
            i = cheat["i"]
            if cheat["kind"] == "add_output":
                pass  # applied below
            elif cheat["kind"] == "scale_A":
                A = A.copy(); A[i] = mul(A[i], cheat["c"])
            elif cheat["kind"] == "force_B_one":
                B = B.copy(); B[i] = 1
            elif cheat["kind"] == "zero_row":
                A = A.copy(); A[i] = 0
        s = mul(A, B)
        if cheat and k in cheat["servers"] and cheat["kind"] == "add_output":
            s = s.copy(); s[cheat["i"]] = (s[cheat["i"]] + cheat["delta"]) % P
        out.append(s)
    out = rerandomise(out, n, 4 * d, xs, rng)
    s, attempts, used = client_decode(out, xs, 4 * d, key, q_int, allowed)
    return {"scores": s, "accepted": s is not None, "rejected_first": attempts > 1,
            "attempts": attempts, "used": used}


# --------------------------------------------------------------- MAC variant
def _reshare(vals, A_set, n, d, xs, rng, tamper=None):
    """Degree reduction: servers in A_set reshare their degree-2d values.
    vals[j] is an array; tamper(j, val) may return a modified value."""
    lam = lagrange_at_zero(xs[A_set])
    red = [np.zeros_like(vals[0]) for _ in range(n)]
    for idx, j in enumerate(A_set):
        v = vals[j]
        if tamper is not None:
            v = tamper(j, v)
        sub = share(v, n, d, rng, xs=xs)
        for k in range(n):
            red[k] = (red[k] + int(lam[idx]) * sub[k]) % P
    return red


def v2_mac_query(owner, q_int, allowed, key, rng, cheat=None, use_mac=True, answer_set=None, output_tamper=None):
    """cheat: {"servers": [...], "i": row, "delta": int, "mac_delta": optional list per key}
    adds delta to A[i] (and mac_delta[c] to rA_c[i]) in the reshare of each cheating server."""
    n, d, xs, K = owner.n, owner.d, owner.xs, owner.K
    q_sh = share(q_int, n, d, rng, xs=xs)
    u_sh = share(allowed.astype(np.int64), n, d, rng, xs=xs)
    A_set = list(answer_set) if answer_set is not None else list(range(2 * d + 1))

    # round 1 (local, degree 2d). Packed rows: [A, B, rA_0..rA_K-1, rB_0..rB_K-1]
    vals = []
    for k in range(n):
        A = matmul_rows(owner.R_sh[k], q_sh[k])
        B = matmul_mod(owner.T_sh[k], u_sh[k])
        rows = [A, B]
        if use_mac:
            rows += [matmul_rows(owner.rR_sh[c][k], q_sh[k]) for c in range(K)]
            rows += [matmul_mod(owner.rT_sh[c][k], u_sh[k]) for c in range(K)]
        vals.append(np.stack(rows))

    def tamper(j, v):
        if cheat and j in cheat["servers"]:
            v = v.copy(); i = cheat["i"]
            v[0, i] = (v[0, i] + cheat["delta"]) % P
            if use_mac and cheat.get("mac_delta") is not None:
                for c in range(K):
                    v[2 + c, i] = (v[2 + c, i] + cheat["mac_delta"][c]) % P
        return v

    red = _reshare(vals, A_set, n, d, xs, rng, tamper)        # degree d

    mac_ok = True
    if use_mac:
        N = red[0].shape[1]
        for c in range(K):
            alpha = rand_field(rng, N); beta = rand_field(rng, N)   # drawn after round 2
            v = []
            for k in range(n):
                lin = (int(matmul_mod(alpha[None, :], red[k][0])[0]) + int(matmul_mod(beta[None, :], red[k][1])[0])) % P
                macsum = (int(matmul_mod(alpha[None, :], red[k][2 + c])[0]) +
                          int(matmul_mod(beta[None, :], red[k][2 + K + c])[0])) % P
                v.append(np.array([(macsum - int(owner.r_sh[k][c]) * lin) % P], dtype=np.int64))  # degree 2d
            v_red = _reshare(v, A_set, n, d, xs, rng)                   # degree d
            rho = share(rand_field(rng, 1), n, d, rng, xs=xs)                  # fresh random mask, degree d
            opened = reconstruct([mul(v_red[k], rho[k]) for k in A_set], xs[A_set])   # degree 2d, open
            if int(opened[0]) != 0:
                mac_ok = False
                failed = {"key": c, "opened": int(opened[0]), "alpha": alpha, "A_set": A_set}
                break
    if not mac_ok:
        return {"scores": None, "accepted": False, "aborted_by_mac": True, "rejected_first": True, "attempts": 0,
                "failed_check": failed}

    out = [mul(red[k][0], red[k][1]) for k in range(n)]           # degree 2d
    out = rerandomise(out, n, 2 * d, xs, rng)
    if output_tamper is not None:
        out = [output_tamper(k, o) for k, o in enumerate(out)]
    s, attempts, used = client_decode(out, xs, 2 * d, key, q_int, allowed)
    return {"scores": s, "accepted": s is not None, "aborted_by_mac": False,
            "rejected_first": attempts > 1 or s is None, "attempts": attempts, "used": used, "out": out}
