"""Per-server compute time and per-query traffic: v1 replica vs v2 NI vs v2 MAC.

Timing uses one server's shares (uniform random field elements of the real
shapes), because every server does the same work in parallel; timing does not
depend on the values, so the MAC copies reuse the same stored matrix object.
Two storage modes: int64 (split into pieces at every query) and pre-split
(split once at upload, 2x memory). Network traffic is counted from the
protocol (4 bytes per field element), not measured.
Machine: this workspace (2 CPU cores, 7 GB). Median of 3 runs.
"""
import json
import time
import numpy as np
from field import P, share, matmul_mod, mul, rand_field, PreSplit
from v2_search import matmul_rows

rng = np.random.default_rng(5)
D, G, n = 768, 20, 10


def med(fn, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


# exactness check of the pre-split path
A = rand_field(rng, (3000, D)); b = rand_field(rng, D); B2 = rand_field(rng, (D, G))
ps = PreSplit(A)
assert np.array_equal(ps.matmul(b), matmul_mod(A, b))
assert np.array_equal(ps.matmul(B2), matmul_mod(A, B2))
print("pre-split exact: ok")

rows = []
for N in [10_000, 100_000]:
    T = rand_field(rng, (N, G))
    Qm = rand_field(rng, (G, D)); q = rand_field(rng, D); u = rand_field(rng, G)
    S_red = rand_field(rng, (N, G))
    times = {}
    for mode in ["int64", "presplit"]:
        R = rand_field(rng, (N, D))
        Rm = PreSplit(R) if mode == "presplit" else R
        if mode == "presplit":
            del R
        mm = (lambda M, x: M.matmul(x)) if mode == "presplit" else (lambda M, x: matmul_rows(M, x))

        def v1_server():
            S = mm(Rm, Qm.T)                                  # round 1: all G group scores
            share(S, n, 3, rng)                               # its reshare (d = 3)
            np.sum(mul(T, S_red), axis=1) % P                 # round 3

        def v2_ni_server():
            A_ = mm(Rm, q); B_ = matmul_mod(T, u); mul(A_, B_)

        def v2_mac_server(K):
            A_ = mm(Rm, q); B_ = matmul_mod(T, u)
            rA = [mm(Rm, q) for _ in range(K)]               # same cost as the MAC copies
            rB = [matmul_mod(T, u) for _ in range(K)]
            share(np.stack([A_, B_] + rA + rB), n, 3, rng)   # its reshare (d = 3)
            a = rand_field(rng, N)
            for c in range(K):
                matmul_mod(a[None, :], A_); matmul_mod(a[None, :], rA[c])
            mul(A_, B_)                                       # round 3

        times[mode] = {"v1": round(med(v1_server), 3), "v2_ni": round(med(v2_ni_server), 3),
                       "v2_mac_K1": round(med(lambda: v2_mac_server(1)), 3),
                       "v2_mac_K2": round(med(lambda: v2_mac_server(2)), 3)}
        del Rm
    traffic = {}
    for name, d, s2s_rows, out_deg in [("v1", 3, G, 6), ("v2_mac_K1", 3, 4, 6), ("v2_mac_K2", 3, 6, 6), ("v2_ni", 2, 0, 8)]:
        up = G * D * 4 if name == "v1" else (D + G) * 4
        s2s = (2 * d + 1) * (n - 1) * N * s2s_rows * 4
        traffic[name] = {"client_upload_per_server_bytes": up, "server_to_server_total_bytes": s2s,
                         "client_download_bytes": (out_deg + 1) * N * 4}
    rows.append({"N": N, "seconds_per_server": times, "traffic": traffic})
    print(json.dumps(rows[-1], indent=1))
    del T

json.dump(rows, open("results/bench.json", "w"), indent=2)
