"""Property tests for things the correctness tests cannot see:
a single share must look random, outputs must be re-randomised, the client
check must reject a one-off error, refresh must change every share."""
import json
import numpy as np
from scipy import stats
from field import P, share, reconstruct, mul, matmul_mod, rand_field, encode
from v1_replica import ClientKey
from v2_search import rerandomise, check_v2
from node_ops import refresh

rng = np.random.default_rng(97)
out = {}
n, d = 10, 3
xs = np.arange(1, n + 1, dtype=np.int64)

# 1. one server's share of a fixed secret is uniform and never the secret itself
secret = np.zeros(20000, dtype=np.int64)
sh = share(secret, n, d, rng)
ks = stats.kstest(sh[0] / P, "uniform")
out["single_share_uniform_pvalue"] = float(ks.pvalue)
out["single_share_equals_secret_fraction"] = float(np.mean(sh[0] == secret))

# 2. outputs re-randomised: same inputs twice -> different shares, same value
base = [rand_field(rng, 500) for _ in range(n)]
o1 = rerandomise(base, n, 2 * d, xs, rng); o2 = rerandomise(base, n, 2 * d, xs, rng)
out["rerandomised_shares_differ"] = bool(not all(np.array_equal(a, b) for a, b in zip(o1, o2)))
out["rerandomised_value_unchanged"] = bool(np.array_equal(reconstruct(o1[:2 * d + 1], xs[:2 * d + 1]),
                                                          reconstruct(base[:2 * d + 1], xs[:2 * d + 1])))

# 3. client check rejects a single changed score
N, D, G = 300, 64, 5
R = encode(rng.normal(size=(N, D)) / 8); groups = rng.integers(0, G, size=N)
key = ClientKey(R, groups, G, rng, k=2)
q = encode(rng.normal(size=D) / 8); allowed = np.array([True, False, True, True, False])
s = np.where(allowed[groups], matmul_mod(R, q), 0) % P
out["check_accepts_correct"] = bool(check_v2(key, s, q, allowed))
bad = s.copy(); bad[int(rng.integers(0, N))] = (bad[0] + 1) % P
out["check_rejects_one_changed_score"] = bool(not check_v2(key, bad, q, allowed))

# 4. refresh changes every share and keeps the value
sec = rand_field(rng, 2000)
old = share(sec, n, d, rng)
new = refresh(list(old), xs, d, rng)
out["refresh_changed_share_fraction"] = float(np.mean([np.mean(a != b) for a, b in zip(old, new)]))
out["refresh_keeps_value"] = bool(np.array_equal(reconstruct(new[:d + 1], xs[:d + 1]), sec))

# 5. a failed MAC check must not reveal the MAC key
from v2_search import OwnerV2, v2_mac_query
from field import lagrange_at_zero
X = rng.normal(size=(200, 64)); X /= np.linalg.norm(X, axis=1, keepdims=True)
Rm = encode(X); gm = rng.integers(0, 4, size=200)
own = OwnerV2(Rm, gm, 4, 10, 3, rng, mac_keys=2)
keym = ClientKey(Rm, gm, 4, rng, k=2)
recovered = 0
for t in range(10):
    delta, row, cheater = int(rng.integers(1, P)), int(rng.integers(0, 200)), 0
    res = v2_mac_query(own, encode(unitq := rng.normal(size=64) / 8), rng.random(4) < 0.6, keym, rng,
                       cheat={"servers": [cheater], "i": row, "delta": delta})
    f = res["failed_check"]
    lam = int(lagrange_at_zero(own.xs[f["A_set"]])[f["A_set"].index(cheater)])
    denom = int(f["alpha"][row]) * lam % P * delta % P
    r_guess = (-f["opened"]) * pow(denom, P - 2, P) % P
    recovered += r_guess == int(own._rmac_for_tests_only[f["key"]])
out["mac_key_recovered_from_failed_checks"] = recovered

json.dump(out, open("results/properties.json", "w"), indent=2)
print(json.dumps(out, indent=2))
