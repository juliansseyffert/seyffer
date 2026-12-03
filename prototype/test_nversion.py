"""Cross-check the second implementation against the first, then run a v2-NI
search where half the nodes use each implementation."""
import json
import numpy as np
from field import P, share, matmul_mod, mul, encode, rand_field
from field_alt import matmul_mod_alt, ni_server_alt
from v1_replica import ClientKey
from v2_search import OwnerV2, client_decode, rerandomise

rng = np.random.default_rng(71)
out = {}
mism = 0
for _ in range(300):
    N = int(rng.integers(1, 300)); D = int(rng.integers(1, 1000)); G = int(rng.integers(1, 30))
    A = rand_field(rng, (N, D)); b = rand_field(rng, D); Bm = rand_field(rng, (D, G))
    edge = rng.integers(0, 3)
    if edge == 1: A[:] = P - 1; b[:] = P - 1          # largest values
    if edge == 2: A[:] = 0
    mism += not np.array_equal(matmul_mod(A, b), matmul_mod_alt(A, b))
    mism += not np.array_equal(matmul_mod(A, Bm), matmul_mod_alt(A, Bm))
out["random_cross_checks"] = 600
out["mismatches"] = int(mism)

# mixed deployment: nodes 0-4 run the primary code, 5-9 the alternative
N, D, G, n, d = 2000, 768, 20, 10, 2
X = rng.normal(size=(N, D)); X /= np.linalg.norm(X, axis=1, keepdims=True)
R_int = encode(X); groups = rng.integers(0, G, size=N)
key = ClientKey(R_int, groups, G, rng, k=2)
owner = OwnerV2(R_int, groups, G, n, d, rng)
q = rng.normal(size=D); q /= np.linalg.norm(q); q_int = encode(q); allowed = rng.random(G) < 0.5
q_sh = share(q_int, n, d, rng); u_sh = share(allowed.astype(np.int64), n, d, rng)
answers = []
for k in range(n):
    if k < 5:
        answers.append(mul(matmul_mod(owner.R_sh[k], q_sh[k]), matmul_mod(owner.T_sh[k], u_sh[k])))
    else:
        answers.append(ni_server_alt(owner.R_sh[k], owner.T_sh[k], q_sh[k], u_sh[k]))
answers = rerandomise(answers, n, 4 * d, owner.xs, rng)
s, attempts, used = client_decode(answers, owner.xs, 4 * d, key, q_int, allowed)
exp = np.array([(int(np.dot(R_int[i].astype(object), q_int.astype(object))) % P) if allowed[groups[i]] else 0
                for i in range(N)], dtype=np.int64)
out["mixed_deployment_correct"] = bool(s is not None and np.array_equal(s, exp))
out["mixed_deployment_attempts"] = attempts
json.dump(out, open("results/nversion.json", "w"), indent=2)
print(json.dumps(out, indent=2))
