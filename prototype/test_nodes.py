"""Tests: identify lying servers, identify a server that tampers with the
resharing, evict it, give a replacement its shares blindly, refresh, and
confirm the search still works and the evicted server's old shares are useless."""
import json, time
import numpy as np
from field import P, encode, share, reconstruct
from v1_replica import ClientKey
from v2_search import OwnerV2, v2_mac_query, check_v2
from node_ops import identify_liars, identify_mac_cheater, recover_share, refresh

rng = np.random.default_rng(53)
N, D, G, n, d = 2000, 768, 20, 10, 3
X = rng.normal(size=(N, D)); X /= np.linalg.norm(X, axis=1, keepdims=True)
R_int = encode(X)
groups = rng.integers(0, G, size=N)
key = ClientKey(R_int, groups, G, rng, k=2)
owner = OwnerV2(R_int, groups, G, n, d, rng, mac_keys=2)


def make_query():
    q = rng.normal(size=D); q /= np.linalg.norm(q)
    return encode(q), rng.random(G) < 0.5


def expected(q_int, allowed):
    return np.array([(int(np.dot(R_int[i].astype(object), q_int.astype(object))) % P) if allowed[groups[i]] else 0
                     for i in range(N)], dtype=np.int64)


summary = {}
t0 = time.time()

# 1. lying output shares: 1, 2 and 3 liars (3 is the spare count at n = 10, d = 3)
for m in [1, 2, 3]:
    exact, correct, tries = [], [], []
    for t in range(10):
        q, a = make_query()
        liars = sorted(rng.choice(n, size=m, replace=False).tolist())
        def ot(k, o, liars=liars):
            if k in liars:
                o = o.copy(); o[int(rng.integers(0, N))] = (o[0] + int(rng.integers(1, P))) % P
            return o
        r = v2_mac_query(owner, q, a, key, rng, output_tamper=ot)
        val, found, tr = identify_liars(r["out"], owner.xs, 2 * d, lambda s, q=q, a=a: check_v2(key, s, q, a))
        exact.append(found == liars); correct.append(val is not None and np.array_equal(val, expected(q, a))); tries.append(tr)
    summary[f"output_liars_{m}"] = {"identified_exactly": float(np.mean(exact)), "correct_result": float(np.mean(correct)),
                                    "mean_checks": float(np.mean(tries))}
print(summary)

# 2. a server tampering in the resharing: MAC aborts, then reruns find it
found_ok, reruns = [], []
for t in range(6):
    q, a = make_query()
    cheater = int(rng.integers(0, 2 * d + 1))       # inside the default answering set
    i = int(rng.integers(0, N))
    run = lambda B, q=q, a=a, cheater=cheater, i=i: not v2_mac_query(
        owner, q, a, key, rng, answer_set=B, cheat={"servers": [cheater], "i": i, "delta": int(rng.integers(1, P))})["aborted_by_mac"]
    sus, rr = identify_mac_cheater(run, n, d)
    found_ok.append(sus == [cheater]); reruns.append(rr)
summary["reshare_cheater"] = {"identified_exactly": float(np.mean(found_ok)), "mean_reruns": float(np.mean(reruns))}
print(summary["reshare_cheater"])

# 3. evict server 4, give a new server (point 11) its shares blindly, refresh everyone
evict = 4
keep = [k for k in range(n) if k != evict]
helpers = keep[:d + 1]
x_new = 11
arrays = {"R": owner.R_sh, "T": owner.T_sh, "r": owner.r_sh,
          "rR0": owner.rR_sh[0], "rR1": owner.rR_sh[1], "rT0": owner.rT_sh[0], "rT1": owner.rT_sh[1]}
old_evicted = {name: arr[evict].copy() for name, arr in arrays.items()}
new_xs = np.array([int(owner.xs[k]) for k in keep] + [x_new], dtype=np.int64)
rebuilt = {}
for name, arr in arrays.items():
    ns, msgs = recover_share([arr[h] for h in helpers], owner.xs[helpers], x_new, d, rng)
    rebuilt[name] = np.stack([arr[k] for k in keep] + [ns])
# check the new server's share is right before refresh: any d other + new rebuild R
chk = reconstruct([rebuilt["R"][j] for j in [0, 1, 2, n - 1]], new_xs[[0, 1, 2, n - 1]])
summary["replacement_share_correct"] = bool(np.array_equal(chk, R_int))
for name in rebuilt:
    rebuilt[name] = np.stack(refresh(list(rebuilt[name]), new_xs, d, rng))
owner.R_sh, owner.T_sh, owner.r_sh = rebuilt["R"], rebuilt["T"], rebuilt["r"]
owner.rR_sh = [rebuilt["rR0"], rebuilt["rR1"]]; owner.rT_sh = [rebuilt["rT0"], rebuilt["rT1"]]
owner.xs = new_xs
q, a = make_query()
r = v2_mac_query(owner, q, a, key, rng)
summary["search_after_eviction_and_refresh_correct"] = bool(r["accepted"] and np.array_equal(r["scores"], expected(q, a)))
# old share of the evicted server combined with 3 refreshed shares
mix = reconstruct([old_evicted["R"]] + [owner.R_sh[j] for j in [0, 1, 2]], np.array([5, 1, 2, 3]))
summary["evicted_old_share_plus_3_new_rebuilds_rows"] = float(np.mean(np.all(mix == R_int, axis=1)))
new4 = reconstruct([owner.R_sh[j] for j in [3, 5, 7, n - 1]], owner.xs[[3, 5, 7, n - 1]])
summary["any_4_new_shares_rebuild_rows"] = float(np.mean(np.all(new4 == R_int, axis=1)))
summary["seconds"] = round(time.time() - t0, 1)
json.dump(summary, open("results/nodes.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
