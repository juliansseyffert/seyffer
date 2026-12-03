"""Test the v1 replica for correctness and for the selective-failure leak.

Attack: one server adds an error to ONE entry (row i*, group g*) of the value it
reshares in round 2. After round 3 the error is multiplied by the hidden tag
T[i*, g*], so the client's check fails exactly when row i* belongs to group g*.
The server sees whether the client retries, so it learns the hidden layout.
"""
import json, time
import numpy as np
from field import P, encode, rand_field
from v1_replica import Owner, ClientKey, v1_query

rng = np.random.default_rng(17)
N, D, G, n, d = 2000, 768, 20, 10, 3
X = rng.normal(size=(N, D)); X /= np.linalg.norm(X, axis=1, keepdims=True)
R_int = encode(X)
groups = rng.integers(0, G, size=N)
owner = Owner(R_int, groups, G, n, d, rng)
key = ClientKey(R_int, groups, G, rng, k=2)


def make_query():
    q = rng.normal(size=D); q /= np.linalg.norm(q)
    allowed = rng.random(G) < 0.5
    Qmat = np.zeros((G, D), dtype=np.int64)
    Qmat[allowed] = encode(q)
    return encode(q), allowed, Qmat


# 1. correctness
q_int, allowed, Qmat = make_query()
res = v1_query(owner, Qmat, key, rng)
# exact expected via python ints for safety
exp = np.array([(int(np.dot(R_int[i].astype(object), q_int.astype(object))) % P) if allowed[groups[i]] else 0
                for i in range(N)], dtype=np.int64)
correct = res["accepted"] and np.array_equal(res["scores"], exp)
print("honest query correct:", correct, "attempts:", res["attempts"])

# 2. leak experiment
results = {"reshare_attack": [], "reshare_attack_with_precheck": [], "stored_share_attack": [], "output_attack": []}
trials = 60
t0 = time.time()
for t in range(trials):
    member = (t % 2 == 0)
    i = int(rng.integers(0, N))
    g = int(groups[i]) if member else int((groups[i] + 1 + rng.integers(0, G - 1)) % G)
    delta = int(rng.integers(1, P))
    _, _, Qmat = make_query()
    for name, kwargs in [("reshare_attack", {}), ("reshare_attack_with_precheck", {"precheck": True})]:
        r = v1_query(owner, Qmat, key, rng, cheat={"stage": "reshare", "server": 0, "i": i, "g": g, "delta": delta}, **kwargs)
        results[name].append({"member": member, "rejected": r["rejected_first"], "precheck_ok": r["precheck_ok"]})
    # control 1: corrupt server 0's stored share of row i (one coordinate)
    saved = owner.R_sh[0][i].copy()
    owner.R_sh[0][i, 0] = (owner.R_sh[0][i, 0] + delta) % P
    r = v1_query(owner, Qmat, key, rng)
    owner.R_sh[0][i] = saved
    results["stored_share_attack"].append({"member": member, "rejected": r["rejected_first"]})
    # control 2: add error to the final output share
    r = v1_query(owner, Qmat, key, rng, cheat={"stage": "output", "server": 0, "i": i, "delta": delta})
    results["output_attack"].append({"member": member, "rejected": r["rejected_first"]})

summary = {}
for name, rows in results.items():
    mem = [x["rejected"] for x in rows if x["member"]]
    non = [x["rejected"] for x in rows if not x["member"]]
    acc = np.mean([x["rejected"] == x["member"] for x in rows])
    summary[name] = {"reject_rate_member": float(np.mean(mem)), "reject_rate_nonmember": float(np.mean(non)),
                     "attacker_accuracy_guessing_membership": float(acc), "trials": len(rows)}
    if name.endswith("precheck"):
        summary[name]["precheck_passed_rate"] = float(np.mean([x["precheck_ok"] for x in rows]))
summary["honest_correct"] = bool(correct)
summary["setup"] = {"N": N, "D": D, "G": G, "n": n, "d": d, "seconds": round(time.time() - t0, 1)}
print(json.dumps(summary, indent=2))
json.dump(summary, open("results/v1_leak.json", "w"), indent=2)
