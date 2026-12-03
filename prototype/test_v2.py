"""v2 correctness and leak tests.

"member" below = the hidden fact the attacker wants: whether row i* is in a
group this user may search (B_i* = 1). An attack leaks if the client's
reaction (reject/abort/retry) differs between members and non-members.
"""
import json, time
import numpy as np
from field import P, encode, rand_field
from v1_replica import ClientKey
from v2_search import OwnerV2, v2_ni_query, v2_mac_query

rng = np.random.default_rng(29)
N, D, G = 2000, 768, 20
X = rng.normal(size=(N, D)); X /= np.linalg.norm(X, axis=1, keepdims=True)
R_int = encode(X)
groups = rng.integers(0, G, size=N)
key = ClientKey(R_int, groups, G, rng, k=2)


def make_query():
    q = rng.normal(size=D); q /= np.linalg.norm(q)
    allowed = rng.random(G) < 0.5
    return encode(q), allowed


def expected(q_int, allowed):
    return np.array([(int(np.dot(R_int[i].astype(object), q_int.astype(object))) % P) if allowed[groups[i]] else 0
                     for i in range(N)], dtype=np.int64)


summary = {}
t0 = time.time()
# ---------------- MAC variant: n = 10, d = 3 (threshold 4, 3 spare), two MAC keys
own_mac = OwnerV2(R_int, groups, G, 10, 3, rng, mac_keys=2)
q_int, allowed = make_query()
r = v2_mac_query(own_mac, q_int, allowed, key, rng)
summary["mac_honest_correct"] = bool(r["accepted"] and np.array_equal(r["scores"], expected(q_int, allowed)))

# ---------------- NI variant: n = 10, d = 2 (threshold 3, 1 spare)
own_ni = OwnerV2(R_int, groups, G, 10, 2, rng)
r = v2_ni_query(own_ni, q_int, allowed, key, rng)
summary["ni_honest_correct"] = bool(r["accepted"] and np.array_equal(r["scores"], expected(q_int, allowed)))
print("honest:", summary)


def run(name, fn, trials=40):
    rows = []
    for t in range(trials):
        q_int, allowed = make_query()
        member = (t % 2 == 0)
        cand = np.flatnonzero(allowed[groups] == member)
        i = int(rng.choice(cand))
        res = fn(q_int, allowed, i)
        rows.append({"member": member, "reacted": bool(res["rejected_first"] or not res["accepted"])})
    mem = np.mean([x["reacted"] for x in rows if x["member"]])
    non = np.mean([x["reacted"] for x in rows if not x["member"]])
    acc = np.mean([x["reacted"] == x["member"] for x in rows])
    summary[name] = {"reaction_rate_member": float(mem), "reaction_rate_nonmember": float(non),
                     "attacker_accuracy": float(acc), "trials": trials}
    print(name, summary[name])


delta = lambda: int(rng.integers(1, P))
# Same attack as on v1, against v2 WITHOUT the MAC check: still leaks
run("mac_variant_without_mac_check__reshare_attack",
    lambda q, a, i: v2_mac_query(own_mac, q, a, key, rng, use_mac=False,
                                 cheat={"servers": [0], "i": i, "delta": delta()}))
# With the MAC check
run("mac_variant__reshare_attack",
    lambda q, a, i: v2_mac_query(own_mac, q, a, key, rng, cheat={"servers": [0], "i": i, "delta": delta()}))
run("mac_variant__reshare_attack_guessing_mac",
    lambda q, a, i: v2_mac_query(own_mac, q, a, key, rng,
                                 cheat={"servers": [0], "i": i, "delta": delta(), "mac_delta": [delta(), delta()]}))
run("mac_variant__coalition_of_3",
    lambda q, a, i: v2_mac_query(own_mac, q, a, key, rng, cheat={"servers": [0, 1, 2], "i": i, "delta": delta()}))
# NI variant, several cheating strategies
for kind in ["add_output", "scale_A", "force_B_one", "zero_row"]:
    run(f"ni_variant__{kind}",
        lambda q, a, i, kind=kind: v2_ni_query(own_ni, q, a, key, rng,
                                               cheat={"servers": [0], "kind": kind, "i": i, "delta": delta(), "c": 7}))
run("ni_variant__coalition_of_2_force_B_one",
    lambda q, a, i: v2_ni_query(own_ni, q, a, key, rng, cheat={"servers": [0, 1], "kind": "force_B_one", "i": i}))

summary["seconds"] = round(time.time() - t0, 1)
json.dump(summary, open("results/v2_leak.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
