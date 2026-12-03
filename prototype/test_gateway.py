"""Gateway tests. The query streams are synthetic (no real query logs), so the
false-alarm numbers only show the detector works on this model of normal use;
they must be re-tuned on a customer's real logs."""
import json
import numpy as np
from gateway import ModelPolicy, TranscriptStore, Gateway

rng = np.random.default_rng(11)
D = 768
out = {}

# --- AI model placement
pol = ModelPolicy(pinned_measurements={"sha256:abc123"})
eps = {
    "third-party inference API (Fireworks-style)": {"kind": "third_party", "vendor": "inference-co"},
    "customer-hosted model in the customer's network": {"kind": "customer_hosted", "network": "customer"},
    "confidential GPU, attested, pinned measurement": {"kind": "confidential_gpu", "attested_measurement": "sha256:abc123", "attestation_verified": True},
    "confidential GPU, unknown code measurement": {"kind": "confidential_gpu", "attested_measurement": "sha256:evil", "attestation_verified": True},
    "confidential GPU, attestation not verified": {"kind": "confidential_gpu", "attested_measurement": "sha256:abc123", "attestation_verified": False},
}
out["model_endpoints"] = {k: dict(zip(["approved", "reason"], pol.approve(v))) for k, v in eps.items()}

# --- transcripts: zero retention, and crypto-shredding after 3 days
z = TranscriptStore(0)
out["zero_retention_stores_anything"] = any(z.put(d, b"patient question") for d in range(5))
t = TranscriptStore(3)
for day in range(1, 11):
    t.put(day, f"transcript day {day}".encode())
t.shred(today=10)
out["after_shredding_on_day_10"] = {"readable_days": sorted(int(x.split()[-1]) for x in [r.decode() for r in t.readable()]),
                                    "rows_still_on_disk": len(t.rows)}

# --- probing detector
def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def normal_user(nq=300, tau=0.9):
    topics = unit(rng.normal(size=(6, D)))
    qs, cur = [], int(rng.integers(0, 6))
    while len(qs) < nq:
        run = int(rng.integers(3, 25))                 # a session on one topic
        for _ in range(run):
            if rng.random() < 0.05 and qs:              # re-asks the same question sometimes
                qs.append(qs[-1])
            else:
                qs.append(unit(topics[cur] + tau * rng.normal(size=D) / np.sqrt(D)))
        cur = int(rng.integers(0, 6))
    return np.array(qs[:nq])


def attacker(nq, eps, interleave=0):
    target = unit(rng.normal(size=D))
    filler = normal_user(nq * (interleave + 1))
    qs = []
    for i in range(nq * (interleave + 1)):
        if i % (interleave + 1) == 0:
            qs.append(unit(target + eps * rng.normal(size=D) / np.sqrt(D)))
        else:
            qs.append(filler[i])
    return np.array(qs)


def first_block(qs, gw, user):
    for i, q in enumerate(qs):
        ok, why = gw.admit(user, 0, q)
        if not ok:
            return i, why
    return None, "never blocked"


gw = Gateway()
fa = 0
for u in range(400):
    i, why = first_block(normal_user(), gw, f"normal{u}")
    fa += (i is not None and why.startswith("probing"))
out["normal_users_flagged"] = {"users": 400, "flagged": fa, "queries_each": 300}

att = {}
for eps in [0.1, 0.2, 0.35, 0.5, 0.7, 1.0]:
    for inter in [0, 3]:
        gwa = Gateway(daily_budget=10_000)
        i, why = first_block(attacker(2000, eps, inter), gwa, "insider")
        pairwise = 1 / (1 + eps ** 2)
        att[f"probe spread {eps} (probe-to-probe cosine ~{pairwise:.2f}), {inter} filler queries per probe"] = \
            {"blocked_after_queries": i, "reason": why}
out["insider_attacker"] = att

# budget alone
gwb = Gateway(near=2.0)   # detector off
blocked = sum(not gwb.admit("u", 0, rng.normal(size=D))[0] for _ in range(400))
out["budget_only_blocks_after_300_per_day"] = blocked == 100
json.dump(out, open("results/gateway.json", "w"), indent=2)
print(json.dumps(out, indent=2))
