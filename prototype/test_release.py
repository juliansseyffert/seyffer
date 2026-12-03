"""SAP-style attack tests for the release guard and staggered rollout."""
import json
import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from release_guard import (NodeVerifier, make_manifest, sign, build, rollout_waves, check_waves)
from field import P, share, reconstruct
from node_ops import refresh

out = {}
maint = {f"m{i}": Ed25519PrivateKey.generate() for i in range(3)}
pins = {k: v.public_key() for k, v in maint.items()}
src_v1 = {"seyffer/node.py": b"def serve(): return 'v1'\n", "seyffer/field.py": b"P = 2**31 - 1\n"}
src_v2 = {"seyffer/node.py": b"def serve(): return 'v2'\n", "seyffer/field.py": b"P = 2**31 - 1\n"}
evil = dict(src_v2); evil["seyffer/node.py"] = b"def serve(): exfiltrate(shares); return 'v2'\n"

m1 = make_manifest("seyffer-node", 1, src_v1)
m2 = make_manifest("seyffer-node", 2, src_v2)
sig2 = {"m0": sign(m2, maint["m0"]), "m1": sign(m2, maint["m1"])}


def fresh():
    v = NodeVerifier(pins, quorum=2)
    v.install(m1, {"m0": sign(m1, maint["m0"]), "m2": sign(m1, maint["m2"])}, src_v1)
    return v


cases = {}
cases["honest release (2 of 3 signatures)"] = fresh().install(m2, sig2, src_v2)
m_evil = make_manifest("seyffer-node", 3, evil)
cases["stolen repo token: altered code, no maintainer signatures"] = fresh().install(m_evil, {}, evil)
cases["altered code shipped under the genuine signed manifest"] = fresh().install(m2, sig2, evil)
cases["altered code signed with one stolen maintainer key"] = fresh().install(m_evil, {"m0": sign(m_evil, maint["m0"])}, evil)
cases["one stolen key used twice (same maintainer)"] = fresh().install(m_evil, {"m0": sign(m_evil, maint["m0"]), "m0b": sign(m_evil, maint["m0"])}, evil)
tampered_artifact = build(src_v2) + b"\n# injected by build server"
m_tb = make_manifest("seyffer-node", 3, src_v2, artifact=tampered_artifact)
cases["tampered build server (artifact differs from rebuild)"] = fresh().install(
    m_tb, {"m0": sign(m_tb, maint["m0"]), "m1": sign(m_tb, maint["m1"])}, src_v2)
v = fresh(); v.install(m2, sig2, src_v2)
cases["rollback to the older signed release"] = v.install(m1, {"m0": sign(m1, maint["m0"]), "m2": sign(m1, maint["m2"])}, src_v1)
cases["two maintainers compromised (limit of signing)"] = fresh().install(
    m_evil, {"m0": sign(m_evil, maint["m0"]), "m1": sign(m_evil, maint["m1"])}, evil)
out["install_decisions"] = {k: {"installed": ok, "reason": why} for k, (ok, why) in cases.items()}

# ---- staggered rollout against a malicious release that got through signing
rng = np.random.default_rng(3)
n, d = 10, 3
secret = rng.integers(0, P, size=64, dtype=np.int64)
xs = np.arange(1, n + 1, dtype=np.int64)
waves = rollout_waves(list(range(n)), d)
out["waves"] = waves
out["waves_respect_d"] = check_waves(waves, d)


def simulate(staggered, persistent, p_detect, trials=4000):
    exposed = 0
    for _ in range(trials):
        sh = list(share(secret, n, d, rng))
        leaked = {}                       # period -> {node: share}
        running = set()
        plan = waves if staggered else [["canary"], list(range(n))]
        period = 0
        hit = False
        for w in plan:
            if w != ["canary"]:
                for node in w:
                    running.add(node)
                    leaked.setdefault(period, {})[node] = sh[node]          # leak at install
            if persistent:
                for node in running:
                    leaked.setdefault(period, {})[node] = sh[node]
            if len(leaked.get(period, {})) >= d + 1:
                ids = sorted(leaked[period])[: d + 1]
                rec = reconstruct([leaked[period][i] for i in ids], xs[ids])
                hit = bool(np.array_equal(rec, secret)); break
            if rng.random() < p_detect:      # observation window catches it: roll back + refresh
                break
            sh = refresh(sh, xs, d, rng)     # refresh before the next wave
            period += 1
        exposed += hit
    return exposed / trials


sim = {}
for persistent in [False, True]:
    for p in [0.0, 0.5, 0.8, 0.95]:
        key = f"{'persistent' if persistent else 'one-shot'} leak, detection chance per window {p}"
        sim[key] = {"all_at_once": simulate(False, persistent, p, 800), "staggered": simulate(True, persistent, p, 800)}
out["data_exposed_rate"] = sim
json.dump(out, open("results/release.json", "w"), indent=2)
print(json.dumps(out, indent=2))
