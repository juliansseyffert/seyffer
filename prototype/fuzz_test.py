"""Fuzz every entry point with malformed input. Each call ends as:
  ok             - correct result (checked against a slow exact reference)
  rejected       - clean ValueError (what we want for bad input)
  crashed        - any other exception (a robustness bug)
  silently_wrong - returned a wrong result without complaint (the dangerous kind)
Usage: python3 fuzz_test.py [label]   -> results/fuzz_<label>.json
"""
import json, os, sys
import numpy as np
from field import P, share, reconstruct, lagrange_at_zero, matmul_mod, PreSplit
from docs_fetch import decrypt_doc, encrypt_doc, server_answer, CT_LEN
from release_guard import NodeVerifier
import vss

rng = np.random.default_rng(int.from_bytes(os.urandom(4), "big"))
label = sys.argv[1] if len(sys.argv) > 1 else "run"
tally = {}


def record(target, outcome):
    tally.setdefault(target, {"ok": 0, "rejected": 0, "crashed": 0, "silently_wrong": 0})
    tally[target][outcome] += 1


def run(target, fn, check=None):
    try:
        res = fn()
    except ValueError:
        return record(target, "rejected")
    except Exception:
        return record(target, "crashed")
    if check is None or check(res):
        record(target, "ok")
    else:
        record(target, "silently_wrong")


def ref_matmul(A, B):
    A = np.asarray(A).astype(object); B = np.asarray(B).astype(object)
    return np.array((A % P).dot(B % P) % P, dtype=object)


def pick(options):
    return options[int(rng.integers(0, len(options)))]


def weird_ints(shape):
    kind = rng.integers(0, 5)
    if kind == 0: return rng.integers(-2**31, 0, size=shape, dtype=np.int64)
    if kind == 1: return rng.integers(P, 2**40, size=shape, dtype=np.int64)
    if kind == 2: return rng.integers(2**48, 2**62, size=shape, dtype=np.int64)
    if kind == 3: return rng.integers(0, P, size=shape, dtype=np.int64)
    return rng.integers(-2**62, 2**62, size=shape, dtype=np.int64)


for it in range(300):
    # 1. matrix products with out-of-range field elements
    A = weird_ints((5, 7)); B = weird_ints((7, 3))
    run("matmul_mod", lambda: matmul_mod(A, B), lambda r: np.array_equal(np.asarray(r, dtype=object) % P, ref_matmul(A, B)))
    run("PreSplit.matmul", lambda: PreSplit(A).matmul(B), lambda r: np.array_equal(np.asarray(r, dtype=object) % P, ref_matmul(A, B)))
    # 2. sharing at bad points (0 = the secret itself; duplicates break interpolation)
    secret = rng.integers(0, P, size=4, dtype=np.int64)
    bad_xs = pick([np.array([0, 1, 2, 3]), np.array([1, 1, 2, 3]), np.array([1, 2, 3, P + 1]), np.array([1, 2, 3, 4])])
    def share_check(sh, xs=bad_xs):
        # a share must never equal the secret for every entry, and d + 1 shares must rebuild it
        leaks = any(np.array_equal(s % P, secret) for s in sh)
        return (not leaks) and np.array_equal(reconstruct(sh, xs) % P, secret)
    run("share_at_points", lambda: share(secret, 4, 3, rng, xs=bad_xs), share_check)
    # 3. interpolation with duplicate points or mismatched lengths
    sh = share(secret, 4, 3, rng)
    xs_bad = pick([np.array([1, 1, 3, 4]), np.array([1, 2, 3]), np.array([1, 2, 3, 4])])
    shares_in = sh if len(xs_bad) == 4 else sh
    run("reconstruct", lambda: reconstruct(shares_in, xs_bad), lambda r: np.array_equal(r % P, secret))
    # 4. document decryption with garbage or truncated blobs
    blob = encrypt_doc(b"k" * 32, 1, 1, 2, 3, b"hello")
    cut = int(rng.integers(0, len(blob) + 1))
    junk = blob[:cut] + bytes(rng.integers(0, 256, size=int(rng.integers(0, 4)), dtype=np.uint8))
    run("decrypt_doc", lambda: decrypt_doc(b"k" * 32, 1, 1, 2, 3, junk), lambda r: junk == blob and r == b"hello")
    # 5. private-fetch server with malformed index shares
    table = rng.integers(0, 256, size=(4, 3 * CT_LEN)).astype(np.float64)
    ea = weird_ints(pick([3, 4])); eb = weird_ints(pick([4, 5]))
    def fetch_check(r, ea=ea, eb=eb):
        if len(ea) != 3 or len(eb) != 4:
            return False
        Y = ref_matmul(eb[None, :], table.astype(np.int64))[0].reshape(3, CT_LEN)
        return np.array_equal(np.asarray(r, dtype=object) % P, ref_matmul(ea[None, :], Y)[0])
    run("server_answer", lambda: server_answer(table, 3, ea, eb), fetch_check)
    # 6. release verifier with malformed manifests
    man = pick([{}, {"name": "seyffer-node"}, {"name": "seyffer-node", "version": "9", "source_hash": 1, "build_hash": None},
                      {"name": "seyffer-node", "version": 2, "source_hash": "x", "build_hash": "y"}])
    run("release_verify", lambda: NodeVerifier({}, 2).verify(man, {"m0": b"\x00" * 64}, {}), lambda r: r[0] is False)
    # 7. key-officer shares with bad officer ids or out-of-range values
    if it % 30 == 0:
        sh_k, com = vss.deal(vss.rand_scalar(), 3, 5)
        j = pick([0, -1, 1, 6])
        s_val = sh_k.get(j, (vss.n + 5, 0))
        run("vss_verify", lambda: vss.verify(j, s_val, com), lambda r: (r is True) == (1 <= j <= 5 and s_val == sh_k.get(j)))

json.dump(tally, open(f"results/fuzz_{label}.json", "w"), indent=2)
print(json.dumps(tally, indent=2))
