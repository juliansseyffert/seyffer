"""Tests for the document layer: correctness, lying servers, tampered copies,
swaps, rollback, cross-group keys, leakage of the fetched row, timing."""
import json, os, time
import numpy as np
from docs_fetch import (DocStore, encrypt_doc, decrypt_doc, fetch_and_decrypt, server_answer,
                        CT_LEN, group_key)
from field import P, share, rand_field

rng = np.random.default_rng(41)
n, d = 10, 3
N, G, PERIOD = 10_000, 20, 7
master = os.urandom(32)
groups = rng.integers(0, G, size=N)
texts = [f"record {i}: ".encode() + os.urandom(int(rng.integers(20, 200))) for i in range(N)]
meta = {i: (1, int(groups[i]), PERIOD) for i in range(N)}
blobs = [encrypt_doc(master, i, 1, int(groups[i]), PERIOD, texts[i]) for i in range(N)]
base = DocStore(blobs)


def copies():
    out = []
    for _ in range(n):
        c = DocStore.__new__(DocStore); c.__dict__ = dict(base.__dict__); c.table = base.table   # shared, read-only
        out.append(c)
    return out


stores = copies()
summary = {}

# 1 honest
rows = rng.integers(0, N, size=20)
ok = [fetch_and_decrypt(stores, int(r), meta, master, n, d, rng) for r in rows]
summary["honest_correct"] = all(o["text"] == texts[int(r)] for o, r in zip(ok, rows))
summary["honest_attempts_max"] = max(o["attempts"] for o in ok)

# 2 one server lies in its answer: recovered, liar excluded
res = []
for r in rows:
    liar = int(rng.integers(0, n))
    def tamper(k, ans, liar=liar):
        if k == liar:
            ans = ans.copy(); ans[int(rng.integers(0, CT_LEN))] = (ans[0] + int(rng.integers(1, P))) % P
        return ans
    o = fetch_and_decrypt(stores, int(r), meta, master, n, d, rng, tamper=tamper)
    res.append({"correct": o["text"] == texts[int(r)], "liar_excluded": o["used"] is not None and liar not in o["used"],
                "attempts": o["attempts"]})
summary["one_lying_server"] = {"correct_rate": float(np.mean([x["correct"] for x in res])),
                               "liar_excluded_rate": float(np.mean([x["liar_excluded"] for x in res])),
                               "mean_attempts": float(np.mean([x["attempts"] for x in res]))}

# 3 server 0's stored copy of row a0 corrupted: does detection depend on which row is fetched?
a0 = int(rng.integers(0, N))
bad = DocStore.__new__(DocStore); bad.__dict__ = dict(base.__dict__); bad.table = base.table.copy()
aa, bb = base.coords(a0)
bad.table[bb, aa * CT_LEN + 5] = float((int(bad.table[bb, aa * CT_LEN + 5]) + 1) % 256)
st3 = [bad] + stores[1:]
det_target = [fetch_and_decrypt(st3, a0, meta, master, n, d, rng)["attempts"] > 1 for _ in range(15)]
others = [int(x) for x in rng.integers(0, N, size=15) if int(x) != a0]
det_other = [fetch_and_decrypt(st3, r, meta, master, n, d, rng)["attempts"] > 1 for r in others]
summary["corrupted_copy_at_one_server"] = {"detected_when_fetching_that_row": float(np.mean(det_target)),
                                           "detected_when_fetching_other_rows": float(np.mean(det_other)),
                                           "still_returned_correct_text": fetch_and_decrypt(st3, a0, meta, master, n, d, rng)["text"] == texts[a0]}

# 4 coordinated swap at every server: row a0's slot holds row b0's ciphertext
b0 = next(i for i in range(N) if i != a0 and groups[i] == groups[a0])   # same group: only the row binding can catch it
swapped = DocStore([blobs[b0] if i == a0 else blobs[i] for i in range(N)])
o = fetch_and_decrypt([swapped] * n, a0, meta, master, n, d, rng, max_attempts=5)
summary["all_servers_swap_rows"] = {"accepted_wrong_text": o["text"] is not None}

# 5 rollback: gateway expects version 2, servers serve version 1
blob_v2 = encrypt_doc(master, a0, 2, int(groups[a0]), PERIOD, b"updated record")
meta2 = dict(meta); meta2[a0] = (2, int(groups[a0]), PERIOD)
o_old = fetch_and_decrypt([base] * n, a0, meta2, master, n, d, rng, max_attempts=5)
new_store = DocStore([blob_v2 if i == a0 else blobs[i] for i in range(N)])
o_new = fetch_and_decrypt([new_store] * n, a0, meta2, master, n, d, rng)
summary["rollback"] = {"old_version_accepted": o_old["text"] is not None, "new_version_ok": o_new["text"] == b"updated record"}

# 6 cross-group / cross-period keys
g = int(groups[a0])
try:
    decrypt_doc(master, a0, 1, (g + 1) % G, PERIOD, blobs[a0]); cross = True
except Exception:
    cross = False
try:
    decrypt_doc(master, a0, 1, g, PERIOD + 1, blobs[a0]); cross_p = True
except Exception:
    cross_p = False
summary["other_group_key_decrypts"] = cross
summary["other_period_key_decrypts"] = cross_p
summary["keys_separate_per_group_and_period"] = len({group_key(master, gg, pp) for gg in range(3) for pp in range(3)}) == 9

# 7 timing per server, and sizes
timing = {}
for NN in [10_000, 100_000]:
    n1 = int(np.ceil(np.sqrt(NN))); n2 = int(np.ceil(NN / n1))
    table = rng.integers(0, 256, size=(n2, n1 * CT_LEN)).astype(np.float64)
    ea = rand_field(rng, n1); eb = rand_field(rng, n2)
    ts = []
    for _ in range(3):
        t = time.perf_counter(); server_answer(table, n1, ea, eb); ts.append(time.perf_counter() - t)
    timing[NN] = {"seconds_per_server": round(float(np.median(ts)), 4), "upload_per_server_bytes": (n1 + n2) * 4,
                  "download_per_server_bytes": CT_LEN * 4, "ciphertext_table_per_server_MB": round(NN * CT_LEN / 1e6, 1)}
    del table
summary["fetch_timing"] = timing
json.dump(summary, open("results/docs.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
