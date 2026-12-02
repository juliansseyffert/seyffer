# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
"""Real-embedding study (run in Google Colab on a free T4 GPU, or any machine with a GPU; CPU-only runs a shortened version).

What it measures, for three embedding models (gtr-t5-base, bge-base-en-v1.5, all-MiniLM-L6-v2) on about 8,000 Reuters-21578
articles (10 topics, NLTK copy):
  * GPU_SCAN: speed and exactness of the share scan (float64 matrix products on 16-bit limbs), random shares.
  * dims: recall at 10 when the owner keeps only a share of the dimensions (PCA).
  * dial: what a custodian could learn if only the nearest clusters were scanned (topic guessed from the probe set, against
    chance 0.10) -- the reason Seyffer scans every row.
Install first:  pip install sentence-transformers nltk scikit-learn torch numpy
Results print as lines starting GPU_SCAN and MODEL_RESULT (JSON). Seed 29. One run each; not reviewed outside the project.
"""
import json, time
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

SEED = 29
P = 2_147_483_647


def owner_centre(X):
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def make_split(y):
    rng = np.random.default_rng(SEED)
    victim, train = [], []
    for c in range(int(y.max()) + 1):
        idx = rng.permutation(np.where(y == c)[0])
        victim += list(idx[:40]); train += list(idx[40:60])
    victim, train = np.array(victim), np.array(train)
    held = np.zeros(len(y), bool); held[victim] = True; held[train] = True
    return victim, train, np.where(~held)[0]


def dial_suite(X, y, configs=None):
    """Cluster-limited search: speed, recall, and what one custodian can infer (topic of a query from its probe set; topic of stored rows from the partition)."""
    X = owner_centre(X)
    victim, train, S = make_split(y)
    XS, yS = X[S], y[S]
    N = len(S)
    nlab = int(y.max()) + 1
    rng = np.random.default_rng(SEED)
    top_v = np.argsort(-(X[victim] @ XS.T), axis=1)[:, :10]
    configs = configs or [(64, "full", 0, 0), (64, "top", 1, 0), (64, "top", 3, 0), (64, "top", 8, 0),
                          (64, "decoy", 3, 6), (64, "group", 3, 4), (64, "group", 3, 8), (16, "top", 2, 0)]
    out = []
    cache = {}
    for C, policy, p, extra in configs:
        if C not in cache:
            km = KMeans(n_clusters=C, n_init=3, random_state=SEED).fit(XS)
            cache[C] = (km.labels_, km.cluster_centers_)
        cl, cent = cache[C]
        sizes = np.bincount(cl, minlength=C)
        grp = None
        if policy == "group":
            perm = np.random.default_rng(SEED + C).permutation(C)
            grp = np.empty(C, int); grp[perm] = np.arange(C) // extra

        def probe_set(qi, r):
            if policy == "full":
                return set(range(C))
            near = np.argsort(-(X[qi] @ cent.T))[:p]
            s = set(int(c) for c in near)
            if policy == "decoy":
                others = [c for c in range(C) if c not in s]
                s |= set(int(c) for c in r.choice(others, size=min(extra, len(others)), replace=False))
            if policy == "group":
                gs = {int(grp[c]) for c in s}
                s = {c for c in range(C) if int(grp[c]) in gs}
            return s

        def feat(sets):
            F = np.zeros((len(sets), C))
            for i, s in enumerate(sets):
                F[i, list(s)] = 1
            return F

        row = dict(clusters=C, policy=policy, probes=p, extra=extra)
        r1 = np.random.default_rng(SEED + 1)
        frac, rec = [], []
        for k, qi in enumerate(victim):
            s = probe_set(qi, r1)
            mask = np.isin(cl, list(s))
            frac.append(sizes[list(s)].sum() / N)
            rec.append(len(set(top_v[k]) & set(np.where(mask)[0])) / 10.0)
        row["rows_scanned"] = round(float(np.mean(frac)), 3)
        row["recall10"] = round(float(np.mean(rec)), 3)
        for R in (1, 5):
            r2 = np.random.default_rng(SEED + 2)

            def observe(qi):
                return set.intersection(*[probe_set(qi, r2) for _ in range(R)])
            if policy == "full":
                acc = 1.0 / nlab
            else:
                Ftr, ytr = feat([observe(qi) for qi in train]), y[train]
                Fte, yte = feat([observe(qi) for qi in victim]), y[victim]
                lr = LogisticRegression(C=1.0, max_iter=2000).fit(Ftr, ytr)
                a1 = float((lr.predict(Fte) == yte).mean())
                inter = Fte @ Ftr.T; uni = Fte.sum(1)[:, None] + Ftr.sum(1)[None, :] - inter
                a2 = float((ytr[np.argmax(inter / np.maximum(uni, 1), axis=1)] == yte).mean())
                acc = max(a1, a2)
            row["topic_guess_R%d" % R] = round(acc, 3)
        if policy == "full":
            row["partition_topic"] = round(1.0 / nlab, 3)
        else:
            known = np.concatenate([rng.choice(np.where(yS == c)[0], 20, replace=False) for c in range(nlab)])
            votes = np.zeros((C, nlab))
            for i in known:
                votes[cl[i], yS[i]] += 1
            pred = np.array([np.argmax(votes[cl[i]]) if votes[cl[i]].sum() > 0 else rng.integers(nlab) for i in range(N)])
            rest = np.setdiff1d(np.arange(N), known)
            row["partition_topic"] = round(float(np.mean([(pred[rest][yS[rest] == c] == c).mean() for c in range(nlab)])), 3)
        out.append(row)
    return out


def dims_suite(X, y):
    X = owner_centre(X)
    victim, train, S = make_split(y)
    D = X.shape[1]
    pf = PCA(n_components=D, random_state=SEED).fit(X[S])
    def proj(pca, Z):
        Z = pca.transform(Z); return Z / np.linalg.norm(Z, axis=1, keepdims=True)
    Zf, Zqf = proj(pf, X[S]), proj(pf, X[victim])
    ref = np.argsort(-(Zqf @ Zf.T), axis=1)[:, :10]
    out = []
    for frac in (1.0, 0.67, 0.5, 0.33, 0.17):
        k = max(2, int(round(D * frac)))
        pca = PCA(n_components=k, random_state=SEED).fit(X[S])
        Z, Zq = proj(pca, X[S]), proj(pca, X[victim])
        top = np.argsort(-(Zq @ Z.T), axis=1)[:, :10]
        out.append(dict(dimensions=k, scan_cost=round(k / D, 2),
                        recall10=round(float(np.mean([len(set(top[i]) & set(ref[i])) / 10 for i in range(len(top))])), 3)))
    return out


# ------------------------------------------------------------------ the exact share scan on a GPU
def gpu_scan_bench(rows_list=(100_000, 500_000), batches=(1, 16, 64), D=768):
    import torch
    dev = "cuda"
    out = []
    g = torch.Generator(device=dev); g.manual_seed(SEED)
    for N in rows_list:
        A = torch.randint(0, P, (N, D), device=dev, dtype=torch.int64, generator=g)
        Xhi = (A >> 16).to(torch.float64); Xlo = (A & 0xFFFF).to(torch.float64)
        sample = torch.arange(0, N, max(1, N // 200), device=dev)[:200]
        Asub = A[sample].cpu().numpy(); del A
        torch.cuda.empty_cache()
        for nq in batches:
            Q = np.random.default_rng(SEED).integers(0, P, size=(nq, D), dtype=np.int64)
            Qh = torch.tensor(Q >> 16, dtype=torch.float64, device=dev); Ql = torch.tensor(Q & 0xFFFF, dtype=torch.float64, device=dev)

            def scan():
                hh = Xhi @ Qh.T
                mid = Xhi @ Ql.T + Xlo @ Qh.T
                ll = Xlo @ Ql.T
                return (2 * (hh.to(torch.int64) % P) + (mid.to(torch.int64) % P) * 65536 + ll.to(torch.int64)) % P
            r = scan(); torch.cuda.synchronize()
            ref = np.stack([((Asub * Q[j]) % P).sum(axis=1) % P for j in range(nq)], axis=1)
            exact = bool(np.array_equal(r[sample].cpu().numpy(), ref))
            ts = []
            for _ in range(5):
                torch.cuda.synchronize(); t = time.perf_counter(); scan(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            t = float(np.median(ts))
            out.append(dict(rows=N, queries_per_pass=nq, exact=exact, ms_per_pass=round(1000 * t, 2),
                            ms_per_query=round(1000 * t / nq, 3), us_per_text_per_query=round(1e6 * t / nq / N, 4)))
            del r
        del Xhi, Xlo
        torch.cuda.empty_cache()
    return out


import os, json, time, re
import numpy as np, torch, nltk
nltk.download("reuters", quiet=True)
from nltk.corpus import reuters
import types
E = types.SimpleNamespace(dims_suite=dims_suite, dial_suite=dial_suite, gpu_scan_bench=gpu_scan_bench)

gpu = torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0) if gpu else "none")

# ---- exact share scan on the GPU first (fast)
if gpu:
    try:
        gb = E.gpu_scan_bench()
        print("GPU_SCAN", json.dumps(dict(gpu=torch.cuda.get_device_name(0), runs=gb)))
    except Exception as e:
        print("GPU_SCAN_FAILED", repr(e))

# ---- the corpus: single-topic articles of the 10 most common topics
cats = {f: reuters.categories(f) for f in reuters.fileids()}
single = {f: c[0] for f, c in cats.items() if len(c) == 1}
counts = {}
for c in single.values():
    counts[c] = counts.get(c, 0) + 1
top = [c for c, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:10]]
ids = sorted(f for f, c in single.items() if c in top)
texts, labels = [], []
for f in ids:
    t = re.sub(r"\s+", " ", reuters.raw(f)).strip()
    if len(t) >= 80:
        texts.append(t[:2000]); labels.append(single[f])
lab_index = {c: i for i, c in enumerate(top)}
y = np.array([lab_index[l] for l in labels])
if not gpu:   # keep a CPU-only run short: at most 600 articles per topic
    rng = np.random.default_rng(29)
    keep = np.concatenate([rng.permutation(np.where(y == c)[0])[:600] for c in range(10)])
    texts = [texts[i] for i in keep]; y = y[keep]
print("articles:", len(y), {c: int((y == i).sum()) for c, i in lab_index.items()})

# ---- three real embedding models
from sentence_transformers import SentenceTransformer
models = [("gtr-t5-base", "sentence-transformers/gtr-t5-base"),
          ("bge-base-en-v1.5", "BAAI/bge-base-en-v1.5"),
          ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2")]
for short, name in models:
    try:
        t0 = time.time()
        m = SentenceTransformer(name, device="cuda" if gpu else "cpu"); m.max_seq_length = 256
        X = m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        emb_s = time.time() - t0
        res = dict(model=short, dim=int(X.shape[1]), docs=int(len(y)), embed_seconds=round(emb_s, 1))
        res["dims"] = E.dims_suite(X, y)
        res["dial"] = E.dial_suite(X, y)
        print("MODEL_RESULT", json.dumps(res))
        del m
    except Exception as e:
        print("MODEL_FAILED", short, repr(e))
print("DONE")
