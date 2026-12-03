"""Gateway controls: where the AI model may run, what happens to chat
transcripts, what a user gets back, how much they may ask, and a detector for
the insider extraction pattern (long runs of near-identical queries).

Against the Notion/Fireworks case: plain text only goes to a model the
customer runs itself, or to a confidential-computing endpoint whose attested
code measurement is pinned; transcripts are not kept by default, and if they
are, each day's are encrypted under a key that is destroyed when the
retention period ends (crypto-shredding).
"""
import os
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class ModelPolicy:
    def __init__(self, pinned_measurements=()):
        self.pinned = set(pinned_measurements)

    def approve(self, endpoint: dict):
        kind = endpoint.get("kind")
        if kind == "customer_hosted" and endpoint.get("network") == "customer":
            return True, "model runs inside the customer's own systems"
        if kind == "confidential_gpu":
            m = endpoint.get("attested_measurement")
            if m in self.pinned and endpoint.get("attestation_verified") is True:
                return True, "attested confidential computing, pinned code measurement"
            return False, "attestation missing or code measurement not pinned"
        return False, "third-party endpoint would see plain text"


class TranscriptStore:
    def __init__(self, retention_days=0):
        self.retention = retention_days
        self.day_keys = {}       # day -> key (deleted when expired)
        self.rows = []           # (day, nonce, ciphertext)

    def put(self, day, text: bytes):
        if self.retention <= 0:
            return False                      # zero retention: nothing is written
        key = self.day_keys.setdefault(day, AESGCM.generate_key(bit_length=256))
        nonce = os.urandom(12)
        self.rows.append((day, nonce, AESGCM(key).encrypt(nonce, text, str(day).encode())))
        return True

    def shred(self, today):
        for day in [d for d in self.day_keys if d <= today - self.retention]:
            del self.day_keys[day]            # without the key the stored rows are noise

    def readable(self):
        out = []
        for day, nonce, ct in self.rows:
            k = self.day_keys.get(day)
            if k is not None:
                out.append(AESGCM(k).decrypt(nonce, ct, str(day).encode()))
        return out


class Gateway:
    def __init__(self, top_k=10, daily_budget=300, near=0.8, max_near=25, history=300):
        self.top_k, self.budget = top_k, daily_budget
        self.near, self.max_near, self.history = near, max_near, history
        self.used = {}           # (user, day) -> count
        self.hist = {}           # user -> list of unit query vectors
        self.flagged = set()

    def release(self, scores):
        """Only the ids of the top k rows go to the user, no scores."""
        k = min(self.top_k, len(scores))
        return list(np.argsort(-np.asarray(scores))[:k])

    def admit(self, user, day, q_vec):
        """Return (allowed, reason). Call before running a search."""
        if user in self.flagged:
            return False, "account held for review"
        n = self.used.get((user, day), 0)
        if n >= self.budget:
            return False, "daily query budget used"
        q = np.asarray(q_vec, dtype=np.float64); q = q / np.linalg.norm(q)
        h = self.hist.setdefault(user, [])
        if h:
            sims = np.asarray(h[-self.history:]) @ q
            if int(np.sum(sims >= self.near)) >= self.max_near:
                self.flagged.add(user)
                return False, "probing pattern: too many near-identical queries"
        h.append(q)
        self.used[(user, day)] = n + 1
        return True, "ok"
