"""Document layer: authenticated encryption bound to row, version and group,
keys per group and period, and a checked private fetch from replicated
ciphertexts.

- Keys: HKDF-SHA256(master, info = "seyffer/v2/doc|group|period") -> AES-256-GCM.
- Each document is padded to a fixed length L, encrypted with a random 96-bit
  nonce, and the associated data binds row id, version, group and period, so a
  ciphertext moved to another row, an old version, or another group fails.
- Fetch: every server holds the same ciphertext table (bytes as field
  elements, laid out as an n1 x n2 grid). The client sends Shamir shares of two
  one-hot vectors (row = a * n2 + b); each server returns one length-L vector
  (degree 2d). The client rebuilds from 2d + 1 answers and decrypts; a failed
  tag means some server lied, and the client tries other answer sets.
  Up to d colluding servers see only random shares of the index.
"""
import os
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from field import P, share, reconstruct, matmul_mod, decode_order, check_field

PLAIN_LEN = 256
CT_LEN = 12 + PLAIN_LEN + 16     # nonce + ciphertext + tag


def group_key(master: bytes, group: int, period: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=b"seyffer-v2",
                info=f"seyffer/v2/doc|{group}|{period}".encode()).derive(master)


def aad(row, version, group, period):
    return f"row={row}|ver={version}|grp={group}|per={period}".encode()


def encrypt_doc(master, row, version, group, period, text: bytes) -> bytes:
    if len(text) > PLAIN_LEN - 2:
        raise ValueError("document too long for the fixed slot")
    padded = len(text).to_bytes(2, "big") + text + b"\x00" * (PLAIN_LEN - 2 - len(text))
    nonce = os.urandom(12)
    ct = AESGCM(group_key(master, group, period)).encrypt(nonce, padded, aad(row, version, group, period))
    return nonce + ct


def decrypt_doc(master, row, version, group, period, blob: bytes) -> bytes:
    if not isinstance(blob, (bytes, bytearray)) or len(blob) != CT_LEN:
        raise ValueError("document has the wrong length")
    nonce, ct = blob[:12], blob[12:]
    try:
        padded = AESGCM(group_key(master, group, period)).decrypt(nonce, ct, aad(row, version, group, period))
    except Exception:
        raise ValueError("document failed authentication (forged, swapped, old or wrong key)")
    ln = int.from_bytes(padded[:2], "big")
    return padded[2:2 + ln]


class DocStore:
    """What every server holds: the same ciphertext grid (n2, n1 * L)."""

    def __init__(self, blobs):
        self.N = len(blobs)
        self.n1 = int(np.ceil(np.sqrt(self.N)))
        self.n2 = int(np.ceil(self.N / self.n1))
        grid = np.zeros((self.n1 * self.n2, CT_LEN), dtype=np.int64)
        for i, b in enumerate(blobs):
            grid[i] = np.frombuffer(b, dtype=np.uint8)
        # row i = a * n2 + b  ->  arrange as (n2, n1 * L) for the first product
        self.table = grid.reshape(self.n1, self.n2, CT_LEN).transpose(1, 0, 2).reshape(self.n2, self.n1 * CT_LEN).astype(np.float64)

    def coords(self, row):
        return divmod(row, self.n2)


def server_answer(table, n1, ea_k, eb_k):
    """table entries are bytes (< 256), so only the share needs splitting:
    256 * 2^16 * n2 < 2^53 keeps the float64 product exact for n2 < 2^29."""
    n2 = table.shape[0]
    ea_k = check_field(ea_k, "row-index share"); eb_k = check_field(eb_k, "column-index share")
    if ea_k.shape != (n1,) or eb_k.shape != (n2,):
        raise ValueError("index shares have the wrong length")
    tf = table if table.dtype == np.float64 else table.astype(np.float64)
    eb0 = (eb_k & 0xFFFF).astype(np.float64); eb1 = (eb_k >> 16).astype(np.float64)
    Y0 = (eb0 @ tf).astype(np.int64) % P
    Y1 = (eb1 @ tf).astype(np.int64) % P
    Y = ((Y1 << 16) % P + Y0) % P                                  # sum_b e_b * T[b]
    return matmul_mod(ea_k[None, :], Y.reshape(n1, CT_LEN))[0]     # sum_a e_a * Y[a]  (degree 2d)


def private_fetch(stores, row, n, d, rng, xs=None, tamper=None):
    """stores[k] is server k's DocStore (normally identical copies).
    tamper(k, answer) may change server k's answer. Returns (blob candidates
    generator, answers) — decoding is done by fetch_and_decrypt."""
    xs = np.arange(1, n + 1, dtype=np.int64) if xs is None else xs
    st = stores[0]
    a, b = st.coords(row)
    ea = np.zeros(st.n1, dtype=np.int64); ea[a] = 1
    eb = np.zeros(st.n2, dtype=np.int64); eb[b] = 1
    ea_sh = share(ea, n, d, rng); eb_sh = share(eb, n, d, rng)
    answers = []
    for k in range(n):
        ans = server_answer(stores[k].table, st.n1, ea_sh[k], eb_sh[k])
        if tamper is not None:
            ans = tamper(k, ans)
        answers.append(ans)
    return answers, xs


def fetch_and_decrypt(stores, row, meta, master, n, d, rng, tamper=None, max_attempts=200):
    """meta[row] = (version, group, period) held by the gateway.
    Returns dict: text or None, attempts, the answer set used."""
    answers, xs = private_fetch(stores, row, n, d, rng, tamper=tamper)
    version, group, period = meta[row]
    attempts = 0
    for B in decode_order(n, 2 * d + 1):
        attempts += 1
        vals = reconstruct([answers[k] for k in B], xs[list(B)])
        if np.any(vals > 255):
            continue
        blob = vals.astype(np.uint8).tobytes()
        try:
            return {"text": decrypt_doc(master, row, version, group, period, blob), "attempts": attempts, "used": list(B)}
        except ValueError:
            pass  # this answer set gave a forged or corrupted document; try the next one
        if attempts >= max_attempts:
            break
    return {"text": None, "attempts": attempts, "used": None}
