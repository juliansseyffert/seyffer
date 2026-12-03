"""Pedersen verifiable secret sharing of the owner's master key on NIST P-256.

Each key officer can check their own share against public commitments,
without learning anything about the key (Pedersen commitments hide
perfectly). A dealer who hands out inconsistent shares, or an officer who
later presents a wrong share, is caught. The second generator H is derived
by hashing to the curve, so nobody knows its discrete log with respect to G.

Point arithmetic is plain Python (affine coordinates) and is cross-checked
against the `cryptography` library's P-256 implementation in the tests.
Prototype only: not constant time.
"""
import hashlib
import os

p = 2**256 - 2**224 + 2**192 + 2**96 - 1
a = p - 3
b = 0x5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b
n = 0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551
Gpt = (0x6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296,
       0x4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5)
O = None


def on_curve(Pt):
    if Pt is None:
        return True
    x, y = Pt
    return (y * y - (x * x * x + a * x + b)) % p == 0


def add(P1, P2):
    if P1 is None: return P2
    if P2 is None: return P1
    x1, y1 = P1; x2, y2 = P2
    if x1 == x2 and (y1 + y2) % p == 0:
        return None
    if P1 == P2:
        l = (3 * x1 * x1 + a) * pow(2 * y1, p - 2, p) % p
    else:
        l = (y2 - y1) * pow(x2 - x1, p - 2, p) % p
    x3 = (l * l - x1 - x2) % p
    return (x3, (l * (x1 - x3) - y1) % p)


def mult(k, Pt):
    k %= n
    R = None
    while k:
        if k & 1:
            R = add(R, Pt)
        Pt = add(Pt, Pt)
        k >>= 1
    return R


def hash_to_curve(seed: bytes):
    ctr = 0
    while True:
        x = int.from_bytes(hashlib.sha256(seed + ctr.to_bytes(4, "big")).digest(), "big") % p
        rhs = (x * x * x + a * x + b) % p
        y = pow(rhs, (p + 1) // 4, p)                  # p = 3 mod 4
        if y * y % p == rhs:
            return (x, y)
        ctr += 1


Hpt = hash_to_curve(b"seyffer/v2/pedersen-H")


def rand_scalar():
    return int.from_bytes(os.urandom(48), "big") % n


def deal(secret, t, m):
    """Split `secret` (an integer mod n) so any t of m officers recover it."""
    f = [secret % n] + [rand_scalar() for _ in range(t - 1)]
    g = [rand_scalar() for _ in range(t)]
    commits = [add(mult(f[i], Gpt), mult(g[i], Hpt)) for i in range(t)]
    shares = {}
    for j in range(1, m + 1):
        s = sum(f[i] * pow(j, i, n) for i in range(t)) % n
        r = sum(g[i] * pow(j, i, n) for i in range(t)) % n
        shares[j] = (s, r)
    return shares, commits


def verify(j, share, commits):
    if not isinstance(j, int) or not 1 <= j < n:
        raise ValueError("officer id must be a positive integer (0 would be the key itself)")
    s, r = share
    if not (0 <= s < n and 0 <= r < n):
        raise ValueError("share values must lie in [0, n)")
    lhs = add(mult(s, Gpt), mult(r, Hpt))
    rhs = None
    for i, C in enumerate(commits):
        rhs = add(rhs, mult(pow(j, i, n), C))
    return lhs == rhs


def recover(shares):
    """shares: dict officer -> (s, r). Lagrange at 0 mod n."""
    ids = list(shares)
    total = 0
    for j in ids:
        num, den = 1, 1
        for k in ids:
            if k != j:
                num = num * k % n
                den = den * (k - j) % n
        total = (total + shares[j][0] * num * pow(den, n - 2, n)) % n
    return total
