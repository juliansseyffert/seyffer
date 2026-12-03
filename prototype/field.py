"""Field arithmetic and Shamir secret sharing over p = 2^31 - 1.

Prototype note: share randomness comes from numpy's PCG64, which is NOT a
cryptographic generator. A deployment must use a CSPRNG (os.urandom /
ChaCha20 / AES-CTR) for every random value below.
"""
import numpy as np

P = (1 << 31) - 1          # Mersenne prime; 2^31 = 1 mod P, so 2^32 = 2 mod P
SCALE_BITS = 12            # fixed-point scale for unit-norm embedding coordinates
MASK16 = (1 << 16) - 1


def check_field(A, name="value"):
    """Reject anything that is not an integer array with every entry in [0, P)."""
    A = np.asarray(A)
    if A.dtype.kind not in "iu":
        raise ValueError(f"{name}: expected integers, got {A.dtype}")
    if A.size and (A.min() < 0 or A.max() >= P):
        raise ValueError(f"{name}: entries must lie in [0, P)")
    return A.astype(np.int64, copy=False)


def check_points(xs, count=None):
    """Server points must be distinct integers in [1, P). Point 0 would hand out the secret."""
    xs = [int(x) for x in xs]
    if any(x <= 0 or x >= P for x in xs):
        raise ValueError("server points must lie in [1, P); 0 is the secret itself")
    if len(set(xs)) != len(xs):
        raise ValueError("server points must be distinct")
    if count is not None and len(xs) != count:
        raise ValueError(f"expected {count} points, got {len(xs)}")
    return xs


def rand_field(rng, shape):
    return rng.integers(0, P, size=shape, dtype=np.int64)


def encode(x, bits=SCALE_BITS):
    """Float array -> field elements (two's-complement style, negatives as P - |v|)."""
    v = np.rint(np.asarray(x, dtype=np.float64) * (1 << bits)).astype(np.int64)
    return v % P


def decode(v, bits=2 * SCALE_BITS):
    """Field elements -> signed floats (for scores, scale is 2 * SCALE_BITS)."""
    v = np.asarray(v, dtype=np.int64) % P
    v = np.where(v > P // 2, v - P, v)
    return v / float(1 << bits)


def share(secret, n, d, rng, xs=None, zero_constant=False):
    """Shamir-share every entry of `secret` with a random degree-d polynomial.

    Returns an array of shape (len(xs),) + secret.shape; server j gets f(xs[j]).
    zero_constant=True ignores the secret and shares 0 (used for refresh masks).
    """
    secret = np.asarray(secret, dtype=np.int64) % P
    if xs is None:
        xs = np.arange(1, n + 1, dtype=np.int64)
    check_points(xs)
    if d >= len(xs):
        raise ValueError("degree must be below the number of servers")
    out = np.empty((len(xs),) + secret.shape, dtype=np.int64)
    const = np.zeros_like(secret) if zero_constant else secret
    if d == 0:
        out[:] = const
        return out
    coeffs = rand_field(rng, (d,) + secret.shape)      # c_1 .. c_d
    for idx, x in enumerate(xs):
        acc = coeffs[d - 1].copy()
        for k in range(d - 2, -1, -1):
            acc = (acc * int(x) + coeffs[k]) % P
        out[idx] = (acc * int(x) + const) % P
    return out


def lagrange_at_zero(xs):
    xs = check_points(xs)
    lam = []
    for j, xj in enumerate(xs):
        num, den = 1, 1
        for k, xk in enumerate(xs):
            if k != j:
                num = num * xk % P
                den = den * (xk - xj) % P
        lam.append(num * pow(den, P - 2, P) % P)
    return np.array(lam, dtype=np.int64)


def reconstruct(shares, xs):
    """Interpolate at 0 from len(xs) shares (exactly enough for the degree used)."""
    if len(shares) != len(xs):
        raise ValueError(f"{len(shares)} shares but {len(xs)} points")
    lam = lagrange_at_zero(xs)
    acc = np.zeros(np.asarray(shares[0]).shape, dtype=np.int64)
    for l, s in zip(lam, shares):
        acc = (acc + (int(l) * (np.asarray(s, dtype=np.int64) % P)) % P) % P
    return acc


def consistent(shares, xs, degree):
    """True if all given shares lie on one polynomial of the stated degree."""
    k = degree + 1
    base = reconstruct_at(shares[:k], xs[:k], xs[k:])
    return all(np.array_equal(b % P, np.asarray(s) % P) for b, s in zip(base, shares[k:]))


def reconstruct_at(shares, xs, targets):
    """Evaluate the interpolating polynomial through (xs, shares) at each target x."""
    xs = [int(x) for x in xs]
    out = []
    for t in targets:
        t = int(t)
        acc = np.zeros(np.asarray(shares[0]).shape, dtype=np.int64)
        for j, xj in enumerate(xs):
            num, den = 1, 1
            for k, xk in enumerate(xs):
                if k != j:
                    num = num * (t - xk) % P
                    den = den * (xj - xk) % P
            lj = num * pow(den, P - 2, P) % P
            acc = (acc + (lj * (np.asarray(shares[j]) % P)) % P) % P
        out.append(acc)
    return out


def matmul_mod(A, B):
    """Exact (A @ B) mod P for int64 arrays with entries in [0, P).

    Splits each operand into 16-bit pieces and multiplies in float64; every
    partial sum stays below 2^53 as long as the inner dimension is < 2^21.
    """
    A = check_field(A, "left operand")
    B = check_field(B, "right operand")
    inner = A.shape[-1]
    if inner >= (1 << 21):
        raise ValueError("inner dimension too large for exact float64 pieces")
    A0 = (A & MASK16).astype(np.float64)
    A1 = (A >> 16).astype(np.float64)
    B0 = (B & MASK16).astype(np.float64)
    B1 = (B >> 16).astype(np.float64)
    c00 = (A0 @ B0).astype(np.int64) % P
    c11 = (A1 @ B1).astype(np.int64) % P
    mid = ((A0 @ B1).astype(np.int64) + (A1 @ B0).astype(np.int64)) % P
    return (c11 * 2 + (mid << 16) % P + c00) % P


class PreSplit:
    """Stored matrix kept as two float64 16-bit pieces, split once at upload.

    Costs twice the memory of int64 storage but removes the per-query
    conversion, so each query is two BLAS passes over the stored rows.
    """

    def __init__(self, A):
        A = check_field(A, "stored matrix")
        self.A0 = (A & MASK16).astype(np.float64)
        self.A1 = (A >> 16).astype(np.float64)
        self.shape = A.shape

    def matmul(self, B, chunk=20000):
        B = check_field(B, "query")
        if B.shape[0] != self.shape[1]:
            raise ValueError("query length does not match stored rows")
        vec = B.ndim == 1
        Bm = B[:, None] if vec else B
        cols = Bm.shape[1]
        Bs = np.concatenate([(Bm & MASK16), (Bm >> 16)], axis=1).astype(np.float64)
        outs = []
        for s in range(0, self.shape[0], chunk):
            X0 = (self.A0[s:s + chunk] @ Bs).astype(np.int64) % P   # [A0B0 | A0B1]
            X1 = (self.A1[s:s + chunk] @ Bs).astype(np.int64) % P   # [A1B0 | A1B1]
            c00, c01 = X0[:, :cols], X0[:, cols:]
            c10, c11 = X1[:, :cols], X1[:, cols:]
            mid = (c01 + c10) % P
            outs.append((c11 * 2 + (mid << 16) % P + c00) % P)
        out = np.concatenate(outs)
        return out[:, 0] if vec else out


def mul(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if a.size and (a.min() < 0 or a.max() >= P):
        a = a % P
    if b.size and (b.min() < 0 or b.max() >= P):
        b = b % P
    return (a.astype(np.int64) * b.astype(np.int64)) % P


def decode_order(n, k):
    """Answer sets to try: the default set, then sets leaving out one server,
    then every other combination. One liar is passed over in at most n + 1 tries."""
    import itertools
    seen = set()
    first = tuple(range(k))
    seen.add(first); yield first
    for j in range(n):
        others = [x for x in range(n) if x != j]
        if len(others) >= k:
            B = tuple(others[:k])
            if B not in seen:
                seen.add(B); yield B
    for B in itertools.combinations(range(n), k):
        if B not in seen:
            seen.add(B); yield B
