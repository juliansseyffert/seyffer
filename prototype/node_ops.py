"""Operations on the server set: find lying servers, find a server that
tampered with the resharing, give a replacement server its shares without
anyone seeing the data, and refresh all shares (proactive secret sharing).
"""
import numpy as np
from field import P, share, reconstruct, decode_order


def identify_liars(answers, xs, degree, verify, max_attempts=300):
    """answers[k]: server k's output share (a polynomial of `degree`).
    verify(value) -> bool is the client's check (Freivalds or AEAD).
    Returns (value, liars). Finds one passing set, then tests each other
    server by swapping it into that set (one extra check per server)."""
    n = len(answers)
    k = degree + 1
    good, value, tries = None, None, 0
    for B in decode_order(n, k):
        tries += 1
        v = reconstruct([answers[j] for j in B], xs[list(B)])
        if verify(v):
            good, value = list(B), v
            break
        if tries >= max_attempts:
            return None, None, tries
    liars = []
    for j in range(n):
        if j in good:
            continue
        test = good[:-1] + [j]
        v = reconstruct([answers[t] for t in test], xs[test])
        tries += 1
        if not verify(v):
            liars.append(j)
    return value, sorted(liars), tries


def identify_mac_cheater(run, n, d):
    """run(answer_set) -> True if the MAC check passed with that answering set.
    Searches for a passing answering set, then tests each excluded server by
    swapping it in. Returns (suspects, number_of_reruns)."""
    k = 2 * d + 1
    reruns = 0
    good = None
    for B in decode_order(n, k):
        reruns += 1
        if run(list(B)):
            good = list(B)
            break
        if reruns > 60:
            return None, reruns
    suspects = []
    for j in range(n):
        if j in good:
            continue
        reruns += 1
        if not run(good[:-1] + [j]):
            suspects.append(j)
    return suspects, reruns


def recover_share(helper_shares, helper_xs, x_new, d, rng):
    """d + 1 helpers give a new server its share f(x_new) of every value.
    Each helper first adds a random mask; the masks come from polynomials
    that vanish at x_new, so they cancel in the sum and each message the new
    server receives looks random on its own."""
    m = len(helper_xs)
    if m != d + 1:
        raise ValueError("need exactly d + 1 helpers")
    hx = [int(x) for x in helper_xs]
    # Lagrange coefficients for evaluating at x_new from the helper points
    lam = []
    for j, xj in enumerate(hx):
        num, den = 1, 1
        for k, xk in enumerate(hx):
            if k != j:
                num = num * (x_new - xk) % P
                den = den * (xj - xk) % P
        lam.append(num * pow(den, P - 2, P) % P)
    shape = np.asarray(helper_shares[0]).shape
    masks = [np.zeros(shape, dtype=np.int64) for _ in range(m)]
    for j in range(m):
        # helper j: random degree-d polynomial g_j with g_j(x_new) = 0, evaluated at helper points
        coeffs = rng.integers(0, P, size=(d,) + shape, dtype=np.int64)      # g_j(x) = sum_t c_t (x^(t+1) - x_new^(t+1))
        for k, xk in enumerate(hx):
            val = np.zeros(shape, dtype=np.int64)
            for t in range(d):
                diff = (pow(xk, t + 1, P) - pow(x_new, t + 1, P)) % P
                val = (val + coeffs[t] * diff) % P
            masks[k] = (masks[k] + val) % P
    messages = [(int(lam[k]) * ((np.asarray(helper_shares[k]) + masks[k]) % P)) % P for k in range(m)]
    new_share = np.zeros(shape, dtype=np.int64)
    for msg in messages:
        new_share = (new_share + msg) % P
    return new_share, messages


def refresh(shares, xs, d, rng):
    """Every server deals a random sharing of zero and everyone adds what they
    receive. Values are unchanged; any old share is now useless with new ones."""
    shares = [np.asarray(s, dtype=np.int64) for s in shares]
    n = len(shares)
    total = [s.copy() for s in shares]
    for dealer in range(n):
        z = share(np.zeros_like(shares[0]), n, d, rng, xs=xs, zero_constant=True)
        for k in range(n):
            total[k] = (total[k] + z[k]) % P
    return total
