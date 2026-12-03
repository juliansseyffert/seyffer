import json, itertools, os
from cryptography.hazmat.primitives.asymmetric import ec
import vss

out = {}
# cross-check our curve arithmetic against the library
ok = True
for _ in range(5):
    k = vss.rand_scalar() or 1
    pub = ec.derive_private_key(k, ec.SECP256R1()).public_key().public_numbers()
    ok &= vss.mult(k, vss.Gpt) == (pub.x, pub.y)
out["curve_matches_library"] = bool(ok)
out["H_on_curve"] = vss.on_curve(vss.Hpt)
out["n_times_G_is_infinity"] = vss.mult(vss.n, vss.Gpt) is None or vss.add(vss.mult(vss.n - 1, vss.Gpt), vss.Gpt) is None

master = vss.rand_scalar()
shares, commits = vss.deal(master, t=3, m=5)
out["all_honest_shares_verify"] = all(vss.verify(j, s, commits) for j, s in shares.items())
out["every_3_of_5_recover"] = all(vss.recover({j: shares[j] for j in c}) == master for c in itertools.combinations(range(1, 6), 3))
out["any_2_recover"] = any(vss.recover({j: shares[j] for j in c}) == master for c in itertools.combinations(range(1, 6), 2))
bad = (shares[2][0] + 1, shares[2][1])
out["tampered_share_rejected"] = not vss.verify(2, bad, commits)
# a dealer that hands officer 4 a share from a different polynomial
other, _ = vss.deal(vss.rand_scalar(), 3, 5)
out["dealer_inconsistent_share_rejected"] = not vss.verify(4, other[4], commits)
json.dump(out, open("results/vss.json", "w"), indent=2)
print(json.dumps(out, indent=2))
