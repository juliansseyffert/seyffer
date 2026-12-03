"""Compare against known-good references:
- HKDF-SHA256: RFC 5869 Appendix A test cases 1 to 3
- AES-256-GCM: McGrew-Viega test cases (as shipped in BoringSSL's gcm_test.cc)
- Ed25519: RFC 8032 section 7.1 tests 1 and 2
- Finite-field maths: the independent `galois` library over GF(2^31 - 1)
"""
import json
import numpy as np
import galois
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from field import P, share, reconstruct, lagrange_at_zero, matmul_mod, mul, rand_field
from node_ops import refresh

h = bytes.fromhex
out = {}

# HKDF (RFC 5869)
hkdf_cases = [
    ("0b" * 22, "000102030405060708090a0b0c", "f0f1f2f3f4f5f6f7f8f9", 42,
     "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"),
    ("".join(f"{i:02x}" for i in range(0x00, 0x50)), "".join(f"{i:02x}" for i in range(0x60, 0xb0)),
     "".join(f"{i:02x}" for i in range(0xb0, 0x100)), 82,
     "b11e398dc80327a1c8e7f78c596a49344f012eda2d4efad8a050cc4c19afa97c59045a99cac7827271cb41c65e590e09"
     "da3275600c2f09b8367793a9aca3db71cc30c58179ec3e87c14c01d5c1f3434f1d87"),
    ("0b" * 22, "", "", 42, "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8"),
]
out["hkdf_rfc5869"] = [HKDF(algorithm=hashes.SHA256(), length=L, salt=h(s) if s else None, info=h(i)).derive(h(k)).hex() == okm
                       for k, s, i, L, okm in hkdf_cases]

# AES-256-GCM (McGrew-Viega test cases 13 to 18)
K2 = "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308"
PT = "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39"
gcm_cases = [
    ("00" * 32, "", "", "00" * 12, "", "530f8afbc74536b9a963b4f1c4cb738b"),
    ("00" * 32, "00" * 16, "", "00" * 12, "cea7403d4d606b6e074ec5d3baf39d18", "d0d1c8a799996bf0265b98b5d48ab919"),
    (K2, PT + "1aafd255", "", "cafebabefacedbaddecaf888",
     "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad",
     "b094dac5d93471bdec1a502270e3cc6c"),
    (K2, PT, "feedfacedeadbeeffeedfacedeadbeefabaddad2", "cafebabefacedbaddecaf888",
     "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662",
     "76fc6ece0f4e1768cddf8853bb2d551b"),
    (K2, PT, "feedfacedeadbeeffeedfacedeadbeefabaddad2", "cafebabefacedbad",
     "c3762df1ca787d32ae47c13bf19844cbaf1ae14d0b976afac52ff7d79bba9de0feb582d33934a4f0954cc2363bc73f7862ac430e64abe499f47c9b1f",
     "3a337dbf46a792c45e454913fe2ea8f2"),
    (K2, PT, "feedfacedeadbeeffeedfacedeadbeefabaddad2",
     "9313225df88406e555909c5aff5269aa6a7a9538534f7da1e4c303d2a318a728c3c0c95156809539fcf0e2429a6b525416aedbf5a0de6a57a637b39b",
     "5a8def2f0c9e53f1f75d7853659e2a20eeb2b22aafde6419a058ab4f6f746bf40fc0c3b780f244452da3ebf1c5d82cdea2418997200ef82e44ae7e3f",
     "a44a8266ee1c8eb0c8b5d4cf5ae9f19a"),
]
gcm_res = []
for k, p, a, n, c, t in gcm_cases:
    try:
        got = AESGCM(h(k)).encrypt(h(n), h(p), h(a) if a else None).hex()
        gcm_res.append(got == c + t)
    except Exception as e:
        gcm_res.append(f"error: {e}")
out["aes256_gcm_vectors"] = gcm_res

# Ed25519 (RFC 8032)
ed = [("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60", "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
       "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
      ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb", "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
       "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00")]
from cryptography.hazmat.primitives import serialization
res = []
for sk, pk, msg, sig in ed:
    key = Ed25519PrivateKey.from_private_bytes(h(sk))
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    res.append(pub == pk and key.sign(h(msg)).hex() == sig)
out["ed25519_rfc8032"] = res

# Finite field against galois
GF = galois.GF(P)
rng = np.random.default_rng(5)
xs = np.arange(1, 11, dtype=np.int64)
checks = {}
sec = rand_field(rng, 8)
sh = share(sec, 10, 3, rng)
ok_deg, ok_val = True, True
for j in range(8):
    poly = galois.lagrange_poly(GF(xs), GF(sh[:, j] % P))
    ok_deg &= poly.degree <= 3
    ok_val &= int(poly(GF(0))) == int(sec[j])
checks["shares_lie_on_degree_3_polynomial"] = bool(ok_deg)
checks["shares_rebuild_secret"] = bool(ok_val)
# our Lagrange coefficients vs galois interpolation of basis vectors
lam = lagrange_at_zero(xs[:4])
gl = [int(galois.lagrange_poly(GF(xs[:4]), GF(np.eye(4, dtype=np.int64)[i]))(GF(0))) for i in range(4)]
checks["lagrange_coefficients_match"] = [int(x) for x in lam] == gl
# matrix products
A = rand_field(rng, (40, 77)); B = rand_field(rng, (77, 9))
checks["matmul_matches_galois"] = bool(np.array_equal(matmul_mod(A, B), np.array(GF(A) @ GF(B), dtype=np.int64)))
# product of two sharings is a degree-2d sharing of the product
a, b = rand_field(rng, 1), rand_field(rng, 1)
sa, sb = share(a, 10, 3, rng), share(b, 10, 3, rng)
prod = mul(sa[:, 0], sb[:, 0])
poly = galois.lagrange_poly(GF(xs), GF(prod))
checks["product_sharing_degree_6"] = bool(poly.degree <= 6)
checks["product_sharing_value"] = int(poly(GF(0))) == int(GF(a[0]) * GF(b[0]))
# refresh adds a degree-3 sharing of zero
old = share(sec, 10, 3, rng)
new = np.stack(refresh(list(old), xs, 3, rng))
diff = galois.lagrange_poly(GF(xs), GF((new[:, 0] - old[:, 0]) % P))
checks["refresh_difference_is_degree_3_sharing_of_zero"] = bool(diff.degree <= 3 and int(diff(GF(0))) == 0)
# reconstruct from any 4 of 10
import itertools
checks["every_4_of_10_rebuild"] = all(np.array_equal(reconstruct([sh[i] for i in c], xs[list(c)]), sec)
                                      for c in itertools.combinations(range(10), 4))
out["finite_field_vs_galois"] = checks
json.dump(out, open("results/known_good.json", "w"), indent=2)
print(json.dumps(out, indent=2))
