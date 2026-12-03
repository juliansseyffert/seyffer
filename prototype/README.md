# Seyffer research prototype (v2)

Research code for the ideas in [`../DESIGN.md`](../DESIGN.md). It is the more complete, less polished companion to the packaged library in `seyffer/`: it contains the checked search variants and the operational layers around them. Not production code, not reviewed by anyone outside the project, and not a proof. Everything here was checked by the same people and tools that wrote it.

## Two search variants

| Variant | Servers talk to each other during a search? | With 10 servers | Needs |
|---|---|---|---|
| **No-talk** (`v2_ni_query`) | No | Any 2 learn nothing, 3 can read stored rows, 9 answers open a search, 1 may fail | n ≥ 4d + 1 |
| **MAC-checked** (`v2_mac_query`) | Yes (one reshare round) | Any 3 learn nothing, 4 can read stored rows, 3 may fail; any tampering aborts the query | n ≥ 2d + 1 |

The packaged library in `seyffer/` implements the no-talk variant. This folder has both. Which one should be the default is not decided.

An earlier design (`v1_replica.py`, rebuilt from the project notes) hid the layout of the groups from honest servers but leaked it to a single cheating server: a planted error survived only for rows in the probed group, so whether the gateway asked for a retry told the server which group a row belonged to (a selective-failure attack). `test_v1_leak.py` shows it, and `test_v2.py` shows that both v2 variants close it. v1 is kept here only because the leak test needs it and v2 reuses its client key.

## What is here

| File | What it does |
|---|---|
| `field.py` | Arithmetic mod p = 2^31 − 1, Shamir sharing, exact matrix products (16-bit pieces in float64), input validation |
| `v1_replica.py` | The earlier search design, for the leak test (see above) |
| `v2_search.py` | One query plus a hidden access bit per row; no-talk and MAC-checked variants; output re-randomisation |
| `docs_fetch.py` | Documents: AES-256-GCM bound to row, version, group and period; HKDF keys per group and period; private fetch from shares |
| `node_ops.py` | Find lying servers, find a server that tampers with the resharing, blind share recovery for a replacement, proactive refresh |
| `vss.py` | Pedersen verifiable sharing of the master key on P-256 |
| `release_guard.py` | Signed releases (maintainer quorum), independent rebuild check, no rollback, staggered rollout waves |
| `independence.py` | Finds the cheapest set of compromises that reaches the threshold for a set of node manifests |
| `field_alt.py` | A second, independently written implementation of the node maths |
| `gateway.py` | Model placement policy, transcript crypto-shredding, top-k release, query budget, probing detector |
| `fuzz_test.py` | Malformed-input fuzzing of every entry point |
| `check_results.py` | Turns every expected result into a pass/fail rule (`run_all.sh` ends with it) |
| `mutate.py` | Plants 25 deliberate faults one at a time and checks that the tests catch them (about 15 minutes) |
| `test_properties.py`, `test_known_good.py` | Privacy properties; official HKDF, AES-GCM and Ed25519 test vectors and the `galois` finite-field library |
| `test_*.py`, `bench.py` | Tests and a benchmark |

## Running it

```
pip install numpy scipy cryptography galois
sh run_all.sh
```

`run_all.sh` takes about 7 minutes on 2 cores, writes `results/`, and ends with `ALL CHECKS PASS` or a list of failed rules. Run `python3 mutate.py` separately for the fault-injection check.

## Prototype shortcuts (must change before any deployment)
- Randomness comes from numpy PCG64, which is not cryptographic. Use a CSPRNG everywhere.
- Zero sharings (refresh, output re-randomisation), the MAC check's random coefficients and the MAC keys are produced by a single dealer in the tests. In a deployment every server deals its part (refresh), pseudo-random secret sharing supplies zero sharings, the coefficients come from a coin toss after the reshare, and the owner keeps the MAC keys in a hardware module or the servers compute r·row on shares.
- All servers run in one process; the network is not simulated in the tests, only counted.
- Rows belong to exactly one access group.
- Elliptic-curve code is not constant time.
- Secure hardware, quantum-safe connections and the deployment rules are not code; `gateway.py` and `release_guard.py` check policies, they do not enforce them.

## What would make this a result rather than a prototype
A written simulation-based security proof of both variants, a cryptographer's review of the MAC instantiation and the zero-sharing step, a real multi-machine test, and an outside audit. See the "Not covered" list in `../DESIGN.md`.
