# Seyffer design notes

Status: draft for review, 2 December 2026. Research prototype. Nothing here is a proof, and nothing has been reviewed outside the
project. Where a statement rests on measurements, the measurement was made on synthetic data or on a public text collection (see
"What was measured") and the scripts are in `tests/` and `benchmarks/`. None of the mathematics is new: Shamir sharing, secure
multiplication on shares, Freivalds' check, proactive refresh and verifiable sharing are standard. The contribution, if there is
one, is how they are combined for searching embeddings across independent custodians.

## 1. The problem

AI search turns every text into an embedding, a list of numbers whose geometry captures meaning. Stored embeddings can be turned
back into text (published inversion attacks recover much of it), so a store of embeddings is a store of the data. Seyffer asks:
can independent custodians store and search embeddings so that no single custodian, nor any small group, can read the data, the
queries, the permissions or the results?

## 2. Parties and what each sees

| Party | Holds | Sees |
|---|---|---|
| Owner (one time) | the plain rows, group of each row | everything it put in |
| Custodians (n of them, independent) | Shamir shares of every row, of every row's one-hot group tag, and of each query and permission vector | only random-looking numbers; the number of rows, groups and dimensions; when and how often queries arrive; answer sizes |
| Gateway (the customer's trusted system) | the user's permissions, the secret check key and table, the current document keys | one score per row the user may search, unless it releases less |
| Observers on the network | nothing | volume and timing |

Any `deg` custodians together learn nothing about the stored data (S1). `deg + 1` can read the stored rows. The deployment rule that
follows is independence: separate organisations, separate cloud accounts, separate control planes, separate administrators.

## 3. The search

For stored row `row_i`, group tag `tag_i` (one-hot over G groups), query `q` and permission vector `u` (1 for groups the user may search):

    A_i = <row_i, q>         how well the row matches
    B_i = <tag_i, u>         1 if the user may see the row, else 0
    score_i = B_i * A_i

Everything is a number modulo p = 2^31 - 1, shared with polynomials of degree `deg` at points 1..n. Each custodian computes its share
of `A_i` and `B_i` locally (degree 2·deg each) and multiplies them (degree 4·deg). It sends one vector. The gateway opens from
4·deg + 1 answers and uses the others as checks. No messages pass between custodians.

| n | deg | Answers needed | Colluders that can read stored rows | May fail or lie |
|---|---|---|---|---|
| 10 | 2 | 9 | 3 | 1 |
| 7 | 1 | 5 | 2 | 2 |
| 9 | 2 | 9 | 3 | 0 |
| 13 | 3 | 13 | 4 | 0 |

(The code enforces n >= 4·deg + 1. With fewer answers the opened scores are silently wrong, so the parameters refuse them.)

**Every row is scored on every query.** Scanning only the nearest clusters would be faster and was tested: the set of clusters a
custodian is asked to scan reveals what the query is about (section 7). Rows the user may not see score exactly zero.

## 4. Cheating custodians: why the first design leaked

Version 1 of this project computed one score per (row, group), reduced the degree by resharing among the custodians, and only
then multiplied by the hidden group tags. A custodian that followed the protocol up to the resharing and then added a small error
to one (row, group) entry passed the pre-reduction consistency check. After the tag multiplication the error survived only if the
row belonged to that group. The gateway's secret check then failed only in that case, and the failure (and the retry it caused)
told the cheater whether the row was in the group. On the original code: the gateway rejected 100 percent of tampered answers
when the row was in the group and 0 percent when it was not; a cheater guessed the hidden layout with 100 percent accuracy.
Controls (a corrupted stored share, an error in the final answer) were rejected 100 percent of the time in both cases, so the
leak was specific to errors introduced before the tag multiplication. The original code is not included; a replica rebuilt from the
project notes, which reproduces the leak, is in `prototype/v1_replica.py` with the test `prototype/test_v1_leak.py`.

**The fix, as implemented here (the "no-talk" search).** There is no resharing step. Each custodian's answer is a function of its
own shares only. A custodian's shares are uniformly random given the secret, so any error it adds is independent of the hidden
data, and the gateway's reaction cannot depend on the hidden group. `tests/test_cheating.py` checks this on 10 custodians (one
spare) and on 9 custodians (no spare, so only the gateway's secret check can catch the cheater), for four kinds of tampering and
for a coalition of `deg` cheaters, on rows the user may and may not see: the gateway rejected in every case. These tests are
evidence for the stated attacks, not a proof; adaptive strategies across many queries, coalitions larger than `deg`, and
network-level behaviour are not covered.

**Cost.** No-talk search needs n >= 4·deg + 1 custodians and lowers the secrecy threshold (10 custodians: 3 colluders can read,
instead of 4 for a design with n >= 2·deg + 1). An alternative design keeps the higher threshold by carrying every value also under
secret MAC keys and checking a masked random combination before any output (the technique of SPDZ-wise Shamir sharing, Chida et
al., CRYPTO 2018). That variant is implemented in `prototype/v2_search.py` (research code, not in the packaged library). In its
tests a cheating custodian that tampers during the reshare learned the hidden layout with accuracy 1.0 when the tamper check was
switched off and 0.5 (chance) with it on, over 40 trials per attack, including a coalition of 3 and an attacker guessing the MAC
key. With 10 custodians that variant needs 4 to read stored rows and tolerates 3 failures. Neither variant has a written
proof.

## 5. The gateway's secret check

`verify.py` implements a Freivalds-style check: for a secret random vector r that never leaves the gateway, r · scores must equal
the sum over groups of <W_g, u_g q>, where W_g = sum of r_i · row_i over the rows of group g. The gateway stores W (G x D numbers
per check). A wrong score vector passes only if its error is orthogonal to r: probability 1/p per check, whatever the custodians
know or do, because they never see r or W. Two checks give about 2^-62. The technique is Slalom's (arXiv 1806.03287); it is cited
here, not claimed. Updating a row requires the gateway to update W.

## 6. Private fetch

`fetch.py`: payloads (for example encrypted documents) are stored in full at every custodian. The client hides which row it wants
by sending shares of a two-coordinate one-hot index (row = a·n2 + b). Up to `deg` colluders see random numbers. Timing and volume
are not hidden.

## 7. What was measured (and how much to trust it)

All results are from the project notebooks; the scripts in `tests/` and `benchmarks/` reproduce the ones marked.

| Finding | Number | Where | Caveats |
|---|---|---|---|
| Scanning only the nearest clusters leaks the query topic | A custodian guessed the topic of a query from the probe set 0.72 to 0.83 of the time (chance 0.10) when the nearest 1 to 3 of 64 clusters were scanned, on three real embedding models; random decoys were undone by repeating a query (0.75 to 0.82); the partition itself leaked the topic of stored documents at 0.73 to 0.83 | `benchmarks/real_embeddings_study.py` | 10 Reuters topics, observer with 20 labelled queries per topic, one run per setting, standard error about 0.025 |
| Fewer dimensions | Keeping 67 percent of the dimensions (owner-side PCA) kept recall at 10 between 0.979 and 0.998; 50 percent kept 0.943 to 0.990 | same | Agreement with the same model's full-dimension search over about 7,000 documents, not answer quality on real questions; effect of PCA on leakage not measured |
| Exact share scan on a GPU | Exact in 6 of 6 runs; 2.55 ms per query for 100,000 rows with 64 queries per pass (Tesla T4, float64 limbs) | same | Scan step only; random shares; no network; a T4 is slow at float64 |
| Exact share scan on a CPU | About 0.19 microseconds per text per query, 2 cores, 64 queries per pass | project notebook 18 | Scan step only |
| Cheating custodians against the no-talk search | Rejected in every trial (four tamper kinds, coalition of `deg`), same reaction whatever the hidden bit | `tests/test_cheating.py` | Stated attacks only |
| Prototype fuzzing | 300 malformed inputs at each of 8 entry points: 0 silent wrong answers and 0 crashes after input checks were added; before, 6 of the 8 gave silent wrong answers or crashed | `prototype/fuzz_test.py` | Our own fuzzer; a bug it cannot generate is not found |
| Prototype against standard test vectors | HKDF-SHA256 (RFC 5869) 3 of 3, AES-256-GCM 6 of 6, Ed25519 (RFC 8032) 2 of 2; sharing, Lagrange weights, products and refresh agree with the independent `galois` library; a second independent implementation of the node maths agreed on 600 random cross-checks | `prototype/test_known_good.py`, `prototype/test_nversion.py` | Checks the code against known answers, not the design |
| Insider extraction through answers | With full scores an insider rebuilt every stored vector in about 770 queries; one chosen row in about 2,000 queries with top-10 scores | project notebook 16 | Synthetic vectors; the control is query governance at the gateway, which is in `prototype/gateway.py` only |

## 8. Research prototype only, or not code at all

The first five items below, and the independence checker and release signing named in the deployment rules, are implemented in
`prototype/` as research code and tested there against stated attacks; none is in the packaged `seyffer/` library. Everything else
here (hardware keys, mutual TLS, post-quantum key exchange, the model's placement) is a requirement or future work with no code,
or a policy check that tests a rule without enforcing it.

- **Documents:** authenticated encryption (AES-256-GCM) binding each document to its row, version, group and period, with keys derived per group and period.
- **Share refresh:** each custodian adds a share of a random sharing of zero every period, so stolen shares go stale; old shares must be deleted everywhere after a refresh; replacing a custodian uses share recovery.
- **Master-key split:** Pedersen verifiable sharing among key officers.
- **Output re-randomisation:** adding a zero sharing to the answers before the gateway opens them.
- **Governance at the gateway:** top-10 ids only, a daily query budget, a detector for runs of near-identical queries.
- **Deployment rules:** independent operators checked by an independence checker; hardware keys for staff; reviewed, reproducible, signed releases rolled out to few custodians at a time; mutual TLS between nodes; post-quantum hybrid key exchange (for example ML-KEM) on every connection, so that traffic recorded today cannot be decrypted by a future quantum computer. The shares themselves do not depend on a hard mathematical problem, but the links do.
- **The model:** the language model that reads retrieved text must run inside the customer's systems or on attested hardware; plain text exists there.

## 9. Known weaknesses and open problems

1. **Collusion.** `deg + 1` custodians can read the stored rows. So can one shared cloud account, control plane or administrator across several custodians. Independence is an organisational rule, not mathematics.
2. **What the gateway releases.** Scores leak vectors to anyone who can ask enough questions. Governance slows this and misses widely spread probes.
3. **Access patterns.** Scoring every row hides which rows matched from the custodians. If the system returns linkable ids to users or logs them, published leakage-abuse attacks on encrypted vector search (for example arXiv 2611.27174) apply to what is returned.
4. **Timing, sizes and aborts** are visible; any custodian can force a search to fail.
5. **Plain text** exists at the AI model and wherever keys live; a planted document can try to steer the model.
6. **No proof and no outside review.** A simulation-based proof against `deg` malicious custodians (leakage: numbers of rows, groups, dimensions; number and timing of queries; abort events) is the missing piece. The no-talk argument above is a sketch.
7. **Encoding.** Fixed-point encoding with scale 2^12 is checked for overflow but its effect on ranking was measured only on synthetic clusters.
8. **Not tested:** vector-to-vector translation attacks across different embedding models on stored shares, real networks, secure hardware, larger corpora, a full second independent implementation (`prototype/field_alt.py` re-implements only the node maths).

## 10. Related work

Shamir (1979), secret sharing. Ben-Or, Goldwasser and Wigderson (1988), computing on shares. Freivalds (1977) and Slalom (Tramer and
Boneh, arXiv 1806.03287), verifying a matrix product with a secret random vector. Chida et al. (CRYPTO 2018), SPDZ-wise Shamir
sharing. Herzberg et al. (1995), proactive secret sharing. Pedersen (1991), verifiable secret sharing. Cramer, Damgard and Ishai
(2005), pseudo-random secret sharing. Other approaches to private vector search (property-preserving encryption, homomorphic
encryption, trusted hardware) make different trade-offs and have their own documented leakage, for example the attack on
scale-and-perturb encryption by Fuchsbauer et al. (ePrint 2026/2570) and the leakage-abuse attacks in arXiv 2611.27174. Seyffer
has not been compared with any of those products in an experiment.
