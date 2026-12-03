# Seyffer

Let AI search your most sensitive text **without any single server, or any small group of servers, being able to read it.**

Seyffer splits each text embedding (the list of numbers an AI model turns a text into) into Shamir secret shares held by several
independent custodians. A user's question is split the same way. The custodians compute search scores on their shares, never
see a question, a score, a permission or a document's group, and the user's gateway rebuilds the result and checks it with a
secret key that no custodian has.

> **Status: research prototype.** No outside review, no written security proof, synthetic data, one machine, no network layer.
> Do not use it to protect real data. Read [DESIGN.md](DESIGN.md) for what is claimed, what is measured, what is only a rule and
> what is still open. Parts of the design and the code were developed with the help of AI tools; every claim should be checked
> by a human cryptographer before anyone relies on it.

## What is in this repository

| Module | What it does |
|---|---|
| `seyffer/field.py` | Arithmetic modulo p = 2^31 - 1, Shamir sharing, interpolation, input checks (out-of-range inputs raise instead of giving silent wrong answers) |
| `seyffer/scan.py` | Exact inner products on shares using floating-point matrix products on 16-bit limbs |
| `seyffer/encode.py` | Fixed-point encoding of unit-length embeddings and decoding of scores, with an overflow guard |
| `seyffer/search.py` | The "no-talk" search: custodians multiply their own shares and answer once; the gateway opens from 4·deg + 1 answers and checks the rest |
| `seyffer/verify.py` | The gateway's secret Freivalds-style check (technique from Slalom, not ours) |
| `seyffer/fetch.py` | Private fetch: get a stored payload without the custodians learning which one |
| `tests/` | 54 tests, including cheating-custodian tests that must fail if the check is removed |
| `benchmarks/` | The real-embedding study (three models, GPU scan, fewer dimensions, the cluster-scan leak test) |
| `prototype/` | Research code, separate from the library: the MAC-checked search variant, document encryption, node replacement and share refresh, the master-key split, release signing, the independence checker, gateway controls, fuzzing and fault-injection tests. Start with [prototype/README.md](prototype/README.md) |

In `prototype/` only (research code, flat modules, its own tests): document encryption, share refresh, the master-key split,
the MAC-checked variant of the search, output re-randomisation, the query budget and probing detector, the independence checker
and release signing. Not code anywhere: transport security (including post-quantum key exchange), secure hardware and the
deployment rules; the prototype's checkers test policies, they do not enforce them.

## Quick start

```bash
pip install -e ".[dev]"
pytest                      # 54 tests, under a few seconds
python examples/demo.py     # toy end-to-end run, including a cheating custodian
```

```python
import numpy as np
from seyffer import Params, share_database, share_query, custodian_scores, open_scores, encode, decode_scores

params = Params(n=10, deg=2)   # 10 custodians; any 2 learn nothing; any 3 could read stored rows; 9 answers open a search
rng = np.random.default_rng(0)
stores = share_database(encode(rows), groups, num_groups, params, rng)          # owner: one Store per custodian
qshares = share_query(encode(query)[0], allowed, params, rng)                    # gateway: shares of query and permissions
answers = {j: custodian_scores(stores[j - 1], qshares[j - 1]) for j in range(1, 11)}   # each custodian, locally
scores, consistent = open_scores(answers, params)                                # gateway
```

## What the design gives, and what it costs

- **Secrecy:** any `deg` custodians see only uniformly random numbers (Shamir 1979). `deg + 1` colluding custodians can read the
  stored rows, so custodians must be independent organisations with independent infrastructure.
- **Hidden layout and permissions:** every row is scored on every query, and the user's permissions are shared too, so custodians
  learn neither which rows matched nor which group a row is in.
- **Cheating custodians:** the first design of this project leaked the hidden layout to one cheating custodian (see DESIGN.md).
  The no-talk search removes the step where that happened. The tests in `tests/test_cheating.py` check that the gateway reacts
  identically whatever the hidden bit is. `prototype/` also has a second fix that keeps the higher secrecy threshold (4 of 10
  instead of 3) by checking a hidden tamper code before any output.
- **Wrong answers:** a wrong score vector passes the gateway's check with probability at most 1/p per check (two checks: about 2^-62).
- **Cost:** at least 4·deg + 1 custodians; every row scanned on every query. Measured on real embedding models: the exact share scan
  runs at 2.55 ms per query for 100,000 rows with 64 queries per pass on a free Colab T4 GPU (scan step only).

## Known limits (short list; the full list is in DESIGN.md)

Collusion of `deg + 1` custodians; what the gateway releases to users (an insider with query access can rebuild stored vectors
with enough queries); timing and sizes are visible; any custodian can force a search to abort; plain text exists wherever the AI
model reads it; no proof; no outside review.

## Contributing and reviewing

Attacks, proofs, ports and independent implementations are welcome. A published attack that breaks a claim in DESIGN.md is a
result we want. See [SECURITY.md](SECURITY.md).

## Licence

Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). The licence includes a patent grant from contributors for their
contributions. The name "Seyffer" has not been cleared as a trademark.
