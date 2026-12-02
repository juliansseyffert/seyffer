# Security

Seyffer is a **research prototype**. It has not been audited or reviewed outside the project, it has no written security proof,
and it must not be used to protect real data.

## Reporting a problem

If you find a flaw in the design or the code, please report it privately through the repository's "Report a vulnerability"
option (GitHub: Security tab, Advisories), or open an issue if it is not sensitive. Attacks on the scheme are welcome: a published
attack that breaks a claim in DESIGN.md is a result, not an embarrassment, and will be credited.

## What counts

- Anything that lets a coalition of at most `deg` custodians learn the data, the query, the permissions or the hidden group layout,
  including by cheating (see DESIGN.md, "Cheating custodians").
- Anything that lets a wrong answer pass the gateway check.
- Arithmetic errors, silent wrong results, or crashes on malformed input.

## Out of scope for this repository

Transport security, key management, document encryption, share refresh and deployment rules are described in DESIGN.md as
requirements and are not implemented here.
