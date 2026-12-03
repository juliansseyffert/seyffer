"""Mutation testing: plant one deliberate fault at a time in a copy of the
code, run the relevant tests and the pass/fail checker, and see whether the
fault is caught. A fault that is not caught shows a gap in the tests."""
import json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
M = [
    # (id, file, original, mutated, tests to run, checks)
    ("MAC check switched off", "v2_search.py", "if int(opened[0]) != 0:", "if False:", ["test_v2.py"], ["v2_leak"]),
    ("MAC mask removed (check value opened unmasked)", "v2_search.py",
     "opened = reconstruct([mul(v_red[k], rho[k]) for k in A_set], xs[A_set])",
     "opened = reconstruct([v_red[k] for k in A_set], xs[A_set])", ["test_v2.py", "test_properties.py"], ["v2_leak", "properties"]),
    ("output re-randomisation removed", "v2_search.py", "    z = share(np.zeros_like(out[0]), n, degree, rng, xs=xs, zero_constant=True)\n    return [(o + z[k]) % P for k, o in enumerate(out)]",
     "    return list(out)", ["test_properties.py", "test_v2.py"], ["properties", "v2_leak"]),
    ("sharing polynomial has no randomness", "field.py", "    coeffs = rand_field(rng, (d,) + secret.shape)      # c_1 .. c_d",
     "    coeffs = np.zeros((d,) + secret.shape, dtype=np.int64)", ["test_properties.py"], ["properties"]),
    ("Lagrange sign error", "field.py", "                den = den * (xk - xj) % P\n        lam.append",
     "                den = den * (xj - xk) % P\n        lam.append", ["test_v2.py", "test_nodes.py", "test_properties.py"], ["v2_leak", "nodes", "properties"]),
    ("2^32 mod p constant wrong", "field.py", "    return (c11 * 2 + (mid << 16) % P + c00) % P", "    return (c11 + (mid << 16) % P + c00) % P",
     ["test_v2.py"], ["v2_leak"]),
    ("point 0 allowed as a server point", "field.py", "    if any(x <= 0 or x >= P for x in xs):", "    if any(x < 0 or x >= P for x in xs):",
     ["fuzz_test.py"], ["fuzz_final"]),
    ("client check always accepts", "v2_search.py", "        if lhs != rhs:\n            return False\n    return True",
     "        pass\n    return True", ["test_v2.py", "test_nodes.py"], ["v2_leak", "nodes"]),
    ("row id dropped from document binding", "docs_fetch.py", 'return f"row={row}|ver={version}|grp={group}|per={period}".encode()',
     'return f"ver={version}|grp={group}|per={period}".encode()', ["test_docs.py"], ["docs"]),
    ("version dropped from document binding", "docs_fetch.py", 'return f"row={row}|ver={version}|grp={group}|per={period}".encode()',
     'return f"row={row}|grp={group}|per={period}".encode()', ["test_docs.py"], ["docs"]),
    ("document key ignores the period", "docs_fetch.py", 'info=f"seyffer/v2/doc|{group}|{period}".encode()',
     'info=f"seyffer/v2/doc|{group}".encode()', ["test_docs.py"], ["docs"]),
    ("fetch input checks removed", "docs_fetch.py", '    if ea_k.shape != (n1,) or eb_k.shape != (n2,):\n        raise ValueError("index shares have the wrong length")',
     "    pass", ["fuzz_test.py"], ["fuzz_final"]),
    ("refresh does nothing", "node_ops.py", "            total[k] = (total[k] + z[k]) % P", "            pass", ["test_nodes.py", "test_properties.py"], ["nodes", "properties"]),
    ("replacement masks do not cancel", "node_ops.py", "                diff = (pow(xk, t + 1, P) - pow(x_new, t + 1, P)) % P",
     "                diff = pow(xk, t + 1, P)", ["test_nodes.py"], ["nodes"]),
    ("one maintainer signature enough", "release_guard.py", "        if len(valid) < self.quorum:", "        if len(valid) < 1:", ["test_release.py"], ["release"]),
    ("rebuild check skipped", "release_guard.py", "        if build_hash(build(received_files)) != manifest[\"build_hash\"]:",
     "        if False:", ["test_release.py"], ["release"]),
    ("rollback allowed", "release_guard.py", '        if manifest["version"] <= self.installed_version:', "        if False:", ["test_release.py"], ["release"]),
    ("rollout waves larger than d", "release_guard.py", "    for i in range(0, len(nodes), d):\n        waves.append(list(nodes[i:i + d]))",
     "    for i in range(0, len(nodes), d + 1):\n        waves.append(list(nodes[i:i + d + 1]))", ["test_release.py"], ["release"]),
    ("officer share check always true", "vss.py", "    return lhs == rhs", "    return True", ["test_vss.py"], ["vss"]),
    ("third-party AI endpoint approved", "gateway.py", '        return False, "third-party endpoint would see plain text"',
     '        return True, "third-party endpoint would see plain text"', ["test_gateway.py"], ["gateway"]),
    ("transcript shredding does nothing", "gateway.py", "            del self.day_keys[day]            # without the key the stored rows are noise",
     "            pass", ["test_gateway.py"], ["gateway"]),
    ("probing detector off", "gateway.py", "            if int(np.sum(sims >= self.near)) >= self.max_near:",
     "            if False:", ["test_gateway.py"], ["gateway"]),
    ("update channel stagger cap ignored", "independence.py",
     "            reach = len(members) if stagger_cap is None else min(stagger_cap, len(members))", "            reach = len(members)",
     ["test_independence.py"], ["independence"]),
    ("second implementation shift wrong", "field_alt.py", "for k, shift in enumerate((0, 11, 22)):", "for k, shift in enumerate((0, 11, 21)):",
     ["test_nversion.py"], ["nversion"]),
    ("reshare uses wrong Lagrange set", "v2_search.py", "    lam = lagrange_at_zero(xs[A_set])\n    red",
     "    lam = lagrange_at_zero(xs[A_set[::-1]])\n    red", ["test_v2.py"], ["v2_leak"]),
]


def run(mid, fname, orig, mut, tests, checks):
    tmp = tempfile.mkdtemp(prefix="mut_")
    for f in os.listdir(HERE):
        if f.endswith(".py"):
            shutil.copy(os.path.join(HERE, f), tmp)
    os.makedirs(os.path.join(tmp, "results"))
    src = open(os.path.join(tmp, fname)).read()
    if src.count(orig) != 1:
        return {"mutation": mid, "status": f"NOT APPLIED (found {src.count(orig)} times)"}
    open(os.path.join(tmp, fname), "w").write(src.replace(orig, mut))
    crashed = False
    for t in tests:
        args = [sys.executable, t] + (["final"] if t == "fuzz_test.py" else [])
        p = subprocess.run(args, cwd=tmp, capture_output=True, text=True, timeout=1200)
        crashed |= p.returncode != 0
    c = subprocess.run([sys.executable, "check_results.py"] + checks, cwd=tmp, capture_output=True, text=True)
    caught = crashed or c.returncode != 0
    fails = [l for l in c.stdout.splitlines() if l.startswith("FAIL") or l.startswith("MISSING")][:3]
    shutil.rmtree(tmp)
    return {"mutation": mid, "file": fname, "status": "caught" if caught else "NOT CAUGHT",
            "how": ("test crashed" if crashed else "") + ("; " if crashed and fails else "") + " | ".join(fails)}


if __name__ == "__main__":
    results = [run(*m) for m in M]
    for r in results:
        print(f"{r['status']:12s} {r['mutation']}  {r.get('how', '')[:140]}")
    json.dump(results, open(os.path.join(HERE, "results", "mutations.json"), "w"), indent=2)
    print(sum(r["status"] == "caught" for r in results), "of", len(results), "caught")
