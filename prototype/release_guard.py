"""Release guard against SAP-style code tampering (stolen developer tokens,
altered repositories, tampered build servers).

A node installs new Seyffer code only if:
  1. at least `quorum` distinct maintainers signed the release (Ed25519; in a
     deployment each key lives on a hardware token, never in GitHub or CI);
  2. the source it received hashes to the signed source hash;
  3. its own rebuild of that source matches the signed build hash
     (reproducible build, so a tampered build server is caught);
  4. the version is newer than what it runs (no rollback to old, vulnerable code).
Rollout never updates more than d production nodes per refresh period, after a
canary stage on test data, with a share refresh between waves.
"""
import hashlib
import json
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.exceptions import InvalidSignature

BUILD_RECIPE = b"seyffer-build/v1"   # pinned toolchain description in a real deployment


def source_hash(files: dict) -> str:
    h = hashlib.sha256()
    for path in sorted(files):
        data = files[path]
        h.update(path.encode() + b"\0" + len(data).to_bytes(8, "big") + data)
    return h.hexdigest()


def build(files: dict) -> bytes:
    """Deterministic stand-in for a reproducible build: same source -> same bytes."""
    out = [BUILD_RECIPE]
    for path in sorted(files):
        out.append(path.encode() + b"\0" + files[path])
    return b"\n--\n".join(out)


def build_hash(artifact: bytes) -> str:
    return hashlib.sha256(artifact).hexdigest()


def canonical(manifest: dict) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def make_manifest(name, version, files, artifact=None):
    art = artifact if artifact is not None else build(files)
    return {"name": name, "version": version, "source_hash": source_hash(files), "build_hash": build_hash(art)}


def sign(manifest, key: Ed25519PrivateKey) -> bytes:
    return key.sign(canonical(manifest))


class NodeVerifier:
    def __init__(self, maintainer_keys: dict, quorum=2, installed_version=0, name="seyffer-node"):
        self.keys = maintainer_keys            # id -> Ed25519PublicKey, pinned at node setup
        self.quorum = quorum
        self.installed_version = installed_version
        self.name = name

    def verify(self, manifest, signatures: dict, received_files: dict):
        ok_schema = (isinstance(manifest, dict) and isinstance(manifest.get("version"), int)
                     and all(isinstance(manifest.get(k), str) and len(manifest.get(k)) == 64
                             for k in ("source_hash", "build_hash")))
        if not ok_schema:
            return False, "malformed manifest"
        if manifest.get("name") != self.name:
            return False, "wrong product name"
        valid = set()
        for mid, sig in signatures.items():
            pk = self.keys.get(mid)
            if pk is None:
                continue
            try:
                pk.verify(sig, canonical(manifest)); valid.add(mid)
            except InvalidSignature:
                pass
        if len(valid) < self.quorum:
            return False, f"only {len(valid)} valid maintainer signatures, need {self.quorum}"
        if source_hash(received_files) != manifest["source_hash"]:
            return False, "received source does not match the signed release"
        if build_hash(build(received_files)) != manifest["build_hash"]:
            return False, "independent rebuild does not match the signed build"
        if manifest["version"] <= self.installed_version:
            return False, "rollback or replay of an older release"
        return True, "ok"

    def install(self, manifest, signatures, received_files):
        ok, why = self.verify(manifest, signatures, received_files)
        if ok:
            self.installed_version = manifest["version"]
        return ok, why


def rollout_waves(nodes, d, canary=True):
    """Canary stage on test data first, then waves of at most d production nodes,
    each followed by an observation window and a share refresh."""
    waves = [["canary"]] if canary else []
    for i in range(0, len(nodes), d):
        waves.append(list(nodes[i:i + d]))
    return waves


def check_waves(waves, d):
    return all(len(w) <= d for w in waves if w != ["canary"])
