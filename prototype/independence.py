"""Independence checker against Air Force-style shared control planes and
other single points that reach many nodes at once.

Each node has a manifest of what controls it. A "control point" is one value
of one attribute (for example control_plane = CloudOne); taking it over gives
the attacker every node that has that value. The checker finds the cheapest
set of control points (plus individually hacked nodes) that reaches the
threshold t = d + 1. A deployment is fully independent when that cost is t,
i.e. the attacker has to break into t separate things.

Attributes that GIVE CONTROL of a node (counted):
  operator, cloud_account, control_plane, identity_provider, admin_team,
  management_tool, software (runtime zero-day in that implementation),
  release (the update channel; covers at most `stagger_cap` nodes per period
  and costs `release_cost` keys when the release guard is enforced).
Attributes that only widen the attack surface (reported as warnings):
  network_vendor, os_image, hardware_vendor, jurisdiction.
"""
import itertools

CONTROL = ["operator", "cloud_account", "control_plane", "identity_provider",
           "admin_team", "management_tool", "software"]
SURFACE = ["network_vendor", "os_image", "hardware_vendor", "jurisdiction"]


def control_points(nodes, release_cost=1, stagger_cap=None, software_cost=1):
    """Return list of (label, cost, set_of_node_indices) for points shared by 2+ nodes."""
    pts = []
    for attr in CONTROL:
        values = {}
        for i, nd in enumerate(nodes):
            v = nd.get(attr)
            if v is not None:
                values.setdefault(v, set()).add(i)
        for v, members in values.items():
            if len(members) >= 2:
                cost = software_cost if attr == "software" else 1
                pts.append((f"{attr}={v}", cost, members))
    # the update channel reaches every node that installs the same releases
    rel = {}
    for i, nd in enumerate(nodes):
        rel.setdefault(nd.get("release_channel", "default"), set()).add(i)
    for ch, members in rel.items():
        if len(members) >= 2:
            reach = len(members) if stagger_cap is None else min(stagger_cap, len(members))
            pts.append((f"release_channel={ch}", release_cost, set(sorted(members)[:reach])))
    return pts


def cheapest_attack(nodes, t, release_cost=1, stagger_cap=None, max_points=None, software_cost=1):
    """Minimum total cost to control >= t nodes; returns (cost, plan)."""
    pts = control_points(nodes, release_cost, stagger_cap, software_cost)
    best = (t, [f"hack {t} nodes one by one"])
    max_points = max_points or t
    for k in range(1, max_points + 1):
        for combo in itertools.combinations(pts, k):
            cost = sum(c for _, c, _ in combo)
            if cost >= best[0]:
                continue
            covered = set().union(*[m for _, _, m in combo])
            extra = max(0, t - len(covered))
            total = cost + extra
            if total < best[0]:
                plan = [label for label, _, _ in combo] + ([f"hack {extra} more nodes one by one"] if extra else [])
                best = (total, plan)
    return best


def surface_warnings(nodes, t):
    warns = []
    for attr in SURFACE:
        values = {}
        for i, nd in enumerate(nodes):
            values.setdefault(nd.get(attr), []).append(i)
        for v, members in values.items():
            if v is not None and len(members) >= t:
                warns.append(f"{attr}={v} on {len(members)} nodes: one flaw there reaches the network of {len(members)} nodes")
    return warns


def assess(nodes, t, release_cost=1, stagger_cap=None, software_cost=1):
    """software_cost = 2 when nodes accept input only from the authenticated gateway
    and peers (mutual TLS, pinned keys): a code flaw can then only be reached by
    first taking over the gateway."""
    cost, plan = cheapest_attack(nodes, t, release_cost, stagger_cap, software_cost=software_cost)
    return {"threshold": t, "cheapest_attack_cost": cost, "cheapest_attack": plan,
            "fully_independent": cost >= t, "surface_warnings": surface_warnings(nodes, t)}
