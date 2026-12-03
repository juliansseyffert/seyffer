"""Independence checker on deployments shaped like this week's incidents."""
import json
from independence import assess

n, t = 10, 4
clouds = ["aws", "azure", "gcp", "oracle"]


def node(i, **kw):
    base = {"operator": f"org{i}", "cloud_account": f"acct{i}", "control_plane": f"cp{i}",
            "identity_provider": f"idp{i}", "admin_team": f"admins{i}", "management_tool": f"tool{i}",
            "software": "seyffer-node-py", "release_channel": "stable",
            "network_vendor": ["fortinet", "paloalto", "cisco", "juniper"][i % 4],
            "os_image": ["debian", "rhel", "ubuntu"][i % 3], "hardware_vendor": ["amd", "intel"][i % 2],
            "jurisdiction": ["NL", "DE", "US", "CH", "SE"][i % 5]}
    base.update(kw)
    return base


scenarios = {}
# Air Force style: four clouds, but one control plane, one login system, one admin team
scenarios["air_force_style_one_control_plane"] = (
    [node(i, operator="usaf", cloud_account=f"{clouds[i % 4]}-acct", control_plane="cloudone",
          identity_provider="af-sso", admin_team="cloudone-admins") for i in range(n)], {})
# One company runs all ten servers in its own cloud account
scenarios["single_company_one_account"] = (
    [node(i, operator="acme", cloud_account="acme-prod", control_plane="aws", identity_provider="acme-sso",
          admin_team="acme-ops", management_tool="terraform-acme") for i in range(n)], {})
# Ships style: independent operators, but every node behind the same firewall brand
scenarios["ships_style_same_firewall"] = ([node(i, network_vendor="fortinet") for i in range(n)],
                                          {"release_cost": 2, "stagger_cap": 3})
# SAP style: ten independent organisations, updates pushed to all at once without the release guard
scenarios["sap_style_unguarded_updates"] = ([node(i, software=f"impl{i}") for i in range(n)], {})
# Recommended: ten independent organisations, release guard (2 keys, 3 nodes per period), one implementation
scenarios["recommended_one_implementation"] = ([node(i) for i in range(n)], {"release_cost": 2, "stagger_cap": 3})
# Same with two implementations, five nodes each
scenarios["recommended_two_implementations"] = (
    [node(i, software=f"impl{i % 2}") for i in range(n)], {"release_cost": 2, "stagger_cap": 3})
# Same with four implementations (3, 3, 2, 2 nodes)
scenarios["recommended_four_implementations"] = (
    [node(i, software=f"impl{[0,0,0,1,1,1,2,2,3,3][i]}") for i in range(n)], {"release_cost": 2, "stagger_cap": 3})
# Ideal: every node its own implementation
scenarios["ideal_every_node_different_code"] = ([node(i, software=f"impl{i}") for i in range(n)],
                                               {"release_cost": 2, "stagger_cap": 3})

# Target: gateway-only input (software cost 2), five implementations on two nodes each, 3-of-5 release quorum
scenarios["target_gateway_only_5_impls_3of5_release"] = (
    [node(i, software=f"impl{i // 2}") for i in range(n)], {"release_cost": 3, "stagger_cap": 3, "software_cost": 2})
scenarios["gateway_only_one_impl"] = ([node(i) for i in range(n)], {"release_cost": 2, "stagger_cap": 3, "software_cost": 2})
scenarios["gateway_only_four_impls"] = (
    [node(i, software=f"impl{[0,0,0,1,1,1,2,2,3,3][i]}") for i in range(n)], {"release_cost": 2, "stagger_cap": 3, "software_cost": 2})

out = {}
for name, (nodes, kw) in scenarios.items():
    if name == "sap_style_unguarded_updates":
        out[name] = assess(nodes, t)            # no guard: one channel reaches all ten at cost 1
    else:
        out[name] = assess(nodes, t, **kw)
    print(name, out[name]["cheapest_attack_cost"], out[name]["cheapest_attack"], out[name]["surface_warnings"][:1])
json.dump(out, open("results/independence.json", "w"), indent=2)
