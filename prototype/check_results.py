"""Turn the test outputs into pass/fail. Every rule states what must hold.
Usage: python3 check_results.py [name ...]   (no names = check every result file present)
Exit code 1 if any rule fails."""
import json, os, sys

R = lambda name: json.load(open(f"results/{name}.json"))


def rules():
    yield "v1_leak", lambda r: [
        ("honest v1 query correct", r["honest_correct"] is True),
        ("v1 leak reproduces (documents the flaw)", r["reshare_attack"]["attacker_accuracy_guessing_membership"] == 1.0),
        ("v1 controls do not leak", r["stored_share_attack"]["attacker_accuracy_guessing_membership"] == 0.5
         and r["output_attack"]["attacker_accuracy_guessing_membership"] == 0.5)]
    yield "v2_leak", lambda r: [
        ("v2-MAC honest correct", r["mac_honest_correct"] is True),
        ("v2-NI honest correct", r["ni_honest_correct"] is True),
        ("leak present when MAC check is off", r["mac_variant_without_mac_check__reshare_attack"]["attacker_accuracy"] == 1.0)] + [
        (f"{k}: no leak and cheating always noticed", v["attacker_accuracy"] == 0.5 and v["reaction_rate_member"] == 1.0
         and v["reaction_rate_nonmember"] == 1.0)
        for k, v in r.items() if isinstance(v, dict) and "attacker_accuracy" in v and "without_mac" not in k]
    yield "docs", lambda r: [
        ("honest fetch correct", r["honest_correct"] is True),
        ("lying server: correct text and liar excluded", r["one_lying_server"]["correct_rate"] == 1.0
         and r["one_lying_server"]["liar_excluded_rate"] == 1.0),
        ("corrupted copy detected regardless of row", r["corrupted_copy_at_one_server"]["detected_when_fetching_that_row"] == 1.0
         and r["corrupted_copy_at_one_server"]["detected_when_fetching_other_rows"] == 1.0),
        ("swap never accepted", r["all_servers_swap_rows"]["accepted_wrong_text"] is False),
        ("rollback refused, new version ok", r["rollback"]["old_version_accepted"] is False and r["rollback"]["new_version_ok"] is True),
        ("other group and period keys fail", r["other_group_key_decrypts"] is False and r["other_period_key_decrypts"] is False),
        ("keys separate per group and period", r["keys_separate_per_group_and_period"] is True)]
    yield "nodes", lambda r: [
        (f"{k} identified and correct", r[k]["identified_exactly"] == 1.0 and r[k]["correct_result"] == 1.0)
        for k in ("output_liars_1", "output_liars_2", "output_liars_3")] + [
        ("reshare cheater identified", r["reshare_cheater"]["identified_exactly"] == 1.0),
        ("replacement share correct", r["replacement_share_correct"] is True),
        ("search correct after eviction and refresh", r["search_after_eviction_and_refresh_correct"] is True),
        ("evicted old share useless", r["evicted_old_share_plus_3_new_rebuilds_rows"] == 0.0),
        ("any 4 new shares rebuild", r["any_4_new_shares_rebuild_rows"] == 1.0)]
    yield "vss", lambda r: [(k, v is (k != "any_2_recover")) for k, v in r.items()]
    yield "release", lambda r: [
        (f"install decision: {k}", v["installed"] is (k.startswith("honest") or k.startswith("two maintainers")))
        for k, v in r["install_decisions"].items()] + [
        ("waves respect d", r["waves_respect_d"] is True),
        ("one-shot leak never exposes data with staggering", all(v["staggered"] == 0.0 for k, v in r["data_exposed_rate"].items() if k.startswith("one-shot"))),
        ("all-at-once without detection always exposes", r["data_exposed_rate"]["one-shot leak, detection chance per window 0.0"]["all_at_once"] == 1.0)]
    yield "independence", lambda r: [
        ("air force style falls to 1", r["air_force_style_one_control_plane"]["cheapest_attack_cost"] == 1),
        ("unguarded updates fall to 1", r["sap_style_unguarded_updates"]["cheapest_attack_cost"] == 1),
        ("target setup fully independent", r["target_gateway_only_5_impls_3of5_release"]["cheapest_attack_cost"] == 4)]
    yield "nversion", lambda r: [("no mismatches", r["mismatches"] == 0), ("mixed deployment correct", r["mixed_deployment_correct"] is True)]
    yield "gateway", lambda r: [
        ("only customer-hosted or pinned attested endpoints approved",
         [v["approved"] for v in r["model_endpoints"].values()] == [False, True, True, False, False]),
        ("zero retention stores nothing", r["zero_retention_stores_anything"] is False),
        ("shredding leaves only retained days", r["after_shredding_on_day_10"]["readable_days"] == [8, 9, 10]),
        ("no normal user flagged", r["normal_users_flagged"]["flagged"] == 0),
        ("tight probing blocked", all(v["blocked_after_queries"] is not None for k, v in r["insider_attacker"].items()
                                      if k.startswith("probe spread 0.1") or k.startswith("probe spread 0.2"))),
        ("budget enforced", r["budget_only_blocks_after_300_per_day"] is True)]
    yield "properties", lambda r: [
        ("single share looks uniform", r["single_share_uniform_pvalue"] > 1e-4),
        ("single share is not the secret", r["single_share_equals_secret_fraction"] < 1e-3),
        ("outputs re-randomised", r["rerandomised_shares_differ"] is True and r["rerandomised_value_unchanged"] is True),
        ("client check accepts correct, rejects one change", r["check_accepts_correct"] is True and r["check_rejects_one_changed_score"] is True),
        ("refresh changes every share", r["refresh_changed_share_fraction"] > 0.999 and r["refresh_keeps_value"] is True),
        ("failed MAC checks never reveal the MAC key", r["mac_key_recovered_from_failed_checks"] == 0)]
    yield "fuzz_final", lambda r: [(f"fuzz {k}: no silent errors, no crashes", v["silently_wrong"] == 0 and v["crashed"] == 0) for k, v in r.items()]


def main(names):
    failed = 0
    for name, fn in rules():
        if names and name not in names:
            continue
        if not os.path.exists(f"results/{name}.json"):
            print(f"MISSING {name}"); failed += 1; continue
        try:
            checks = fn(R(name))
        except Exception as e:
            checks = [(f"{name} unreadable: {e!r}", False)]
        for label, ok in checks:
            if not ok:
                print(f"FAIL {name}: {label}"); failed += 1
    print("ALL CHECKS PASS" if not failed else f"{failed} CHECK(S) FAILED")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
