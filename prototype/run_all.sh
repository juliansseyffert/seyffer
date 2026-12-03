#!/bin/sh
# Re-runs every test from scratch and writes results/*.json
set -e
cd "$(dirname "$0")"
rm -rf results && mkdir -p results
for t in test_v1_leak.py test_v2.py test_docs.py test_nodes.py test_vss.py bench.py \
         test_release.py test_independence.py test_nversion.py test_gateway.py test_properties.py test_known_good.py; do
  echo "== $t"; python3 "$t" > "results/${t%.py}.log" 2>&1 && echo "   ok"
done
echo "== fuzz_test.py"; python3 fuzz_test.py final > results/fuzz.log 2>&1 && echo "   ok"
echo "== check_results.py"; python3 check_results.py
