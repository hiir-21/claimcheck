"""
Compares two prediction files claim by claim: how often they give the same answer.
Used to check that the smaller (quantised) checker behaves like the full one.

Run:  python src/compare_predictions.py results/v3_predictions.jsonl results/v3_quantized_predictions.jsonl
"""

import json
import sys

a = {json.loads(l)["id"]: json.loads(l)["pred"] for l in open(sys.argv[1], encoding="utf-8")}
b = {json.loads(l)["id"]: json.loads(l)["pred"] for l in open(sys.argv[2], encoding="utf-8")}
same = sum(a[i] == b.get(i) for i in a)
print(f"Same answer on {same} of {len(a)} claims ({same / len(a):.1%}).")
for i in a:
    if a[i] != b.get(i):
        print(f"  claim {i}: {a[i]} -> {b.get(i)}")
