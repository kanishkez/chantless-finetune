"""Change the floor rule of a finished floor phase, without touching Chantless.

Chantless walks down the tiers from Q8_0 and stops at the first failure, so a group that fails at Q8_0 is pinned there even
if it passes at Q4_K. This ignores failures at the top: it starts from the first tier that passes, then walks as usual. It
rereads RUN_DIR/sanity/floors.json and rewrites the floors in RUN_DIR/sanity/sanity_mask.json, which the search reads.

usage: python scripts/fix_floors.py RUN_DIR     (after --upto sanity, before --upto search)
"""
import json
import sys
from collections import Counter
from pathlib import Path

TIERS = ["Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "Q2_K", "IQ2_XS", "IQ1_S"]
START = "Q4_K"   # start_tier in the configs


def new_floor(evidence):
    tiers = [t for t in TIERS if t in evidence]
    while tiers and not evidence[tiers[0]]["ok"]:
        tiers.pop(0)
    floor = "Q8_0"
    for t in tiers:
        if not evidence[t]["ok"]:
            break
        floor = t
    return floor


if __name__ == "__main__":
    sanity = Path(sys.argv[1]) / "sanity"
    floors = json.load(open(sanity / "floors.json"))
    mask = json.load(open(sanity / "sanity_mask.json"))
    for g, f in floors.items():
        floor = new_floor(f["evidence"])
        mask["floors"][g]["min_tier"] = floor
        if mask["groups"][g]["tier"] == "Q8_0" and floor != "Q8_0":   # was raised to the old floor
            mask["groups"][g]["tier"] = min(floor, START, key=TIERS.index)
    (sanity / "sanity_mask.json").write_text(json.dumps(mask))
    for kind in (".attn", ".ffn"):
        print(kind[1:], dict(Counter(mask["floors"][g]["min_tier"] for g in floors if g.endswith(kind))))
