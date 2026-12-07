"""rerun-v2 Big-Math splits: rd211/Big-Math-RL-Verified-Filtered unchanged,
except that a seeded 200-problem early-stopping validation split is carved out
of train. test is rd211's own test parquet, the same 500 problems every UserLM
eval so far used. Writes <out>/{train,val,test}.jsonl and a manifest with each
file's sha256.

    python utils/split_bigmath.py --raw data/raw/big_math_raw --out data/big_math_v2
"""
import argparse
import glob
import hashlib
import json
import os
import random

import pandas as pd


def _load(raw, split):
    # Match the split by filename prefix, and never let "test" pick up
    # "all_test" (same rule as utils/data.py).
    files = [f for f in sorted(glob.glob(os.path.join(raw, "**", "*.parquet"), recursive=True))
             if os.path.basename(f).startswith(split + "-")]
    if not files:
        raise SystemExit(f"no {split}-*.parquet under {raw}")
    return pd.concat([pd.read_parquet(f) for f in files]).to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="data/big_math_v2")
    ap.add_argument("--val-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train, test = _load(args.raw, "train"), _load(args.raw, "test")
    test_keys = set(str(r["problem"]).strip() for r in test)
    # rd211's own splits are not disjoint (17 shared problems, see
    # build_osim_dataset.py); drop those from train rather than inherit them.
    n0 = len(train)
    train = [r for r in train if str(r["problem"]).strip() not in test_keys]
    print(f"train {n0} -> {len(train)} after removing test overlap")
    # Split by PROBLEM TEXT, not by row: 169 texts occur on more than one train
    # row, and a row-level split leaked 15 of them into both val and train.
    # Val takes one row per chosen text; every row with that text leaves train.
    # Other duplicates stay in train untouched.
    keys = sorted(set(str(r["problem"]).strip() for r in train))
    rng = random.Random(args.seed)
    rng.shuffle(keys)
    vkeys = set(keys[:args.val_size])
    val, seen = [], set()
    for r in train:
        k = str(r["problem"]).strip()
        if k in vkeys and k not in seen:
            val.append(r)
            seen.add(k)
    splits = {"train": [r for r in train if str(r["problem"]).strip() not in vkeys],
              "val": val,
              "test": test}
    assert not ({str(r["problem"]).strip() for r in splits["train"]}
                & {str(r["problem"]).strip() for r in splits["val"]})

    os.makedirs(args.out, exist_ok=True)
    manifest = {"source": "rd211/Big-Math-RL-Verified-Filtered", "seed": args.seed,
                "files": {}}
    for name, rows in splits.items():
        path = os.path.join(args.out, f"{name}.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
        manifest["files"][f"{name}.jsonl"] = {"n": len(rows), "sha256": sha}
        print(f"{name}: {len(rows)} -> {path}  sha256 {sha[:12]}")
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
