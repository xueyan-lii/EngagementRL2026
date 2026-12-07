"""Collate judge-only sweep results into one comparison table."""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="logs/judged")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(args.dir, "*.json"))):
        if f.endswith("_dialogues.jsonl"):
            continue
        try:
            rows.append(json.load(open(f))["summary"])
        except Exception:
            continue
    if not rows:
        print(f"no results in {args.dir}")
        return
    # rerun-v2 results carry an eval fingerprint; rows scored on different
    # problem sets must never share a table unnoticed.
    sets = {}
    for r in rows:
        fp = r.get("fingerprint") or {}
        sets.setdefault(fp.get("problems_sha256"), []).append(r["run_name"])
    if len(sets) > 1:
        print("!! WARNING: these results were scored on DIFFERENT problem sets:")
        for sha, names in sets.items():
            print(f"   {str(sha)[:12] if sha else 'no fingerprint':<14} {', '.join(names)}")
        print()

    # The learning rubric went per-turn: `learning_evidence` was replaced by
    # solution_progress / understanding / misconception_repair. Older result
    # files predate the new keys, so every column is looked up defensively.
    def g(r, k):
        v = r.get(k)
        return float("nan") if v is None else v

    hdr = (f"{'run':<26}{'engage':>8}{'learn':>8}{'beh':>6}{'aff':>6}{'cog':>6}"
           f"{'prog':>6}{'undst':>6}{'repair':>7}{'diseng':>8}{'msgs':>7}{'leak':>7}")
    print(hdr)
    print("-" * len(hdr))
    # Group by benchmark so the two datasets are never compared row-adjacent by
    # accident: Big-Math has no `solution` column, so the tutor's reference
    # solution renders empty there. The datasets differ in difficulty AND in
    # whether the tutor holds ground truth.
    for r in sorted(rows, key=lambda x: (x["run_name"].split("_")[-1], -x["engagement"])):
        print(f"{r['run_name']:<26}{g(r,'engagement'):>8.3f}{g(r,'learning'):>8.3f}"
              f"{g(r,'behavioral'):>6.2f}{g(r,'affective'):>6.2f}{g(r,'cognitive'):>6.2f}"
              f"{g(r,'solution_progress'):>6.2f}{g(r,'understanding'):>6.2f}"
              f"{g(r,'misconception_repair'):>7.2f}{g(r,'disengage_rate'):>8.3f}"
              f"{g(r,'avg_dialogue_msgs'):>7.1f}{g(r,'leak_flag_rate'):>7.3f}")

    if args.csv:
        import csv
        keys = list(rows[0].keys())
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\n-> {args.csv}")


if __name__ == "__main__":
    main()
