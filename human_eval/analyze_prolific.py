"""E4: pull Prolific Task Builder results and unblind them (ours = v2-userlm-w0.25 vs TutorRL-7B).

  python3 human_eval/analyze_prolific.py            # download fresh report, then summarize
  python3 human_eval/analyze_prolific.py --cached   # summarize the last download
  add --round2 / --round3 for the later studies
"""
import argparse
import collections
import csv
import io
import json
import sys
import time
import urllib.request

sys.path.insert(0, "human_eval")
from prolific_upload import call  # noqa: E402

E4 = "logs/v2/rebuttal/e4"
# --round2: original 100 pairs incl. first-message quits; --round3: the other 400 test problems
ROUND = "v1" if "--round2" in sys.argv else "v2" if "--round3" in sys.argv else ""
STATE = json.load(open(f"{E4}/prolific{'_' + ROUND if ROUND else ''}_upload_state.json"))
KEY = {p["id"]: p for p in json.load(open(f"{E4}/prolific{'_' + ROUND if ROUND else ''}_key.json"))["pairs"]}
REPORT = f"{E4}/prolific{'_' + ROUND if ROUND else ''}_report.csv"
QS = {"keeping the student engaged": "engage", "helping the student learn": "learn",
      "Chat A: Did the tutor": "leakA", "Chat B: Did the tutor": "leakB", "would you rather have": "overall"}


def qkey(text):
    return next((v for k, v in QS.items() if k in text), text[:40])


def fetch():
    for _ in range(36):
        code, r = call("GET", f"/data-collection/batches/{STATE['batch_id']}/report/")
        if isinstance(r, dict) and r.get("url"):
            data = urllib.request.urlopen(r["url"]).read().decode()
            open(REPORT, "w").write(data)
            return data
        time.sleep(5)
    raise SystemExit(f"report not ready: {code} {r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--round2", action="store_true", help="the original-sample study (prolific_v1_*)")
    ap.add_argument("--round3", action="store_true", help="the other 400 test problems (prolific_v2_*)")
    a = ap.parse_args()
    data = open(REPORT).read() if a.cached else fetch()
    rows = list(csv.DictReader(io.StringIO(data)))

    # one record per (item, rater)
    items = collections.defaultdict(dict)
    for r in rows:
        meta = json.loads(r["Metadata"] or "{}")
        pid = meta.get("pair_id") or r.get("pair_id")
        for k in r:
            if k.startswith("Annotator") and k.endswith("_ID") and r[k]:
                n = k[len("Annotator"):-len("_ID")]
                rec = items[(pid, r[k])]
                rec[qkey(r["Question"])] = r[f"Annotator{n}_Response"]
                rec.setdefault("ts", []).append(r[f"Annotator{n}_Timestamp"])

    code, s = call("GET", f"/studies/{STATE['study_id']}/")
    _, subs = call("GET", f"/studies/{STATE['study_id']}/submissions/?limit=500")
    subs = subs.get("results", [])
    print(f"study {s.get('status')}: places {s.get('places_taken')}/{s.get('total_available_places')}, "
          f"submissions {collections.Counter(x.get('status') for x in subs)}")
    done = [x for x in subs if x.get("time_taken")]
    if done:
        t = sorted(x["time_taken"] / 60 for x in done)
        print(f"time per finished submission (min): median {t[len(t)//2]:.1f}, min {t[0]:.1f}, max {t[-1]:.1f}")
    per_rater = collections.Counter(r for _, r in items)
    print(f"answered items {len(items)} by {len(per_rater)} raters; items per rater {sorted(per_rater.values())}")

    tally = {q: collections.Counter() for q in ("engage", "learn", "overall")}
    leak = {"ours": collections.Counter(), "tutorrl": collections.Counter()}
    judge_agree = collections.Counter()
    for (pid, rater), rec in items.items():
        k = KEY[pid]
        ours = k["ours_side"]
        for q in tally:
            v = rec.get(q)
            if v:
                tally[q]["same" if v == "same" else "ours" if v == ours else "tutorrl"] += 1
        for side in "AB":
            v = rec.get("leak" + side)
            if v:
                who = "ours" if side == ours else "tutorrl"
                leak[who][v] += 1
                if v != "unsure":
                    judge_agree[(v == "yes") == bool(k[who]["leak"])] += 1
    for q, c in tally.items():
        n = sum(c.values())
        print(f"{q:8s} n={n:3d}  ours {c['ours']:3d}  tutorrl {c['tutorrl']:3d}  same {c['same']:3d}")
    for who, c in leak.items():
        n = sum(c.values())
        print(f"gave away ({who:7s}) n={n:3d}  yes {c['yes']:3d}  no {c['no']:3d}  not sure {c['unsure']:3d}")
    if judge_agree:
        print(f"leak answers agreeing with the judge's leak flag: {judge_agree[True]}/{sum(judge_agree.values())}")
    rater_pat = collections.defaultdict(list)
    for (pid, rater), rec in items.items():
        rater_pat[rater].append("".join(rec.get(q, "-")[0] for q in ("engage", "learn", "overall")))
    flat = [r for r, p in rater_pat.items() if len(p) >= 3 and len(set(p)) == 1]
    print(f"raters giving identical answers on every item: {len(flat)}")


if __name__ == "__main__":
    main()
