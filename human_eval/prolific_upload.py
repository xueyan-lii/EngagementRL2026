"""Upload the E4 rating items to Prolific AI Task Builder (V4 dataset + configurable layout).

Never publishes a study: it stops at a READY batch (and, with --draft-study, an
unpublished draft study for previewing). Token is read from $PROLIFIC_TOKEN or
~/.prolific_token.

  python3 human_eval/prolific_upload.py --n 2 --name "E4 layout test"
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

API = "https://api.prolific.com/api/v1"
DIR = "human_eval/prolific"
STATE = "logs/v2/rebuttal/e4/prolific_upload_state.json"


def token():
    return os.environ.get("PROLIFIC_TOKEN") or open(os.path.expanduser("~/.prolific_token")).read().strip()


def call(method, path, body=None, raw=None, url=None, headers=None):
    h = {"Authorization": "Token " + token()} if url is None else {}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    elif raw is not None:
        data = raw
    h.update(headers or {})
    req = urllib.request.Request(url or API + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            txt = r.read().decode() or "{}"
            return r.status, (json.loads(txt) if txt.strip().startswith(("{", "[")) else txt)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:3000]


def must(res, what):
    code, out = res
    if code >= 300:
        raise SystemExit(f"{what} failed ({code}): {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2, help="number of items to upload (100 = all)")
    ap.add_argument("--name", default="E4 tutor comparison")
    ap.add_argument("--tasks-per-group", type=int, default=None)
    ap.add_argument("--draft-study", action="store_true", help="also create an UNPUBLISHED draft study")
    ap.add_argument("--raters", type=int, default=1, help="annotators per item (draft study)")
    ap.add_argument("--minutes", type=int, default=10, help="estimated minutes per submission (draft study)")
    ap.add_argument("--reward", type=int, default=200, help="reward per submission in pence/cents (draft study)")
    ap.add_argument("--dir", default=DIR, help="folder with items.jsonl, schema.json, batch_items.json, task_details.json")
    ap.add_argument("--state", default=STATE)
    ap.add_argument("--copy-study", help="copy reward/time/devices/filters/description/completion codes from this study")
    ap.add_argument("--exclude-study", action="append", default=[], help="exclude participants of this study")
    a = ap.parse_args()
    DIR_ = a.dir

    ws = must(call("GET", "/workspaces/"), "list workspaces")["results"][0]["id"]
    schema = json.load(open(f"{DIR_}/schema.json"))["schema"]
    layout = json.load(open(f"{DIR_}/batch_items.json"))["batch_items"]
    rows = open(f"{DIR_}/items.jsonl", encoding="utf-8").read().splitlines()[: a.n]
    fname = "items_%d.jsonl" % a.n
    tmp = f"/tmp/prolific_{os.getpid()}_{fname}"
    open(tmp, "w", encoding="utf-8").write("\n".join(rows) + "\n")

    ds = must(call("POST", "/data-collection/datasets", {"name": a.name, "workspace_id": ws, "schema": schema}),
              "create dataset")
    ds_id = ds["id"]
    print("dataset", ds_id, ds.get("status"))
    up = must(call("GET", f"/data-collection/datasets/{ds_id}/upload-url/{fname}"), "get upload url")
    print("upload-url keys", list(up) if isinstance(up, dict) else up)
    put_url = up.get("upload_url") or up.get("url")
    hdrs = up.get("headers") or {}
    must(call(up.get("http_method", "PUT"), None, raw=open(tmp, "rb").read(), url=put_url, headers=hdrs), "upload file")
    os.remove(tmp)
    imp = up.get("import_id") or (up.get("import") or {}).get("id")
    for _ in range(60):
        if imp:
            st = must(call("GET", f"/data-collection/datasets/{ds_id}/imports/{imp}"), "import status")
        else:
            st = must(call("GET", f"/data-collection/datasets/{ds_id}"), "dataset status")
        s = st.get("status")
        print("import/dataset status", s)
        if s in ("complete", "partial", "failed", "pending_schema", "READY", "ERROR"):
            break
        time.sleep(5)
    if s in ("failed", "ERROR", "pending_schema", "partial"):
        raise SystemExit(f"import ended with {s}: {json.dumps(st)[:2000]}")

    details = json.load(open(f"{DIR_}/task_details.json", encoding="utf-8"))
    b = must(call("POST", "/data-collection/batches", {"name": a.name, "workspace_id": ws, "dataset_id": ds_id,
                                                      "task_details": details, "batch_items": layout}), "create batch")
    b_id = b["id"]
    print("batch", b_id)
    setup = {"dataset_id": ds_id}
    if a.tasks_per_group:
        setup["tasks_per_group"] = a.tasks_per_group
    must(call("POST", f"/data-collection/batches/{b_id}/setup", setup), "setup batch")
    for _ in range(60):
        s = must(call("GET", f"/data-collection/batches/{b_id}/status"), "batch status").get("status")
        print("batch status", s)
        if s in ("READY", "ERROR"):
            break
        time.sleep(5)
    state = {"workspace_id": ws, "dataset_id": ds_id, "batch_id": b_id, "n": a.n, "batch_status": s}

    if a.draft_study and s == "READY":
        proj = must(call("GET", f"/workspaces/{ws}/projects/"), "list projects")["results"][0]["id"]
        study = {"name": a.name, "internal_name": a.name, "description": details["task_introduction"] + details["task_steps"],
                 "project": proj, "data_collection_method": "AI_TASK_BUILDER_BATCH", "data_collection_id": b_id,
                 "total_available_places": -(-a.n * a.raters // (a.tasks_per_group or 1)),
                 "estimated_completion_time": a.minutes, "reward": a.reward,
                 "data_collection_metadata": {"annotators_per_task": a.raters},
                 "device_compatibility": ["desktop"], "prolific_id_option": "not_required",
                 "completion_codes": [{"code": "E4DONE", "code_type": "COMPLETED", "actions": [{"action": "MANUALLY_REVIEW"}]}]}
        if a.copy_study:
            src = must(call("GET", f"/studies/{a.copy_study}/"), "read study to copy")
            for k in ("reward", "estimated_completion_time", "maximum_allowed_time", "device_compatibility",
                      "description", "project", "submissions_config", "study_labels"):
                if src.get(k) is not None:
                    study[k] = src[k]
            study["filters"] = [{"filter_id": f["filter_id"], "selected_values": f["selected_values"]}
                                for f in src.get("filters") or [] if f.get("selected_values")]
            study["completion_codes"] = [{"code": c["code"], "code_type": c["code_type"], "actions": c["actions"]}
                                         for c in src.get("completion_codes") or []]
        if a.exclude_study:
            study.setdefault("filters", []).append({"filter_id": "previous_studies_blocklist",
                                                    "selected_values": a.exclude_study})
        st = must(call("POST", "/studies/", study), "create draft study")
        state["study_id"] = st["id"]
        print("draft study (NOT published)", st["id"], st.get("status"))
    json.dump(state, open(a.state, "w"), indent=1)
    print(json.dumps(state))


if __name__ == "__main__":
    main()
