"""Download trial records from the ClinicalTrials.gov v2 API.

Two modes:
  python src/fetch_trials.py bulk              # all closed Phase 1-3 interventional trials
  python src/fetch_trials.py ids ids.txt       # specific NCT ids (one per line)

Output: gzipped JSON-lines in data/raw/ (one study per line). The results
section is deliberately not requested: it only exists after a trial ends, so
it can never be a feature, and it is most of the payload.
"""
import gzip
import json
import sys
import time
from pathlib import Path

import requests

API = "https://clinicaltrials.gov/api/v2/studies"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FIELDS = "protocolSection,derivedSection,hasResults"
# Closed trials only: a trial that is still running has no outcome to label.
STATUSES = ["COMPLETED", "TERMINATED", "WITHDRAWN", "SUSPENDED"]
PHASE_FILTER = (
    "AREA[StudyType]INTERVENTIONAL AND "
    "AREA[Phase](EARLY_PHASE1 OR PHASE1 OR PHASE2 OR PHASE3)"
)
HEADERS = {"User-Agent": "trial-outcome-coursework/0.1"}


def get(params, retries=6):
    for attempt in range(retries):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=120)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}, retrying", flush=True)
        except requests.RequestException as e:
            print(f"  {type(e).__name__}, retrying", flush=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"API request failed after {retries} tries: {params}")


def bulk():
    RAW.mkdir(parents=True, exist_ok=True)
    for status in STATUSES:
        out = RAW / f"studies_{status}.jsonl.gz"
        done = RAW / f"studies_{status}.done"
        if done.exists() and out.exists():
            print(f"{status}: already downloaded, skipping", flush=True)
            continue
        params = {
            "filter.overallStatus": status,
            "filter.advanced": PHASE_FILTER,
            "fields": FIELDS,
            "pageSize": 1000,
            "countTotal": "true",
        }
        n, total = 0, None
        partial = out.with_suffix(".tmp")
        with gzip.open(partial, "wt", encoding="utf-8") as f:
            while True:
                page = get(params)
                total = page.get("totalCount", total)
                for s in page["studies"]:
                    f.write(json.dumps(s, separators=(",", ":")) + "\n")
                n += len(page["studies"])
                print(f"{status}: {n}/{total}", flush=True)
                token = page.get("nextPageToken")
                if not token:
                    break
                params["pageToken"] = token
                params.pop("countTotal", None)
        partial.replace(out)
        done.write_text(str(n))


def by_ids(id_file):
    RAW.mkdir(parents=True, exist_ok=True)
    ids = [x.strip() for x in Path(id_file).read_text().split() if x.strip()]
    out = RAW / "studies_EXTRA_IDS.jsonl.gz"
    if not ids:
        print("No additional TOP trials to fetch")
        return

    studies = {}
    if out.exists():
        with gzip.open(out, "rt", encoding="utf-8") as f:
            for line in f:
                study = json.loads(line)
                nctid = study["protocolSection"]["identificationModule"]["nctId"]
                studies[nctid] = study

    requested = sorted(set(ids))
    fetched = set()
    for i in range(0, len(requested), 100):
        page = get({
            "filter.ids": ",".join(requested[i:i + 100]),
            "fields": FIELDS,
            "pageSize": 100,
        })
        for study in page.get("studies", []):
            nctid = study["protocolSection"]["identificationModule"]["nctId"]
            studies[nctid] = study
            fetched.add(nctid)
        print(f"ids: {len(fetched)}/{len(requested)}", flush=True)

    partial = out.with_suffix(".tmp")
    with gzip.open(partial, "wt", encoding="utf-8") as f:
        for study in studies.values():
            f.write(json.dumps(study, separators=(",", ":")) + "\n")
    partial.replace(out)
    missing = sorted(set(requested) - fetched)
    if missing:
        print(f"Registry did not return {len(missing)} requested IDs: {', '.join(missing)}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "ids":
        by_ids(sys.argv[2])
    else:
        bulk()
