"""Download the TOP benchmark labels (Fu et al., HINT, Patterns 2022).

TOP = Trial Outcome Prediction: Phase I-III drug trials with a binary
success/failure label curated from results, publications and status.
Source: github.com/futianfan/clinical-trial-outcome-prediction (data/).
Output: data/top/phase_{I,II,III}_{train,valid,test}.csv
"""
from pathlib import Path

import requests

BASE = "https://raw.githubusercontent.com/futianfan/clinical-trial-outcome-prediction/main/data/"
OUT = Path(__file__).resolve().parents[1] / "data" / "top"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for phase in ["I", "II", "III"]:
        for split in ["train", "valid", "test"]:
            name = f"phase_{phase}_{split}.csv"
            r = requests.get(BASE + name, timeout=120)
            r.raise_for_status()
            (OUT / name).write_bytes(r.content)
            print(name, len(r.content), flush=True)
