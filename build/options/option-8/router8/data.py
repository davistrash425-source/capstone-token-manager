from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_PATH = ROOT / "data" / "messages.jsonl"
NVIDIA_PATH = ROOT / "data" / "nvidia_features.jsonl"

def load_rows(path=DATA_PATH):
    data = []
    
    with open( path, encoding="utf-8" ) as f:
        for line in f:
            data.append(json.loads(line))
            
    return data

def rows_in_split(rows, split):
    data = []
    for row in rows:
        if row["split"] == split:
            data.append(row)
    return data